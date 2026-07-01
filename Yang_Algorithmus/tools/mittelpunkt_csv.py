"""
mittelpunkt_csv.py – Allgemeine Inferenz-Pipeline (Yang_Algorithmus)
=====================================================================
Führt das trainierte SAM-UNet-Modell auf ALLEN .tif-Bildern eines
beliebigen Aufnahme-Ordners aus und schreibt die vorhergesagten
Käfig-Mittelpunkte in eine CSV-Datei.

Keine Masken oder metadata.csv erforderlich → funktioniert für neue
Aufnahmen, auf denen das Modell nie trainiert wurde.

Koordinaten im CSV: Original-Bildkoordinaten [px] (0–1024),
direkt vergleichbar mit Holland's outer_xCenter / outer_yCenter.

Verwendung (aus Projektstamm):
    python Yang_Algorithmus/mittelpunkt_csv.py
    python Yang_Algorithmus/mittelpunkt_csv.py --checkpoint <pfad>

CSV-Spalten:
    filename          Echter Dateiname (z.B. 'Y Camera-000001.tif')
    frame_nr          Vorzeichenbehafteter Frame-Index (aus Dateiname; negativ = vor Trigger)
    x_center          Mittelpunkt x [Original-px, 0–1024]
    y_center          Mittelpunkt y [Original-px, 0–1024]
    inferenz_zeit_ms  Inferenz + Kreisfit pro Bild [ms]
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from Yang_Algorithmus.pipeline.centroid import extract_centroid_from_mask
from Yang_Algorithmus.pipeline.model import SAMUNet
from Yang_Algorithmus.tools.crop_selector import confirm_crop, load_crop_for_recording
from paths import CHECK_POINT_PATH, get_recording_dir, get_output_dir


# ===========================================================================
# INFERENZ-DATASET
# ===========================================================================

class InferenceDataset(Dataset):
    """
    Minimales Bild-Dataset für die Inferenz.

    Lädt alle .tif-Dateien in tif_dir, skaliert auf image_size×image_size
    und normalisiert auf [0, 1].  Keine Masken oder metadata.csv nötig.

    Jedes Sample:
        'image'    : Tensor [3, image_size, image_size], float32
        'image_id' : Dateiname (str)
        'orig_w'   : Original-Bildbreite  (int) – für Koordinaten-Rückskalierung
        'orig_h'   : Original-Bildhöhe    (int)
    """

    def __init__(self, tif_dir: Path, image_size: int = 512,
                 crop_config: Optional[dict] = None):
        self.tif_dir     = Path(tif_dir)
        self.image_size  = image_size
        self.crop_config = crop_config
        self.image_paths = sorted(
            self.tif_dir.glob("*.tif"),
            key=lambda p: int(re.search(r'(-?\d+)\.tif$', p.name).group(1))
        )
        if not self.image_paths:
            raise FileNotFoundError(f"Keine .tif-Dateien gefunden in: {tif_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        path = self.image_paths[idx]

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Bild nicht lesbar: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        orig_h, orig_w = image.shape[:2]

        if self.crop_config:
            ccx = self.crop_config['crop_center_x']
            ccy = self.crop_config['crop_center_y']
            cw  = self.crop_config['crop_width']
            ch  = self.crop_config['crop_height']
            x1 = max(0, ccx - cw // 2)
            y1 = max(0, ccy - ch // 2)
            image = image[y1:min(orig_h, y1+ch), x1:min(orig_w, x1+cw)]

        image = cv2.resize(
            image,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )

        image = image.astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image).permute(2, 0, 1)  # [3, H, W]

        return {
            'image':    image_tensor,
            'image_id': path.name,
            'orig_w':   orig_w,
            'orig_h':   orig_h,
        }


# ===========================================================================
# CHECKPOINT-LADER (T-APMT-13)
# ===========================================================================

def _load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple:
    """
    Laedt SAMUNet aus einem Checkpoint – unabhaengig davon ob es ein
    APMT-Checkpoint (Teacher) oder ein supervised-Checkpoint ist.

    APMT-Checkpoint (Schluessel 'teacher_state_dict' vorhanden):
        Laedt Teacher-Gewichte.  Modell-Hyperparameter (n_classes,
        base_channels, use_sam) werden aus dem gespeicherten Config-Dict
        wiederhergestellt.

    Supervised-Checkpoint (kein 'teacher_state_dict'):
        Laedt 'model'-Gewichte (bisheriges Format) oder
        'student_state_dict' als Fallback.  Hyperparameter kommen
        aus training.TrainConfig() Defaults.

    Gibt (model, info_str) zurueck.  model ist bereits .eval() und auf device.
    """
    ckpt = torch.load(str(checkpoint_path), map_location=device,
                      weights_only=False)

    if 'teacher_state_dict' in ckpt:
        # ── APMT-Checkpoint: Teacher-Gewichte laden ───────────────────────
        saved_cfg     = ckpt.get('config', {})
        n_classes     = int(saved_cfg.get('n_classes',     2))
        base_channels = int(saved_cfg.get('base_channels', 16))
        use_sam       = bool(saved_cfg.get('use_sam',      True))

        model = SAMUNet(
            in_channels = 3,
            n_classes   = n_classes,
            base        = base_channels,
            use_sam     = use_sam,
        ).to(device)
        model.load_state_dict(ckpt['teacher_state_dict'])

        epoch = ckpt.get('epoch', '?')
        iou   = ckpt.get('best_teacher_iou', float('nan'))
        info  = (f"APMT Teacher  Epoche={epoch}  "
                 f"best_teacher_iou={iou:.4f}  use_sam={use_sam}")
    else:
        # ── Supervised-Checkpoint: bisheriges Format ──────────────────────
        from Yang_Algorithmus.pipeline.training import TrainConfig as SupervisedTrainConfig
        cfg = SupervisedTrainConfig()

        model = SAMUNet(
            in_channels = cfg.in_channels,
            n_classes   = cfg.n_classes,
            base        = cfg.base_channels,
        ).to(device)

        state_key = 'model' if 'model' in ckpt else 'student_state_dict'
        model.load_state_dict(ckpt[state_key])

        epoch    = ckpt.get('epoch', '?')
        val_loss = ckpt.get('val_loss', float('nan'))
        info     = f"Supervised    Epoche={epoch}  val_loss={val_loss:.4f}"

    model.eval()
    return model, info


# ===========================================================================
# INFERENZ-SCHLEIFE
# ===========================================================================

def _parse_frame_nr(image_id: str) -> int:
    """'Y Camera-000001.tif' → -1,  'Y Camera000001.tif' → 1.  Kein Muster → 0."""
    m = re.search(r'(-?\d+)\.tif$', image_id)
    return int(m.group(1)) if m else 0


@torch.no_grad()
def run_inference(
    recording_dir:   Path,
    checkpoint_path: Path,
    output_csv:      Path,
    image_size:      int            = 512,
    batch_size:      int            = 8,
    num_workers:     int            = 4,
    threshold:       float          = 0.5,
    crop_config:     Optional[dict] = None,
) -> tuple[int, int]:
    """
    SAM-UNet auf allen .tif-Bildern in recording_dir ausführen.

    Mittelpunkte werden in ORIGINAL-Bildkoordinaten in output_csv
    geschrieben (skaliert von image_size zurück auf orig_w × orig_h),
    damit sie direkt mit Holland's outer_xCenter / outer_yCenter
    verglichen werden können.

    Rückgabe
    --------
    (n_ok, n_empty)
        n_ok    : Bilder mit erfolgreich extrahiertem Mittelpunkt
        n_empty : Bilder ohne Mittelpunkt (leere vorhergesagte Maske)
    """

    # ── Gerät ─────────────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"  Gerät: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        num_workers = 0
        print("  Gerät: Apple MPS (num_workers=0)")
    else:
        device = torch.device('cpu')
        print("  Gerät: CPU")

    # ── Modell laden (T-APMT-13: APMT Teacher oder supervised) ───────────────
    model, ckpt_info = _load_model_from_checkpoint(checkpoint_path, device)
    print(f"  Checkpoint: {ckpt_info}")

    # ── Dataset + DataLoader ──────────────────────────────────────────────────
    dataset = InferenceDataset(recording_dir, image_size=image_size,
                               crop_config=crop_config)
    loader  = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
    )
    print(f"  Bilder:  {len(dataset)}")
    print(f"  Batches: {len(loader)} (à {batch_size} Bilder)")

    # ── Inferenz-Schleife ─────────────────────────────────────────────────────
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    n_ok    = 0
    n_empty = 0

    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'frame_nr', 'x_center', 'y_center', 'inferenz_zeit_ms'])

        for batch in tqdm(loader, desc='SAM-UNet Inferenz', unit='batch'):
            images    = batch['image'].to(device)   # [B, 3, H, W]
            image_ids = batch['image_id']            # list[str]
            orig_ws   = batch['orig_w'].tolist()     # list[int]
            orig_hs   = batch['orig_h'].tolist()     # list[int]
            B = images.shape[0]

            # Batch-Inferenz
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            preds     = model(images)               # [B, 2, H, W] Sigmoid
            cage_prob = preds[:, 1, :, :]           # [B, H, W]
            masks_bin = (cage_prob > threshold).cpu().numpy().astype(np.uint8)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            infer_ms_per_img = (time.perf_counter() - t0) * 1000.0 / B

            # Pro Bild: Kreisfit + Koordinaten-Rückskalierung
            for i in range(B):
                image_id = image_ids[i]
                frame_nr = _parse_frame_nr(image_id)

                t_c = time.perf_counter()
                cx_net, cy_net = extract_centroid_from_mask(masks_bin[i])
                centroid_ms = (time.perf_counter() - t_c) * 1000.0
                total_ms = infer_ms_per_img + centroid_ms

                if cx_net is None:
                    writer.writerow([image_id, frame_nr, '', '', f"{total_ms:.3f}"])
                    n_empty += 1
                    continue

                # Rückskalierung → Original-Bildkoordinaten
                if crop_config:
                    ccx = crop_config['crop_center_x']
                    ccy = crop_config['crop_center_y']
                    cw  = crop_config['crop_width']
                    ch  = crop_config['crop_height']
                    x1 = max(0, ccx - cw // 2)
                    y1 = max(0, ccy - ch // 2)
                    act_w = min(orig_ws[i], x1 + cw) - x1
                    act_h = min(orig_hs[i], y1 + ch) - y1
                    cx = cx_net * (act_w / image_size) + x1
                    cy = cy_net * (act_h / image_size) + y1
                else:
                    cx = cx_net * (orig_ws[i] / image_size)
                    cy = cy_net * (orig_hs[i] / image_size)

                writer.writerow([
                    image_id, frame_nr,
                    f"{cx:.4f}", f"{cy:.4f}",
                    f"{total_ms:.3f}",
                ])
                n_ok += 1

    return n_ok, n_empty


# ===========================================================================
# EINSTIEGSPUNKT
# ===========================================================================

def main(args_list=None) -> None:
    parser = argparse.ArgumentParser(
        description='SAM-UNet Inferenz: Aufnahme-Ordner → Mittelpunkte CSV'
    )
    parser.add_argument(
        '--checkpoint', type=str, default=None,
        help=f'Checkpoint-Pfad (Standard: {CHECK_POINT_PATH})',
    )
    parser.add_argument(
        '--batch_size',  type=int,   default=8,
        help='Bilder pro Batch (Standard: 8)',
    )
    parser.add_argument(
        '--num_workers', type=int,   default=4,
        help='DataLoader Worker (Windows/Linux: 4, Mac: 0)',
    )
    parser.add_argument(
        '--threshold',   type=float, default=0.5,
        help='Binärisierungsschwelle für Käfig-Wahrscheinlichkeit (Standard: 0.5)',
    )
    parser.add_argument(
        '--skip-crop-confirm', action='store_true',
        help='Crop-Bestätigung überspringen (für Batch-Jobs)',
    )
    args = parser.parse_args(args_list)

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else CHECK_POINT_PATH
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint nicht gefunden: {checkpoint_path}\n"
            f"Modell zuerst trainieren: python Yang_Algorithmus/run.py"
        )

    # Aufnahme-Ordner per Dialog
    recording_dir = get_recording_dir()

    # Ausgabepfad
    out_dir    = get_output_dir('yang', recording_dir)
    output_csv = out_dir / f"{recording_dir.name}_yang_inference.csv"

    # ── Crop-Konfiguration laden + bestätigen (T8c/T8d) ──────────────────
    crop_config, crop_source = load_crop_for_recording(recording_dir, out_dir)

    if crop_config is not None:
        source_label = {'override': 'Override', 'default': 'Global Default',
                        'legacy': 'Legacy'}.get(crop_source, crop_source)
        print(f"  Crop: {source_label}  "
              f"cx={crop_config['crop_center_x']} cy={crop_config['crop_center_y']}  "
              f"{crop_config['crop_width']}×{crop_config['crop_height']} px")
        if not args.skip_crop_confirm:
            ok = confirm_crop(recording_dir, crop_config)
            if not ok:
                print("\n  Crop nicht bestätigt. Abbruch.")
                print("  → Crop neu definieren: python Yang_Algorithmus/crop_selector.py")
                sys.exit(0)
    else:
        print("  [INFO] Keine crop_config.json – Vollbild-Resize wird verwendet.")

    print(f"\n{'='*60}")
    print(f"  SAM-UNet Inferenz-Pipeline")
    print(f"{'='*60}")
    print(f"  Aufnahme:    {recording_dir}")
    print(f"  Checkpoint:  {checkpoint_path}")
    print(f"  Ausgabe CSV: {output_csv}")
    print(f"  Koordinaten: Original-Bildraum (px)")
    print(f"{'='*60}\n")

    n_ok, n_empty = run_inference(
        recording_dir   = recording_dir,
        checkpoint_path = checkpoint_path,
        output_csv      = output_csv,
        batch_size      = args.batch_size,
        num_workers     = args.num_workers,
        threshold       = args.threshold,
        crop_config     = crop_config,
    )

    n_total = n_ok + n_empty
    print(f"\n{'='*60}")
    print(f"  {n_ok}/{n_total} Bilder mit Mittelpunkt")
    if n_empty:
        print(f"  {n_empty} Bilder ohne Mittelpunkt (leere Maske) → leere Zeilen im CSV")
    print(f"  CSV gespeichert: {output_csv}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
