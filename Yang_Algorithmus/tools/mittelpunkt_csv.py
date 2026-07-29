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
    filename      Echter Dateiname (z.B. 'Y Camera-000001.tif')
    frame_nr      Vorzeichenbehafteter Frame-Index (aus Dateiname; negativ = vor Trigger)
    x_center      Mittelpunkt x [Original-px, 0–1024]
    y_center      Mittelpunkt y [Original-px, 0–1024]
    inference_ms  Forward-Pass + Kreisfit pro Bild [ms] (exkl. Preprocessing/Resize)
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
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
from paths import (CHECK_POINT_PATH, BASE_TIF_DIR, LETTER_BY_NAME,
                   get_recording_dir, get_output_dir, get_transfer_output_dir)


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
                 crop_config: Optional[dict] = None,
                 eval_frame_set: Optional[set] = None):
        self.tif_dir     = Path(tif_dir)
        self.image_size  = image_size
        self.crop_config = crop_config
        all_paths = sorted(
            self.tif_dir.glob("*.tif"),
            key=lambda p: int(re.search(r'(-?\d+)\.tif$', p.name).group(1))
        )
        if eval_frame_set is not None:
            self.image_paths = [
                p for p in all_paths
                if int(re.search(r'(-?\d+)\.tif$', p.name).group(1)) in eval_frame_set
            ]
        else:
            self.image_paths = all_paths
        if not self.image_paths:
            raise FileNotFoundError(
                f"Keine .tif-Dateien gefunden in: {tif_dir}"
                + (f" (eval_frame_set: {len(eval_frame_set)} frame_nrs)"
                   if eval_frame_set else "")
            )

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
    crop_config:     Optional[dict] = None,
    eval_frame_set:  Optional[set]  = None,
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
                               crop_config=crop_config, eval_frame_set=eval_frame_set)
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
        writer.writerow(['filename', 'frame_nr', 'x_center', 'y_center', 'a', 'b', 'angle_deg', 'inference_ms'])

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

            preds     = model(images)               # [B, 2, H, W] Sigmoid je Kanal
            # Arg-max über die 2 Kanäle (Hintergrund/Käfig) statt festem Threshold
            # auf nur einem Kanal – sigmoid ist streng monoton, daher äquivalent zu
            # argmax auf den rohen Logits bzw. auf softmax-normierten Werten
            # (Algorithm 1, training_apmt.py:656).
            masks_bin = preds.argmax(dim=1).cpu().numpy().astype(np.uint8)   # [B, H, W]  0/1

            if device.type == 'cuda':
                torch.cuda.synchronize()
            infer_ms_per_img = (time.perf_counter() - t0) * 1000.0 / B

            # Pro Bild: Ellipsenfit + Koordinaten-Rückskalierung
            # inference_ms = Forward-Pass (infer_ms_per_img) + Kreisfit (centroid_ms).
            for i in range(B):
                image_id = image_ids[i]
                frame_nr = _parse_frame_nr(image_id)

                t_c = time.perf_counter()
                cx_net, cy_net, a_net, b_net, angle_deg = extract_centroid_from_mask(masks_bin[i])
                centroid_ms = (time.perf_counter() - t_c) * 1000.0
                total_ms = infer_ms_per_img + centroid_ms

                if cx_net is None:
                    writer.writerow([image_id, frame_nr, '', '', '', '', '', f"{total_ms:.4f}"])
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
                    scale = act_w / image_size
                else:
                    cx = cx_net * (orig_ws[i] / image_size)
                    cy = cy_net * (orig_hs[i] / image_size)
                    scale = orig_ws[i] / image_size

                writer.writerow([
                    image_id, frame_nr,
                    f"{cx:.4f}", f"{cy:.4f}",
                    f"{a_net * scale:.4f}", f"{b_net * scale:.4f}", f"{angle_deg:.4f}",
                    f"{total_ms:.4f}",
                ])
                n_ok += 1

    return n_ok, n_empty


# ===========================================================================
# HILFSFUNKTION: TESTSET-FRAME_NRS (B4 – K1 Source / K3 Target APMT eval_frame_set)
# ===========================================================================

def _get_test_split_frames(recording_dir: Path, output_dir: Path,
                           split_seed: int = 42,
                           train_count: int = 900,
                           test_fraction: float = 0.10) -> set:
    """
    Berechnet die frame_nrs des Source-Testsets via split_dataset(seed=split_seed).

    Nur für K1 Source (DD#3, Default: train_count=900, test_fraction=0.10):
    Testset = Rest nach 900 Train + 15% Val — identisch zum Legacy-DD#3-Split,
    den get_dataloaders()/build_source_train_loader() (n_source_frames=None-Fall,
    T3) weiterhin verwendet.

    Wird von --eval_frame_set @test_split (Source) aufgerufen. Für K3 Target
    APMT siehe _get_target_test_split_frames() (T9-Fix, separater Split-
    Algorithmus seit T5).
    """
    import csv as _csv
    from Yang_Algorithmus.pipeline.dataset import CageBearingDataset, split_dataset
    from Yang_Algorithmus.tools.crop_selector import load_crop_for_recording

    meta_csv = output_dir / "metadata.csv"
    if not meta_csv.exists():
        raise FileNotFoundError(f"metadata.csv nicht gefunden: {meta_csv}")

    # frame_nr-Lookup aus metadata.csv (image_id → frame_nr)
    fnr_by_id: dict[str, int] = {}
    with open(meta_csv, newline="", encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            fnr_by_id[row["filename"].strip()] = int(row["frame_nr"])

    crop_config, _ = load_crop_for_recording(recording_dir, output_dir)

    ds = CageBearingDataset(
        tif_dir=recording_dir, image_size=512,
        augment=False, crop_config=crop_config,
    )
    _, _, test_sub = split_dataset(
        ds, seed=split_seed, train_count=train_count, test_fraction=test_fraction,
    )

    test_fnrs = set()
    for i in test_sub.indices:
        image_id = ds.samples[i]["image_id"]
        fnr = fnr_by_id.get(image_id)
        if fnr is not None:
            test_fnrs.add(fnr)

    return test_fnrs


def _get_target_test_split_frames(recording_dir: Path, output_dir: Path,
                                  frame_selection_seed: int = 42,
                                  train_count: int = 1000,
                                  val_count: int = 30) -> set:
    """
    Berechnet die frame_nrs des Target-Testsets via select_target_split()
    (T5, training_apmt.py) — nur für K3 Target APMT relevant.

    Bugfix (T9-Nachzug, Archive-Audit): vormals rief @target_test_split
    _get_test_split_frames()/split_dataset(seed=split_seed) auf. Seit T1/T2/T5
    berechnet training_apmt.py::build_target_val_loader() den Target-Split
    aber über select_target_split(seed=frame_selection_seed) — ein anderer
    RNG-Algorithmus (rng.choice(N,N,replace=False) statt rng.permutation(N)),
    der bei identischem Seed-Wert NICHT dieselbe Permutation liefert
    (empirisch verifiziert, siehe diagnose_teacher.py::load_target_train_dataset()-
    Docstring). Die alte Implementierung hätte ein anderes Testset berechnet
    als das beim Training tatsächlich zurückgehaltene → Leckage-Risiko bei
    der K3-APMT-Auswertung (DD#38). Zusätzlich fehlte die 30-Frame-Val-Menge
    (T1/T2) im alten Split komplett (train_count=1000 + test_fraction=0.0 ließ
    keinen Val-Anteil zu).

    frame_selection_seed/n_target_val_frames sind hier als Parameter mit den
    TrainConfig-Defaults (T5: 42, T4: 30) hinterlegt statt aus einem Run-
    config.json geladen — identisches Muster zu _get_test_split_frames()s
    hartkodiertem split_seed=42 (DD#3). Bei abweichenden Werten (CLI-Override
    in run.py) muss der Aufrufer sie explizit übergeben.
    """
    import csv as _csv
    from Yang_Algorithmus.pipeline.dataset import CageBearingDataset
    from Yang_Algorithmus.pipeline.training_apmt import select_target_split
    from Yang_Algorithmus.tools.crop_selector import load_crop_for_recording

    meta_csv = output_dir / "metadata.csv"
    if not meta_csv.exists():
        raise FileNotFoundError(f"metadata.csv nicht gefunden: {meta_csv}")

    fnr_by_id: dict[str, int] = {}
    with open(meta_csv, newline="", encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            fnr_by_id[row["filename"].strip()] = int(row["frame_nr"])

    crop_config, _ = load_crop_for_recording(recording_dir, output_dir)

    ds = CageBearingDataset(
        tif_dir=recording_dir, image_size=512,
        augment=False, crop_config=crop_config,
    )
    _, _, test_idx = select_target_split(
        len(ds), train_count=train_count, val_count=val_count, seed=frame_selection_seed,
    )

    test_fnrs = set()
    for i in test_idx:
        image_id = ds.samples[i]["image_id"]
        fnr = fnr_by_id.get(image_id)
        if fnr is not None:
            test_fnrs.add(fnr)

    return test_fnrs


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
        '--recording', type=str, default=None,
        help='Aufnahme-Name relativ zu BASE_TIF_DIR (z.B. GMNL_127N_6-5k_noAir_001_OK); '
             'überspringt Dialog',
    )
    parser.add_argument(
        '--eval_frame_set', type=str, default=None,
        help='Komma-getrennte frame_nrs (z.B. "-1500,-1499,1") oder "@test_split" '
             '(K1 Source: Rest nach train_count=900 + 15%% Val, split_seed=42, DD#3) '
             'oder "@target_test_split" (K3 Target APMT: Rest nach train_count=1000 + '
             '30 Val, frame_selection_seed=42, T5/T9 — nur fuer APMT-Checkpoints '
             'relevant, die diese Frames NICHT im Training gesehen haben)',
    )
    parser.add_argument(
        '--method', type=str, required=True, choices=['sup', 'apmt'],
        help='Methode: sup (supervised) oder apmt',
    )
    parser.add_argument(
        '--run_index', type=int, required=True,
        help='Lauf-Nummer (1/2/3); kodiert Methode+Lauf im Dateinamen',
    )
    parser.add_argument(
        '--source', type=str, default=None,
        help='Buchstaben-Kürzel der Source-Aufnahme (T6, Transfer-Task). Nur zusammen mit '
             '--target: Ausgabe nach MASK_DIR/Transfer_Aufgaben/<source>_nach_<target>/ '
             '(Dateiname dann {Buchstabe}_{method}_run_{run_index}.csv) statt '
             'MASK_DIR/<aufnahme>/.',
    )
    parser.add_argument(
        '--target', type=str, default=None,
        help='Buchstaben-Kürzel der Target-Aufnahme (T6, Transfer-Task). Siehe --source.',
    )
    parser.add_argument(
        '--skip-crop-confirm', action='store_true',
        help='Crop-Bestätigung überspringen (für Batch-Jobs)',
    )
    args = parser.parse_args(args_list)

    if bool(args.source) != bool(args.target):
        raise ValueError(
            "--source und --target müssen zusammen angegeben werden (T6, Transfer-Task)."
        )

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else CHECK_POINT_PATH
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint nicht gefunden: {checkpoint_path}\n"
            f"Modell zuerst trainieren: python Yang_Algorithmus/run.py"
        )

    # ── Aufnahme-Ordner: --recording oder Dialog ──────────────────────────
    if args.recording:
        recording_dir = BASE_TIF_DIR / args.recording
        if not recording_dir.exists():
            raise FileNotFoundError(f"Aufnahme nicht gefunden: {recording_dir}")
        print(f"  Aufnahme: {recording_dir.name}")
    else:
        recording_dir = get_recording_dir()

    # Ausgabepfad
    # out_dir bleibt IMMER der Standard-Aufnahme-Ordner (metadata.csv/crop_config.json
    # liegen dort, DD#1) – nur das Ziel der Ergebnis-CSV wechselt für Transfer-Tasks (T6).
    out_dir = get_output_dir('yang', recording_dir)
    if args.source and args.target:
        letter = LETTER_BY_NAME.get(recording_dir.name)
        if letter is None:
            raise ValueError(
                f"Aufnahme '{recording_dir.name}' nicht in RECORDINGS (paths.py) – "
                f"Buchstabe für Transfer-Task-Dateinamen unbekannt."
            )
        transfer_dir = get_transfer_output_dir(args.source, args.target)
        output_csv = transfer_dir / f"{letter}_{args.method}_run_{args.run_index}.csv"
        print(f"  Transfer-Task: {args.source.upper()}_nach_{args.target.upper()}  "
              f"(Buchstabe dieser Aufnahme: {letter})")
    else:
        output_csv = out_dir / f"{recording_dir.name}_{args.method}_run_{args.run_index}.csv"

    # ── eval_frame_set auflösen ───────────────────────────────────────────
    eval_frame_set = None
    if args.eval_frame_set:
        raw = args.eval_frame_set.strip()
        if raw == "@test_split":
            print("  eval_frame_set: @test_split → Testset (split_seed=42) berechnen...")
            eval_frame_set = _get_test_split_frames(recording_dir, out_dir, split_seed=42)
            print(f"  eval_frame_set: {len(eval_frame_set)} Testframes")
        elif raw == "@target_test_split":
            print("  eval_frame_set: @target_test_split → Target-Testset "
                  "(select_target_split, frame_selection_seed=42, train_count=1000, "
                  "val_count=30, T5/T9) berechnen...")
            eval_frame_set = _get_target_test_split_frames(recording_dir, out_dir)
            print(f"  eval_frame_set: {len(eval_frame_set)} Testframes (Target)")
        else:
            eval_frame_set = {int(x.strip()) for x in raw.split(",") if x.strip()}
            print(f"  eval_frame_set: {len(eval_frame_set)} frame_nrs (manuell)")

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
        crop_config     = crop_config,
        eval_frame_set  = eval_frame_set,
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
