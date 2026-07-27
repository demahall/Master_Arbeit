"""
debug_teacher_heatmap.py – Teacher-Kollaps-Visualisierung (Yang_Algorithmus)
=============================================================================

Problem: Das Teacher-Modell (APMT) koennte auf der Target-Domain kollabierte
Predictions liefern (uniforme Konfidenz, kein Ring sichtbar). Dieses Skript
bestaetigt das visuell anhand der rohen Wahrscheinlichkeitskarte (kein
Threshold, kein Arg-Max) fuer drei ausgewaehlte Frames (Anfang/Mitte/Ende)
einer Aufnahme.

Verwendung:
    python -m Yang_Algorithmus.tools.debug_teacher_heatmap \
        --checkpoint Yang_Algorithmus/checkpoints/best_model.pt \
        --recording GMNS_6_5k_127N_noAir_norattle_001_OK \
        --output_png debug_teacher_heatmap.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from Yang_Algorithmus.tools.mittelpunkt_csv import _load_model_from_checkpoint
from Yang_Algorithmus.tools.crop_selector import load_crop_for_recording
from paths import BASE_TIF_DIR, MASK_DIR, CHECK_POINT_PATH

IMAGE_SIZE = 512


# ===========================================================================
# SCHRITT 3 – FRAME-AUSWAHL
# ===========================================================================

def _load_valid_rows(metadata_csv: Path) -> list[dict]:
    """Liest metadata.csv, filtert flag=='OK', sortiert nach frame_nr."""
    if not metadata_csv.exists():
        raise FileNotFoundError(f"metadata.csv nicht gefunden: {metadata_csv}")

    rows = []
    with open(metadata_csv, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [n.strip() for n in reader.fieldnames]
        for row in reader:
            row = {k.strip(): v.strip() for k, v in row.items()}
            if row.get('flag', '') == 'OK':
                rows.append(row)

    if not rows:
        raise RuntimeError(f"Keine Frames mit flag='OK' in {metadata_csv}")

    rows.sort(key=lambda r: int(r['frame_nr']))
    return rows


def _select_three(rows: list[dict]) -> list[dict]:
    """Index 0, len//2, -1 (erster, mittlerer, letzter valider Frame)."""
    return [rows[0], rows[len(rows) // 2], rows[-1]]


# ===========================================================================
# SCHRITT 4 – BILD + MASKE LADEN (Crop + Resize wie im Training, DD#20/#29)
# ===========================================================================

def _crop_and_resize(image: np.ndarray, crop_config: dict | None,
                      interp: int) -> np.ndarray:
    """Wendet crop_config an (falls vorhanden) und resized auf IMAGE_SIZE."""
    if crop_config:
        H, W = image.shape[:2]
        ccx = crop_config['crop_center_x']
        ccy = crop_config['crop_center_y']
        cw = crop_config['crop_width']
        ch = crop_config['crop_height']
        x1 = max(0, ccx - cw // 2)
        y1 = max(0, ccy - ch // 2)
        x2 = min(W, x1 + cw)
        y2 = min(H, y1 + ch)
        image = image[y1:y2, x1:x2]

    return cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interp)


def _load_frame(recording_dir: Path, mask_dir: Path, row: dict,
                 crop_config: dict | None) -> dict:
    """
    Laedt TIF-Bild + GT-Maske fuer einen Frame, wendet identischen
    Crop+Resize wie CageBearingDataset an (Pixelkorrespondenz Bild<->Maske).
    """
    filename = row['filename']

    tif_path = recording_dir / f"{filename}.tif"
    image = cv2.imread(str(tif_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Bild nicht lesbar: {tif_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = _crop_and_resize(image, crop_config, cv2.INTER_LINEAR)

    mask_path = mask_dir / f"{filename}_mask.png"
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Maske nicht lesbar: {mask_path}")
    mask = _crop_and_resize(mask, crop_config, cv2.INTER_NEAREST)

    image_norm = image.astype(np.float32) / 255.0
    image_tensor = torch.from_numpy(image_norm).permute(2, 0, 1).unsqueeze(0)  # [1,3,H,W]
    image_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    return {
        'frame_nr': int(row['frame_nr']),
        'filename': filename,
        'image_tensor': image_tensor,
        'image_gray': image_gray,
        'mask': mask,
    }


# ===========================================================================
# SCHRITT 5 – TEACHER-PREDICTION
# ===========================================================================

@torch.no_grad()
def _predict_cage_prob(model, image_tensor: torch.Tensor,
                        device: torch.device) -> np.ndarray:
    """
    model(...) liefert Sigmoid-Output [1,2,H,W] (DD#33 – kein Softmax intern).
    F.softmax(dim=1)[:,1,:,:] normiert die 2 Kanaele zu einer Wahrscheinlichkeit.
    """
    pred = model(image_tensor.to(device))          # [1, 2, H, W] Sigmoid je Kanal
    cage_prob = F.softmax(pred, dim=1)[:, 1, :, :]  # [1, H, W]
    return cage_prob.squeeze(0).cpu().numpy().astype(np.float32)


# ===========================================================================
# SCHRITT 6 – FIGURE 3x3
# ===========================================================================

def _build_figure(frames_data: list[dict], cage_probs: list[np.ndarray],
                   recording_name: str, ckpt_info: str, output_png: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    fig.suptitle(f"{recording_name}  |  {ckpt_info}", fontsize=12)

    for i, (fdata, prob) in enumerate(zip(frames_data, cage_probs)):
        ax_img, ax_heat, ax_mask = axes[i]

        ax_img.imshow(fdata['image_gray'], cmap='gray')
        ax_img.set_title(f"frame_nr={fdata['frame_nr']}")
        ax_img.axis('off')

        im = ax_heat.imshow(prob, cmap='hot', vmin=0, vmax=1)
        ax_heat.set_title("Teacher Käfig-Wahrscheinlichkeit")
        ax_heat.axis('off')
        fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)

        ax_mask.imshow(fdata['mask'], cmap='gray')
        ax_mask.set_title("GT-Maske")
        ax_mask.axis('off')

    plt.tight_layout()
    plt.savefig(output_png, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ===========================================================================
# SCHRITT 7 + EINSTIEGSPUNKT
# ===========================================================================

def main(args_list=None) -> None:
    parser = argparse.ArgumentParser(
        description='Teacher-Kollaps-Visualisierung: Heatmap fuer 3 Frames (Anfang/Mitte/Ende)'
    )
    parser.add_argument('--checkpoint', type=str, default=str(CHECK_POINT_PATH),
                         help=f'Checkpoint-Pfad (Standard: {CHECK_POINT_PATH})')
    parser.add_argument('--recording', type=str, required=True,
                         help='Aufnahme-Ordnername relativ zu BASE_TIF_DIR '
                              '(z.B. GMNS_6_5k_127N_noAir_norattle_001_OK)')
    parser.add_argument('--output_png', type=str, default='debug_teacher_heatmap.png',
                         help='Ausgabepfad fuer die PNG-Figure')
    args = parser.parse_args(args_list)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint nicht gefunden: {checkpoint_path}")

    recording_dir = BASE_TIF_DIR / args.recording
    if not recording_dir.exists():
        raise FileNotFoundError(f"Aufnahme nicht gefunden: {recording_dir}")

    output_dir = MASK_DIR / args.recording
    mask_dir = output_dir / "masks"
    metadata_csv = output_dir / "metadata.csv"

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Gerät: {device}")

    model, ckpt_info = _load_model_from_checkpoint(checkpoint_path, device)
    print(f"  Checkpoint: {ckpt_info}")

    crop_config, crop_source = load_crop_for_recording(recording_dir, output_dir)
    print(f"  Crop: {crop_source}"
          + (f"  cx={crop_config['crop_center_x']} cy={crop_config['crop_center_y']} "
             f"{crop_config['crop_width']}×{crop_config['crop_height']} px"
             if crop_config else " (Vollbild-Resize)"))

    rows = _load_valid_rows(metadata_csv)
    selected = _select_three(rows)
    print(f"  Ausgewählte Frames (von {len(rows)} validen): "
          f"{[int(r['frame_nr']) for r in selected]}")

    frames_data = []
    cage_probs = []
    for row in selected:
        fdata = _load_frame(recording_dir, mask_dir, row, crop_config)
        prob = _predict_cage_prob(model, fdata['image_tensor'], device)
        frames_data.append(fdata)
        cage_probs.append(prob)

        p_min, p_max, p_mean = float(prob.min()), float(prob.max()), float(prob.mean())
        print(f"  Frame {fdata['frame_nr']:>7d}: "
              f"min={p_min:.4f}  max={p_max:.4f}  mean={p_mean:.4f}")
        if p_max - p_min < 0.01:
            print(f"  [WARN] Kollaps bestätigt — keine räumliche Differenzierung "
                  f"auf Frame {fdata['frame_nr']}")

    output_png = Path(args.output_png)
    _build_figure(frames_data, cage_probs, args.recording, ckpt_info, output_png)
    print(f"\n  Figure gespeichert: {output_png}")


if __name__ == '__main__':
    main()
