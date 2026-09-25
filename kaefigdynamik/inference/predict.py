"""SAM-UNet Inferenz auf einem Aufnahme-Ordner → Mittelpunkte-CSV.

Extrahiert aus mittelpunkt_csv.py (Repo-Umbau U3, unveraendert). eval_frame_set
ist optional - None (Default) verarbeitet ALLE .tif-Dateien im Ordner (siehe
InferenceDataset), unabhaengig von metadata.csv/.mat. Das ist die Grundlage
fuer den Anwenden-Pfad (U5, scripts/apply/predict_centroids.py) auf neuen
Aufnahmen ohne Trainings-Infrastruktur.

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from kaefigdynamik.inference.centroid import extract_centroid_from_mask
from kaefigdynamik.inference.dataset import InferenceDataset, _parse_frame_nr
from kaefigdynamik.inference.model_loading import _load_model_from_checkpoint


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
            # inference_ms = Forward-Pass (infer_ms_per_img) + Ellipsenfit (centroid_ms).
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
