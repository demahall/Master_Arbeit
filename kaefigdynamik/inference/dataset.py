"""Minimales Bild-Dataset für die Inferenz (keine Masken/metadata.csv nötig).

Extrahiert aus mittelpunkt_csv.py (Repo-Umbau U3, unveraendert). Funktioniert
auf JEDEM Ordner mit .tif-Dateien, unabhaengig davon ob dafuer eine .mat
oder metadata.csv existiert - das macht InferenceDataset zur Grundlage fuer
den Anwenden-Pfad (U5, predict_centroids.py) auf neuen Aufnahmen.

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _parse_frame_nr(image_id: str) -> int:
    """'Y Camera-000001.tif' → -1,  'Y Camera000001.tif' → 1.  Kein Muster → 0."""
    m = re.search(r'(-?\d+)\.tif$', image_id)
    return int(m.group(1)) if m else 0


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
