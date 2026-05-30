import sys
import tkinter as tk
from tkinter import filedialog
import json
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from Ouellet_Algorithmus.ROI.roi_auto import create_ring_mask,compute_auto_mask
from Ouellet_Algorithmus.Detector.detector import OuelletEllipseDetector
from Ouellet_Algorithmus.Visualisierung.visualisierung_test import (show_roi_steps)

if __name__ == "__main__":

    # ── 1. Dateien auswählen ─────────────────────────────────────────────────
    root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)

    npz_path = filedialog.askopenfilename(
        title="NPZ-Datei auswählen",
        filetypes=[("NumPy NPZ", "*.npz")])

    roi_path = filedialog.askopenfilename(
        title="ROI-Cache auswählen  (*_roi_cache.json)",
        filetypes=[("JSON", "*.json")])
    root.destroy()

    if not npz_path or not roi_path:
        print("Abbruch."); exit()

    # ── 2. Daten laden ───────────────────────────────────────────────────────
    data = np.load(npz_path)
    gray = data['crop']    # (H, W) uint8


    with open(roi_path) as f:
        roi_data = json.load(f)
    roi_data['ellipse_fit'] = tuple(roi_data['ellipse_fit'])

    # Nach dem Laden – Offset korrigieren
    bbox = data['bbox']  # (x0, y0, w, h) im Originalbild
    x0, y0 = int(bbox[0]), int(bbox[1])

    cx_o, cy_o, a, b, ang = roi_data['ellipse_fit']
    roi_data['ellipse_fit'] = (cx_o - x0, cy_o - y0, a, b, ang)

    # ── 3. Masken berechnen ──────────────────────────────────────────────────
    cx, cy, a, b, ang = roi_data['ellipse_fit']
    coarse_mask = create_ring_mask(
        gray.shape, cx, cy, a, b, ang,
        roi_data['offset_outer'], roi_data['offset_inner'])

    fine_mask, info = compute_auto_mask(gray, coarse_mask, n_dilations=2)

    # ── 4. Detektion ─────────────────────────────────────────────────────────
    result = OuelletEllipseDetector(min_gradient=5.0).fit(gray, mask=fine_mask)
    print(f"Zentrum: ({result.x_center:.3f}, {result.y_center:.3f})")

    # ── 5. Visualisierungen ──────────────────────────────────────────────────
    #show_gradient(gray, mask=fine_mask, roi_data=roi_data)
    #show_gradient_direction(gray, mask=fine_mask, roi_data=roi_data)
    #show_residuals(gray, result, mask=fine_mask, roi_data=roi_data)
    #show_angular_residuals(gray, result, mask=fine_mask, roi_data=roi_data)
    show_roi_steps(gray, coarse_mask, fine_mask, info, roi_data)




