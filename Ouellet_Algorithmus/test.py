import sys
import tkinter as tk
from tkinter import filedialog
import json
import cv2
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from Ouellet_Algorithmus.ROI.roi_auto import create_ring_mask, bounding_box, compute_auto_mask
from Ouellet_Algorithmus.Detector.detector import OuelletEllipseDetector
from Ouellet_Algorithmus.Visualisierung.visualisierung_test import show_roi_steps


def _restore_roi(roi: dict) -> dict:
    roi["ellipse_fit"] = tuple(roi["ellipse_fit"])
    roi["points"]      = [tuple(p) for p in roi["points"]]
    return roi


def analyse_region(gray: np.ndarray, roi_data: dict, label: str) -> None:
    """
    Coarse mask → Fine mask → Detektion → show_roi_steps für eine ROI.
    roi_data["ellipse_fit"] ist in Original-Bildkoordinaten.
    """
    cx, cy, a, b, ang = roi_data["ellipse_fit"]

    coarse_full = create_ring_mask(
        gray.shape, cx, cy, a, b, ang,
        roi_data["offset_outer"], roi_data["offset_inner"])

    x0, y0, w, h = bounding_box(coarse_full)
    crop         = gray[y0:y0+h, x0:x0+w]
    coarse_crop  = coarse_full[y0:y0+h, x0:x0+w]

    fine_mask, info = compute_auto_mask(crop, coarse_crop, n_dilations=2)

    detector = OuelletEllipseDetector()
    result = detector.fit(image=crop, mask=fine_mask)

    print(f"\n[{label}] Zentrum (Originalbild): "
          f"({result.x_center + x0:.3f}, {result.y_center + y0:.3f})  "
          f"a={result.a:.3f}  b={result.b:.3f}  θ={result.angle_deg:.2f}°")

    # Ellipse_fit in Crop-Koordinaten für show_roi_steps
    roi_crop = roi_data.copy()
    roi_crop["ellipse_fit"] = (cx - x0, cy - y0, a, b, ang)

    show_roi_steps(crop, coarse_crop, fine_mask, info, roi_crop)


if __name__ == "__main__":

    # ── 1. Dateien auswählen ─────────────────────────────────────────────────
    root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)

    tif_path = filedialog.askopenfilename(
        title="TIF-Bild auswählen",
        filetypes=[("TIFF-Bilder", "*.tif *.tiff"), ("Alle Dateien", "*.*")])

    roi_path = filedialog.askopenfilename(
        title="ROI-Cache auswählen  (*_roi_cache.json)",
        filetypes=[("JSON", "*.json")])
    root.destroy()

    if not tif_path or not roi_path:
        print("Abbruch."); exit()

    # ── 2. Daten laden ───────────────────────────────────────────────────────
    img_bgr = cv2.imread(tif_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError(f"Bild nicht lesbar: {tif_path}")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    with open(roi_path) as f:
        cache = json.load(f)

    cage_roi  = _restore_roi(cache["bearing_cage_roi"])
    outer_roi = _restore_roi(cache["outer_ring_roi"])

    # ── 3. Käfig-Analyse ─────────────────────────────────────────────────────
    print("\n" + "=" * 52)
    print("  KÄFIG-ANALYSE")
    print("=" * 52)
    analyse_region(gray, cage_roi, "Käfig")

    # ── 4. Außenring-Analyse ─────────────────────────────────────────────────
    print("\n" + "=" * 52)
    print("  AUSSENRING-ANALYSE")
    print("=" * 52)
    analyse_region(gray, outer_roi, "Außenring")
