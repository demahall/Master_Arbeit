import sys
import tkinter as tk
from tkinter import filedialog
import json
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from Ouellet_Algorithmus.Visualisierung.visualisierung_test import show_roi_steps


def _restore_roi(roi: dict) -> dict:
    roi["ellipse_fit"] = tuple(roi["ellipse_fit"])
    roi["points"]      = [tuple(p) for p in roi["points"]]
    return roi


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

    with open(roi_path) as f:
        cache = json.load(f)

    cage_roi  = _restore_roi(cache["bearing_cage_roi"])
    outer_roi = _restore_roi(cache["outer_ring_roi"])

    # ── 3. Käfig-Analyse ─────────────────────────────────────────────────────
    print("\n" + "=" * 52)
    print("  KÄFIG-ANALYSE")
    print("=" * 52)
    show_roi_steps(img_bgr, cage_roi)

    # ── 4. Außenring-Analyse ─────────────────────────────────────────────────
    print("\n" + "=" * 52)
    print("  AUSSENRING-ANALYSE")
    print("=" * 52)
    show_roi_steps(img_bgr, outer_roi)
