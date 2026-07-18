"""
debug_circlefit.py – Kreisfit-Debug mit Maskendatei-Dialog
===========================================================
Wählt eine PNG-Maske (aus mask_generator) per Dateidialog aus,
führt Konturextraktion + Kreisfit durch und zeigt das Ergebnis.

Ausgabe-Plot:
    Grün  – extrahierte Außenkontur (Pixel)
    Blau  – gefitteter Kreis + Mittelpunkt (gleiche Farbe)

Aufruf:
    python -m Yang_Algorithmus.tests.debug_circlefit
"""

import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from tkinter import Tk, filedialog

from Yang_Algorithmus.pipeline.centroid import (
    extract_ring_contour,
    fit_circle_least_squares,
)

CONTOUR_COLOR = "#00e676"   # Grün  – Außenkontur
CIRCLE_COLOR  = "#2196F3"   # Blau  – Kreisfit + Mittelpunkt


def _pick_mask_file() -> Path:
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path_str = filedialog.askopenfilename(
        title="Maske auswählen (PNG aus mask_generator)",
        filetypes=[("PNG-Dateien", "*.png"), ("Alle Dateien", "*.*")],
    )
    root.destroy()
    if not path_str:
        print("Kein Datei ausgewählt – Abbruch.")
        sys.exit(0)
    return Path(path_str)


def main() -> None:
    mask_path = _pick_mask_file()
    print(f"Maske: {mask_path}")

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        sys.exit(f"Fehler: Maske nicht ladbar – {mask_path}")

    print(f"Shape   : {mask.shape}")
    print(f"Unique  : {np.unique(mask)}")
    print(f"Weiß    : {(mask > 0).sum()} px  ({(mask > 0).mean()*100:.1f}%)")

    # --- Schritt 1: Konturextraktion ---
    points = extract_ring_contour(mask)
    print(f"\nSchritt 1 – Außenkontur: {len(points)} Punkte")
    if len(points) >= 5:
        print(f"  x  [{points[:,0].min():.0f} … {points[:,0].max():.0f}]  "
              f"y  [{points[:,1].min():.0f} … {points[:,1].max():.0f}]")
    else:
        sys.exit("  → Zu wenige Punkte für Kreisfit.")

    # --- Schritt 2: Kreisfit ---
    result = fit_circle_least_squares(points)
    if result is None:
        sys.exit("Schritt 2 – Kreisfit: r² ≤ 0, kein gültiger Kreis.")

    cx, cy, r = result
    print(f"\nSchritt 2 – Kreisfit:")
    print(f"  Mittelpunkt : ({cx:.2f}, {cy:.2f}) px")
    print(f"  Radius      : {r:.2f} px")

    dist = np.sqrt((points[:, 0] - cx) ** 2 + (points[:, 1] - cy) ** 2)
    res  = dist - r
    print(f"\nResiduen (Abstand vom Kreisrand):")
    print(f"  mean = {np.abs(res).mean():.3f} px")
    print(f"  max  = {np.abs(res).max():.3f} px")
    print(f"  std  = {res.std():.3f} px")

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(mask, cmap="gray", origin="upper")

    ax.scatter(
        points[:, 0], points[:, 1],
        s=2, c=CONTOUR_COLOR, linewidths=0,
        label=f"Außenkontur  ({len(points)} Pkt)",
        zorder=2,
    )

    theta = np.linspace(0, 2 * np.pi, 720)
    ax.plot(
        cx + r * np.cos(theta),
        cy + r * np.sin(theta),
        color=CIRCLE_COLOR, lw=1.8,
        label=f"Kreisfit  r = {r:.1f} px",
        zorder=3,
    )

    ax.plot(
        cx, cy, "o",
        color=CIRCLE_COLOR, ms=9, mew=0,
        label=f"Mittelpunkt  ({cx:.1f}, {cy:.1f})",
        zorder=4,
    )

    ax.set_title(mask_path.name, fontsize=10)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.85)
    ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
