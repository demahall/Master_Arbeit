"""
centroid.py – Centroid Extraction (Phase 5)
============================================

Maske → Kreisfit → Mittelpunkt [px] → Vergleich mit Holland [mm]

Methode:
    Aus der segmentierten Käfigmaske werden die Kantenpixel extrahiert.
    Ein Kreis wird per Least-Squares-Fit (SVD) auf die Kantenpunkte gefittet.
    Der Kreismittelpunkt ist der geschätzte Käfig-Mittelpunkt.

    Entspricht Yang et al. Section 2.3:
    "the least squares method employed in APMT-SAM-UNet demonstrates
     superior performance in estimating the center of segmented cage pixels"

Warum Least-Squares statt Koordinaten-Mittelwert?
    Beim Mittelwert aller Käfig-Pixel hat die Ring-Fläche Einfluss –
    Taschen und Kugeln (als Lücken) verzerren das Ergebnis.
    Der Kreisfit auf die Kontur ist robuster gegen solche Inhomogenitäten.
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Optional


# ===========================================================================
# KREISFIT (Least-Squares, nach Yang et al.)
# ===========================================================================

def fit_circle_least_squares(
    points: np.ndarray,
) -> Optional[tuple[float, float, float]]:
    """
    Algebraischer Least-Squares Kreisfit auf 2D-Punktwolke.

    Minimiert: Σ (x² + y² + Dx + Ey + F)²
    Lösung über SVD → robust, kein Iterationsverfahren nötig.

    Eingang
    -------
    points : [N, 2] float64, (x, y)-Koordinaten der Kantenpixel

    Rückgabe
    --------
    (cx, cy, r) oder None wenn zu wenige Punkte
    """
    if len(points) < 5:
        return None

    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)

    # Algebraisches System: [x, y, 1] · [D, E, F]ᵀ = -(x² + y²)
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x**2 + y**2)

    # Least-Squares via SVD (stabiler als Normalengleichung)
    result, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    D, E, F = result

    cx = -D / 2.0
    cy = -E / 2.0
    r2 = cx**2 + cy**2 - F
    if r2 <= 0:
        return None
    r = np.sqrt(r2)

    return cx, cy, r


# ===========================================================================
# KANTENEXTRAKTION AUS MASKE
# ===========================================================================

def extract_ring_contour(mask: np.ndarray) -> np.ndarray:
    """
    Extrahiert die Außenkontur des Käfig-Rings aus der Segmentierungsmaske.

    Eingang
    -------
    mask : [H, W] uint8 {0, 1} oder {0, 255}

    Rückgabe
    --------
    [N, 2] float64 (x, y)-Koordinaten der Konturpixel
    """
    # Normalisieren auf {0, 255}
    if mask.max() <= 1:
        mask_255 = (mask * 255).astype(np.uint8)
    else:
        mask_255 = mask.astype(np.uint8)

    # Kontur finden (extern = Außenring, intern = Innenring)
    contours, _ = cv2.findContours(
        mask_255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        return np.empty((0, 2))

    # Größte Kontur = Außenrand des Käfigs
    largest = max(contours, key=cv2.contourArea)
    points = largest.reshape(-1, 2).astype(np.float64)
    return points


# ===========================================================================
# HAUPT-API: MASKE → MITTELPUNKT
# ===========================================================================

def extract_centroid_from_mask(
    mask: np.ndarray,
) -> tuple[Optional[float], Optional[float]]:
    """
    Hauptfunktion: Segmentierungsmaske → Käfig-Mittelpunkt (cx, cy).

    Ablauf:
        1. Außenkontur des Rings extrahieren
        2. Least-Squares Kreisfit auf Konturpunkte
        3. Kreismittelpunkt = Käfig-Mittelpunkt

    Eingang
    -------
    mask : [H, W] uint8, binäre Käfigmaske

    Rückgabe
    --------
    (cx, cy) in Pixel (Netzwerkauflösung, z.B. 512×512)
    oder (None, None) wenn kein Mittelpunkt berechenbar
    """
    points = extract_ring_contour(mask)

    if len(points) < 5:
        return None, None

    result = fit_circle_least_squares(points)
    if result is None:
        return None, None

    cx, cy, _ = result
    return cx, cy


def compute_centroid_deviation(
    pred_cx: float, pred_cy: float,
    gt_cx:   float, gt_cy:   float,
    scale:   float = 1.0,
    pixel_to_mm: float = None,
) -> dict:
    """
    Berechnet Centroid Deviation zwischen Vorhersage und Holland-GT.

    Eingang
    -------
    pred_cx, pred_cy : Vorhergesagter Mittelpunkt [Netzwerk-px]
    gt_cx, gt_cy     : Holland-Mittelpunkt [Netzwerk-px] (bereits skaliert)
    scale            : Für Rücktransformation (nicht benötigt hier)
    pixel_to_mm      : Kalibrierungsfaktor [mm/px], None → nur Pixel

    Rückgabe
    --------
    dict mit 'deviation_px' und optional 'deviation_mm'
    """
    dev_px = np.sqrt((pred_cx - gt_cx)**2 + (pred_cy - gt_cy)**2)
    result = {'deviation_px': dev_px}

    if pixel_to_mm is not None:
        result['deviation_mm'] = dev_px * pixel_to_mm
        result['f3_met'] = result['deviation_mm'] <= 0.02

    return result


# ===========================================================================
# VISUALISIERUNG (für Debug / Thesis-Abbildungen)
# ===========================================================================

def visualize_centroid(
    image:   np.ndarray,
    mask:    np.ndarray,
    pred_cx: float, pred_cy: float,
    gt_cx:   float = None, gt_cy: float = None,
    save_path: Path = None,
) -> np.ndarray:
    """
    Erzeugt Overlay-Visualisierung für Debug und Thesis-Abbildungen.

    Zeigt:
        Rohbild + Segmentierungsmaske (grün) +
        Vorhergesagter Mittelpunkt (blau +) +
        Holland-Mittelpunkt (rot +, falls angegeben)

    Rückgabe: BGR-Bild [H, W, 3]
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if image.ndim == 2:
        display = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 3:
        display = image.copy()
    else:
        display = image[..., :3].copy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Rohbild + Mittelpunkte
    axes[0].imshow(display)
    axes[0].plot(pred_cx, pred_cy, 'b+', ms=15, mew=2, label='Modell')
    if gt_cx is not None:
        axes[0].plot(gt_cx, gt_cy, 'r+', ms=15, mew=2, label='Holland GT')
        dev = np.sqrt((pred_cx-gt_cx)**2+(pred_cy-gt_cy)**2)
        axes[0].set_title(f'Mittelpunkte | Dev={dev:.2f}px')
    else:
        axes[0].set_title('Rohbild + Mittelpunkt')
    axes[0].legend(fontsize=8)
    axes[0].axis('off')

    # Maske
    axes[1].imshow(mask, cmap='gray')
    axes[1].plot(pred_cx, pred_cy, 'b+', ms=15, mew=2)
    axes[1].set_title('Segmentierungsmaske')
    axes[1].axis('off')

    # Overlay
    if mask.max() <= 1:
        mask_255 = (mask * 255).astype(np.uint8)
    else:
        mask_255 = mask.astype(np.uint8)
    green = np.zeros_like(display)
    green[mask_255 > 0] = [0, 180, 0]
    overlay = cv2.addWeighted(display, 0.65, green, 0.35, 0)
    axes[2].imshow(overlay)
    axes[2].plot(pred_cx, pred_cy, 'b+', ms=15, mew=2, label='Modell')
    if gt_cx is not None:
        axes[2].plot(gt_cx, gt_cy, 'r+', ms=15, mew=2, label='Holland')
    axes[2].set_title('Overlay')
    axes[2].legend(fontsize=8)
    axes[2].axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    return overlay