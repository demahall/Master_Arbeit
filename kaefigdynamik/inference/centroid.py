"""Centroid-Extraktion: Segmentierungsmaske → Ellipsenfit → Mittelpunkt [px].

Aus der segmentierten Käfigmaske werden die Außenkontur-Pixel extrahiert.
Eine Ellipse wird per cv2.fitEllipseDirect (Fitzgibbon-Pilu-Fisher 1999) auf
die Konturpunkte gefittet. Der Ellipsenmittelpunkt ist der geschätzte
Käfig-Mittelpunkt.

Importiert von evaluate.py, predict.py, scripts/train/evaluate.py sowie
weiteren Inferenz-/Diagnose-Tools.

Author: Danil Almahalli
Date: September 2026
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Optional


# ===========================================================================
# ELLIPSENFIT (cv2.fitEllipseDirect, Fitzgibbon-Pilu-Fisher 1999)
# ===========================================================================

def fit_ellipse_direct(
    points: np.ndarray,
) -> Optional[tuple[float, float, float, float, float]]:
    """Ellipsenfit via cv2.fitEllipseDirect (Fitzgibbon-Pilu-Fisher 1999).

    Parameters
    ----------
    points : np.ndarray, shape (N, 2)
        float64, (x, y)-Koordinaten der Kantenpixel.

    Returns
    -------
    cx : float
    cy : float
    a : float
        Große Halbachse [px].
    b : float
        Kleine Halbachse [px].
    angle_deg : float
        Orientierung der großen Halbachse a in [0, 180) (nicht die von
        cv2.fitEllipseDirect roh zurückgegebene Rechteck-Rotation).

        Oder None (statt des 5-Tupels), wenn zu wenige Punkte vorliegen oder
        cv2.fitEllipseDirect einen Fehler wirft.
    """
    if len(points) < 5:
        return None

    pts32 = points.astype(np.float32).reshape(-1, 1, 2)
    try:
        (cx, cy), (w, h), angle_deg = cv2.fitEllipseDirect(pts32)
    except cv2.error:
        return None

    # cv2.fitEllipseDirect gibt (w, h) als Achsen der Rotated-Rect-Box und
    # angle_deg als Rotation der w-Achse zurück. Ist h die groessere Achse
    # (h > w), zeigt angle_deg auf die KLEINE Achse -> +90 Grad korrigieren,
    # sonst zeigt die grosse Halbachse a in die falsche Richtung (Bugfix
    # 23.08.2026: vorher wurde angle_deg beim w/h-Swap nicht mitgedreht).
    if w >= h:
        a_full, b_full, theta_deg = w, h, angle_deg
    else:
        a_full, b_full, theta_deg = h, w, angle_deg + 90.0
    a, b = a_full / 2.0, b_full / 2.0
    if a <= 0 or b <= 0:
        return None
    angle_deg = theta_deg % 180.0

    return float(cx), float(cy), float(a), float(b), float(angle_deg)


# ===========================================================================
# KANTENEXTRAKTION AUS MASKE
# ===========================================================================

def extract_ring_contour(mask: np.ndarray) -> np.ndarray:
    """Extrahiert die Außenkontur des Käfig-Rings aus der Segmentierungsmaske.

    Verwendet die größte RETR_EXTERNAL-Kontur direkt (ohne ConvexHull,
    revidiert 30.07.2026): die konvexe Hülle erzeugte einen systematischen
    Auswärts-Bias (False Positives wurden voll mitgenommen, Einbuchtungen
    überbrückt), der bei guter Segmentierung (IoU >95%) die dominante
    Fehlerquelle war statt Schutzmaßnahme.

    Parameters
    ----------
    mask : np.ndarray, shape (H, W)
        uint8 {0, 1} oder {0, 255}.

    Returns
    -------
    points : np.ndarray, shape (N, 2)
        float64, (x, y)-Koordinaten der Konturpixel; leer (shape (0, 2))
        wenn keine Kontur gefunden wurde.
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
) -> tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Hauptfunktion: Segmentierungsmaske → Käfig-Ellipse (cx, cy, a, b, angle_deg).

    Ablauf:
        1. Außenkontur des Rings extrahieren
        2. Ellipsenfit via cv2.fitEllipseDirect auf Konturpunkte
        3. Ellipsenmittelpunkt = Käfig-Mittelpunkt

    Parameters
    ----------
    mask : np.ndarray, shape (H, W)
        uint8, binäre Käfigmaske.

    Returns
    -------
    cx : float or None
    cy : float or None
    a : float or None
    b : float or None
    angle_deg : float or None
        In Netzwerkauflösung (z.B. 512×512); alle fünf None, wenn kein Fit
        berechenbar ist (< 5 Konturpunkte oder cv2-Fehler).
    """
    points = extract_ring_contour(mask)

    if len(points) < 5:
        return None, None, None, None, None

    result = fit_ellipse_direct(points)
    if result is None:
        return None, None, None, None, None

    return result  # (cx, cy, a, b, angle_deg)


def compute_centroid_deviation(
    pred_cx: float, pred_cy: float,
    gt_cx:   float, gt_cy:   float,
    scale:   float = 1.0,
    pixel_to_mm: float = None,
) -> dict:
    """Berechnet Centroid Deviation zwischen Vorhersage und Holland-GT.

    Parameters
    ----------
    pred_cx : float
    pred_cy : float
        Vorhergesagter Mittelpunkt [Netzwerk-px].
    gt_cx : float
    gt_cy : float
        Holland-Mittelpunkt [Netzwerk-px] (bereits skaliert).
    scale : float, optional
        Für Rücktransformation (nicht benötigt hier, Default 1.0).
    pixel_to_mm : float or None, optional
        Kalibrierungsfaktor [mm/px], None → nur Pixel.

    Returns
    -------
    result : dict
        'deviation_px', und bei gesetztem pixel_to_mm zusätzlich
        'deviation_mm' und 'f3_met' (≤ 0.02 mm).
    """
    dev_px = np.sqrt((pred_cx - gt_cx)**2 + (pred_cy - gt_cy)**2)
    result = {'deviation_px': dev_px}

    if pixel_to_mm is not None:
        result['deviation_mm'] = dev_px * pixel_to_mm
        result['f3_met'] = result['deviation_mm'] <= 0.02

    return result


