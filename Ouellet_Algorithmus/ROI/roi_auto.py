"""
Automatische ROI-Bestimmung nach Ouellet & Hébert (2007)
=========================================================
Abschnitt: Edge Transition Region

Vorgehen:
  1. Gradientenmagnitude im groben Suchbereich berechnen
  2. Bimodale Verteilung → automatischer Schwellwert (Otsu)
     Zitat: "a clear bimodal distribution of the gradient magnitude
             allows the setting of an automatic threshold"
  3. Morphologische Dilatation (Standard: 2×)
     Zitat: "doubling the area of the region with a dilation process"
  4. Schnitt mit grober Maske → finale Edge Transition Mask

Verwendung
----------
    from ouellet_detector.roi_auto import compute_auto_mask

    # Einmalig: grobe Maske aus ROI-Selektor
    coarse_mask = create_ring_mask(gray.shape, cx, cy, a, b, ang, off_out, off_in)

    # Pro Bild: automatische Verfeinerung
    fine_mask, info = compute_auto_mask(gray, coarse_mask)
    result = detector.fit(image, mask=fine_mask)
"""

import cv2
import numpy as np
from typing import Tuple
from dataclasses import dataclass


@dataclass
class AutoMaskInfo:
    """Diagnoseinformationen der automatischen ROI-Bestimmung."""
    threshold_abs:    float        # Otsu-Schwellwert in Gradienteneinheiten
    threshold_pct:    float        # Schwellwert als % des Maximalwerts
    n_edge_pixels:    int          # Pixel nach Schwellwert (vor Dilatation)
    n_final_pixels:   int          # Pixel nach Dilatation
    n_coarse_pixels:  int          # Pixel im groben Suchbereich
    grad_max:         float        # Maximale Gradientenmagnitude
    n_dilations:      int          # Anzahl Dilatationen
    is_bimodal:       bool         # Heuristik: war die Verteilung bimodal?
    grad_histogram:   np.ndarray   # Histogramm (für Visualisierung)
    hist_edges:       np.ndarray   # Bin-Kanten des Histogramms


def create_ring_mask(shape: Tuple[int, int],
                     cx: float, cy: float,
                     a: float, b: float,
                     angle_deg: float,
                     offset_outer: int,
                     offset_inner: int) -> np.ndarray:
    """
    Erstellt eine binäre Ringmaske.

    Parameters
    ----------
    shape        : (H, W) des Originalbilds
    cx, cy       : Ellipsenmittelpunkt
    a, b         : Halbachsen (a >= b)
    angle_deg    : Orientierung
    offset_outer : px, Ellipse wächst nach außen
    offset_inner : px, Ellipse schrumpft nach innen

    Returns
    -------
    mask : np.ndarray, uint8, shape (H, W)
        255 im Ring, 0 außerhalb
    """
    mask = np.zeros(shape[:2], dtype=np.uint8)
    center = (int(round(cx)), int(round(cy)))
    ang    = float(angle_deg)

    # Äußere Ellipse: gefüllt weiß
    a_out = max(1, int(round(a + offset_outer)))
    b_out = max(1, int(round(b + offset_outer)))
    cv2.ellipse(mask, center, (a_out, b_out), ang, 0, 360, 255, -1)

    # Innere Ellipse: gefüllt schwarz (Loch)
    a_in = max(1, int(round(a - offset_inner)))
    b_in = max(1, int(round(b - offset_inner)))
    cv2.ellipse(mask, center, (a_in, b_in), ang, 0, 360, 0, -1)

    return mask


def bounding_box(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Minimales Rechteck um die Maske (für effizientes Cropping).
    Returns (x, y, w, h).
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return (0, 0, mask.shape[1], mask.shape[0])
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def compute_auto_mask(gray: np.ndarray,
                      coarse_mask: np.ndarray,
                      n_dilations: int = 2,
                      dilation_kernel_size: int = 3,
                      n_hist_bins: int = 64,
                      return_steps: bool = False):
    """
    Automatische Edge-Transition-Maske nach Ouellet & Hébert (2007).

    Parameters
    ----------
    gray               : Graustufenbild (uint8 oder float)
    coarse_mask        : Grober Suchbereich (uint8, 255=aktiv)
                         Kommt aus create_ring_mask() + roi_selector
    n_dilations        : Anzahl morphologischer Dilatationen (Ouellet: 2)
    dilation_kernel_size: Größe des Dilatationskernels (3 = 3×3)
    n_hist_bins        : Auflösung des Histogramms (für Visualisierung)

    Returns
    -------
    fine_mask : np.ndarray (uint8)
        Finale Edge-Transition-Maske, geschnitten mit coarse_mask.
        255 = aktiver Pixel, 0 = ignoriert.
    info : AutoMaskInfo
        Diagnoseinformationen (Schwellwert, Pixelzahlen, Histogramm).
    """
    # ── Gradientenmagnitude (5×5 Gaußscher Ableitungsfilter) ─────────────────
    from Ouellet_Algorithmus.Detector.gradient import _KX, _KY

    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    g = gray.astype(np.float64)


    Iu  = cv2.filter2D(g, cv2.CV_64F, _KX)
    Iv  = cv2.filter2D(g, cv2.CV_64F, _KY)
    mag = np.sqrt(Iu**2 + Iv**2)

    # ── Nur Werte im groben Suchbereich ──────────────────────────────────────
    in_coarse = coarse_mask > 0
    grad_vals  = mag[in_coarse]          # 1D-Array der Gradientenwerte im Ring
    n_coarse   = int(in_coarse.sum())
    grad_max   = float(grad_vals.max()) if len(grad_vals) else 1.0

    # ── Histogramm für Visualisierung ─────────────────────────────────────────
    hist, edges = np.histogram(grad_vals, bins=n_hist_bins,
                               range=(0, grad_max))

    # ── Otsu-Schwellwert auf Gradientenbeträgen ───────────────────────────────
    # Otsu NUR auf ROI-Pixeln: grad_vals als 1-Zeilen-Array übergeben.
    # Nicht als 2D-Vollbild (Nullen außerhalb dominieren sonst das Histogramm
    # und ziehen die Schwelle systematisch zu niedrig).
    grad_vals_uint8 = np.clip(
        grad_vals / (grad_max + 1e-10) * 255, 0, 255
    ).astype(np.uint8).reshape(1, -1)   # (1, N_roi) für cv2.threshold

    otsu_thresh_norm, _ = cv2.threshold(
        grad_vals_uint8, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    # Schwellwert zurück in Gradienteneinheiten
    thresh_abs = float(otsu_thresh_norm) / 255.0 * grad_max
    thresh_pct = float(otsu_thresh_norm) / 255.0 * 100.0

    # Bimodalitäts-Heuristik: Schwellwert sollte zwischen 20% und 80%
    # des Maximalwerts liegen – sonst ist die Verteilung eher unimodal
    is_bimodal = 0.20 * grad_max < thresh_abs < 0.80 * grad_max

    # ── Binärmaske: Pixel mit hohem Gradienten ────────────────────────────────
    edge_mask = np.zeros(gray.shape, dtype=np.uint8)
    edge_mask[in_coarse & (mag >= thresh_abs)] = 255
    n_edge = int((edge_mask > 0).sum())

    # ── Morphologische Dilatation (Ouellet: 2×) ───────────────────────────────
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (dilation_kernel_size, dilation_kernel_size)
    )
    dilated = edge_mask.copy()

    # 2-mal Dilatation
    for _ in range(n_dilations):
        dilated = cv2.dilate(dilated, kernel)

    # ── Schnitt mit grober Maske ──────────────────────────────────────────────
    fine_mask = cv2.bitwise_and(dilated, coarse_mask)
    n_final   = int((fine_mask > 0).sum())

    info = AutoMaskInfo(
        threshold_abs   = thresh_abs,
        threshold_pct   = thresh_pct,
        n_edge_pixels   = n_edge,
        n_final_pixels  = n_final,
        n_coarse_pixels = n_coarse,
        grad_max        = grad_max,
        n_dilations     = n_dilations,
        is_bimodal      = is_bimodal,
        grad_histogram  = hist,
        hist_edges      = edges,
    )

    if return_steps:
        steps = {
            'gradient_magnitude': mag,
            'otsu_threshold':     thresh_abs,
            'mask_after_otsu':    edge_mask,
            'final_mask':         fine_mask,
        }
        return fine_mask, info, steps

    return fine_mask, info
