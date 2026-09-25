"""
test_evaluate_boundary_iou.py – Unit-Test: fill_outer_contour() + boundary_iou()

Verifiziert die Boundary-IoU-Ergänzung in evaluate.py (Postprocessing-
Diagnostik: Region-IoU kann Kontur-Wackeln verdecken, das über den
Ellipsenfit die Zentroid-Präzision beeinflusst).

Szenarien (siehe CLAUDE.md-Task "Boundary IoU in Test-Eval integrieren"):
    1. Perfekte Ringmaske vs. um 1px verschobene Ringmaske
       -> boundary_iou < 1.0, single_contour=True.
    2. Leere Maske (eine Seite ohne Kontur) -> (NaN, False).
    3. Fragmentierte Vorhersage-Maske (Ring + isolierter FP-Blob, 2 Konturen)
       -> single_contour=False, boundary_iou identisch zur unfragmentierten
       Variante (wird auf der größten Kontur berechnet, Blob wird ignoriert).

DD#36 (inference_ms = Forward-Pass + Ellipsenfit, exkl. Preprocessing) bleibt
unberührt: boundary_iou() wird in evaluate_recording_cross_domain() erst NACH
dem gemessenen t0..t_fit-Block aufgerufen (Code-Review, kein Modell/Timing-
Zugriff in diesem Unit-Test nötig).
"""

import numpy as np
import cv2

from Yang_Algorithmus.pipeline.evaluate import (
    fill_outer_contour,
    boundary_iou,
    _boundary_band,
)

IMG_SIZE = 200
CENTER = (100, 100)
RADIUS = 80


def _filled_circle_mask(center=CENTER, radius=RADIUS) -> np.ndarray:
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    cv2.circle(mask, center, radius, color=1, thickness=-1)
    return mask


def test_fill_outer_contour_empty_mask_returns_none():
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    filled, n_contours = fill_outer_contour(mask)
    assert filled is None
    assert n_contours == 0


def test_fill_outer_contour_single_contour_count():
    mask = _filled_circle_mask()
    filled, n_contours = fill_outer_contour(mask)
    assert filled is not None
    assert n_contours == 1


def test_fill_outer_contour_picks_largest_of_multiple():
    mask = _filled_circle_mask()
    mask[5:12, 5:12] = 1  # isolierter kleinerer Blob, 2. Kontur
    filled, n_contours = fill_outer_contour(mask)
    assert n_contours == 2
    # Blob-Pixel duerfen NICHT in der gefuellten Scheibe enthalten sein
    assert filled[8, 8] == 0
    assert filled[CENTER[1], CENTER[0]] == 1


def test_boundary_iou_shifted_ring_less_than_one_single_contour_true():
    gt_mask = _filled_circle_mask()
    pred_mask = _filled_circle_mask(center=(CENTER[0] + 1, CENTER[1]))

    iou, single_contour = boundary_iou(pred_mask, gt_mask, d=1)

    assert single_contour is True
    assert 0.0 < iou < 1.0


def test_boundary_iou_identical_masks_close_to_one():
    mask = _filled_circle_mask()
    iou, single_contour = boundary_iou(mask, mask, d=1)
    assert single_contour is True
    assert iou == 1.0


def test_boundary_iou_empty_pred_returns_nan_false():
    gt_mask = _filled_circle_mask()
    pred_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

    iou, single_contour = boundary_iou(pred_mask, gt_mask, d=1)

    assert np.isnan(iou)
    assert single_contour is False


def test_boundary_band_symmetric_inside_and_outside_contour():
    """T20: symmetrischer Streifen (dilate XOR erode) - der Boundary-Streifen
    einer gefüllten Scheibe enthält bei d=1 Pixel sowohl INNERHALB als auch
    AUSSERHALB der Originalkontur (Cheng et al. 2021, beidseitig)."""
    filled = np.zeros((10, 10), dtype=np.uint8)
    cv2.circle(filled, (5, 5), 3, color=1, thickness=-1)

    band = _boundary_band(filled, d=1)
    filled_bool = filled.astype(bool)

    inner_part = band & filled_bool   # Streifen innerhalb der Originalkontur
    outer_part = band & ~filled_bool  # Streifen außerhalb der Originalkontur

    assert inner_part.any(), "Streifen muss Pixel innerhalb der Kontur enthalten"
    assert outer_part.any(), "Streifen muss Pixel außerhalb der Kontur enthalten"


def test_boundary_iou_fragmented_pred_matches_largest_contour_only():
    gt_mask = _filled_circle_mask()
    pred_clean = _filled_circle_mask(center=(CENTER[0] + 1, CENTER[1]))
    pred_fragmented = pred_clean.copy()
    pred_fragmented[5:12, 5:12] = 1  # isolierter FP-Blob, weit weg vom Ring

    iou_clean, single_clean = boundary_iou(pred_clean, gt_mask, d=1)
    iou_fragmented, single_fragmented = boundary_iou(pred_fragmented, gt_mask, d=1)

    assert single_clean is True
    assert single_fragmented is False
    # Blob wird ignoriert (groesste Kontur = Ring) -> identischer IoU-Wert
    assert iou_fragmented == iou_clean
