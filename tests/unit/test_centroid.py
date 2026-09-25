"""
test_centroid.py – Unit-Test: Raw Contour statt ConvexHull (DD#6, Postprocessing)

Verifiziert die 30.07.2026er Aenderung an centroid.extract_ring_contour():
die groesste RETR_EXTERNAL-Kontur wird direkt an cv2.fitEllipseDirect
uebergeben, statt vorher eine ConvexHull ueber ALLE gefundenen Konturen
(inkl. getrennter False-Positive-Blobs) zu bilden.

Drei synthetische Szenarien (siehe CLAUDE.md-Task "ConvexHull durch Raw
Contour ersetzen"):
    1. Perfekte Kreismaske: Hull ist auf einer bereits konvexen Kontur ein
       No-Op -> altes und neues Verfahren liefern (fast) identischen Zentroid.
    2. Konkave Einbuchtung am Rand (ein zusammenhaengendes Objekt): Raw
       Contour folgt der Einbuchtung, die alte Hull-Variante ueberbrueckt sie
       -> messbare Zentroid-Differenz zwischen altem und neuem Verfahren.
    3. Isolierter False-Positive-Blob (zweites, kleineres Objekt, getrennt
       vom Ring): die alte Hull-Variante bildet die Huelle ueber BEIDE
       Konturen (vstack aller Konturen vor dem Hull) und wird dadurch nach
       aussen gezogen; das neue Verfahren waehlt nur die groesste Kontur
       (den Ring) und ignoriert den Blob vollstaendig -> neuer Zentroid ist
       naeher am wahren Mittelpunkt als der alte.
"""

import numpy as np
import cv2
import pytest

from Yang_Algorithmus.pipeline.centroid import (
    extract_ring_contour,
    fit_ellipse_direct,
    extract_centroid_from_mask,
)

IMG_SIZE = 200
CENTER = (100, 100)
RADIUS = 80


def _old_convex_hull_contour(mask: np.ndarray) -> np.ndarray:
    """Reproduziert die VOR DD#6 verwendete Kontur-Extraktion (ConvexHull über
    alle RETR_EXTERNAL-Konturen), um sie im Test gegen das neue Verhalten zu
    vergleichen."""
    mask_255 = (mask * 255).astype(np.uint8) if mask.max() <= 1 else mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask_255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2))
    all_points = np.vstack(contours)
    hull_points = cv2.convexHull(all_points)
    return hull_points.reshape(-1, 2).astype(np.float64)


def _filled_circle_mask() -> np.ndarray:
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    cv2.circle(mask, CENTER, RADIUS, color=1, thickness=-1)
    return mask


def test_perfect_circle_raw_contour_matches_hull_variant():
    """Konvexe Kontur: Hull war bereits ein No-Op -> neues und altes Verfahren
    liefern denselben Zentroid (innerhalb einer kleinen Toleranz)."""
    mask = _filled_circle_mask()

    new_points = extract_ring_contour(mask)
    old_points = _old_convex_hull_contour(mask)

    new_result = fit_ellipse_direct(new_points)
    old_result = fit_ellipse_direct(old_points)

    assert new_result is not None
    assert old_result is not None

    new_cx, new_cy = new_result[0], new_result[1]
    old_cx, old_cy = old_result[0], old_result[1]

    assert new_cx == pytest.approx(old_cx, abs=0.5)
    assert new_cy == pytest.approx(old_cy, abs=0.5)
    assert new_cx == pytest.approx(CENTER[0], abs=1.0)
    assert new_cy == pytest.approx(CENTER[1], abs=1.0)


def test_concave_notch_shifts_raw_contour_centroid():
    """Eine konkave Einbuchtung am Rand veraendert die Raw-Contour-Kontur,
    wird aber von der alten ConvexHull-Variante ueberbrueckt -> messbare
    Differenz zwischen altem und neuem Zentroid."""
    mask = _filled_circle_mask()
    # Einbuchtung: rechteckiger Ausschnitt am rechten Rand des Kreises.
    notch_x = CENTER[0] + RADIUS - 6
    mask[CENTER[1] - 6:CENTER[1] + 6, notch_x:notch_x + 8] = 0

    new_points = extract_ring_contour(mask)
    old_points = _old_convex_hull_contour(mask)

    new_result = fit_ellipse_direct(new_points)
    old_result = fit_ellipse_direct(old_points)

    assert new_result is not None
    assert old_result is not None

    dist = np.hypot(new_result[0] - old_result[0], new_result[1] - old_result[1])
    assert dist > 0.05


def test_isolated_false_positive_blob_ignored_by_largest_contour():
    """Ein kleiner, vom Ring getrennter False-Positive-Blob wird von der
    alten Hull-Variante (vstack aller Konturen) mit eingehüllt und zieht den
    Zentroid nach aussen. Die neue Variante (groesste Kontur) ignoriert den
    Blob -> neuer Zentroid liegt naeher am wahren Mittelpunkt."""
    mask = _filled_circle_mask()
    # Isolierter False-Positive-Blob, klar getrennt vom Ring.
    mask[5:12, 5:12] = 1

    new_points = extract_ring_contour(mask)
    old_points = _old_convex_hull_contour(mask)

    new_result = fit_ellipse_direct(new_points)
    old_result = fit_ellipse_direct(old_points)

    assert new_result is not None
    assert old_result is not None

    new_dist = np.hypot(new_result[0] - CENTER[0], new_result[1] - CENTER[1])
    old_dist = np.hypot(old_result[0] - CENTER[0], old_result[1] - CENTER[1])

    assert new_dist < old_dist
    assert new_dist == pytest.approx(0.0, abs=1.0)


def test_empty_mask_returns_none_tuple():
    """Degenerate Fall: leere Maske -> (None, None, None, None, None),
    konsistent zu evaluate.mask_to_center()."""
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    result = extract_centroid_from_mask(mask)
    assert result == (None, None, None, None, None)


def test_too_few_contour_points_returns_none_tuple():
    """Degenerate Fall: einzelnes Pixel liefert < 5 Konturpunkte -> None-Tupel."""
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    mask[100, 100] = 1
    result = extract_centroid_from_mask(mask)
    assert result == (None, None, None, None, None)
