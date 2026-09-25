"""Geometrische Käfig-Ringmasken aus Holland-Zhou-Ellipsenparametern.

Holland ist der validierte Benchmark (Ground Truth). Die Maske wird rein
geometrisch aus den gefitteten Ellipsenparametern (Innenkante + Außenkante,
Zhou-Operator) erzeugt: Außenellipse weiß gefüllt, Innenellipse schwarz
ausgestanzt.

Reine Utility-Bibliothek (kein Standalone-Entry-Point mehr) — enthält die
Datenstrukturen (EllipseFit, HollandResult, MaskQuality) und die
Masken-/Qualitätsfunktionen (generate_ring_mask, generate_mask,
check_quality), die die Mixed-Ansatz-Pipeline für die Frisch-Generierung
von GT-Masken aus Holland-Daten braucht. Importiert von datensplit.py
(generate_mask, EllipseFit, HollandResult, DEFAULT_IMAGE_SHAPE) und
scripts/train/evaluate.py (generate_ring_mask, DEFAULT_IMAGE_SHAPE).

Author: Danil Almahalli
Date: September 2026
"""
from dataclasses import dataclass, field
import numpy as np
import cv2

# ===========================================================================
# KONFIGURATION
# ===========================================================================

MAX_CENTER_OFFSET_PX = 10.0   # maximaler Mittelpunkt-Offset Innen/Außen [px]
MIN_RING_WIDTH_PX    = 5.0    # minimale Ringbreite [px]

DEFAULT_IMAGE_SHAPE  = (1024, 1024)


# ===========================================================================
# DATENSTRUKTUREN
# ===========================================================================

@dataclass
class EllipseFit:
    """Ellipsenfit-Ergebnis (eine Ellipse) aus Hollands Zhou-Operator."""
    cx:    float   # Mittelpunkt x [px]
    cy:    float   # Mittelpunkt y [px]
    a:     float   # große Halbachse [px]
    b:     float   # kleine Halbachse [px]
    alpha: float   # Rotationswinkel [rad]


@dataclass
class HollandResult:
    """Vollständige Holland-Auswertung für ein einzelnes Bild."""
    filename:      str
    frame_nr:      int
    inner_ellipse: EllipseFit
    outer_ellipse: EllipseFit


@dataclass
class MaskQuality:
    """Qualitätsmetriken für eine erzeugte Maske."""
    filename:          str
    flag:              str    # 'OK' | 'CHECK'
    min_ring_width_px: float  # min(a_outer-a_inner, b_outer-b_inner) [px]
    center_offset_px:  float  # Abstand Innen-/Außenellipsen-Mittelpunkte [px]
    cage_area_px:      int    # Anzahl Käfig-Pixel
    mask_coverage:     float  # Käfig-Pixel / Gesamt-Pixel [%]
    problems: list[int] = field(default_factory=list)
    # Problem-Codes: 1=Ringbreite, 2=Offset, 3=Leer


# ===========================================================================
# MASKENERZEUGUNG
# ===========================================================================

def generate_ring_mask(
    shape: tuple,
    inner: EllipseFit,
    outer: EllipseFit,
) -> np.ndarray:
    """
    Erzeugt eine binäre Ringmaske aus zwei Ellipsenfits.

    Eingang
    -------
    shape : tuple (H, W)   – Bildgröße
    inner : EllipseFit     – Innenkante des Käfigs
    outer : EllipseFit     – Außenkante des Käfigs

    Ausgang
    -------
    np.ndarray, dtype=uint8, shape=(H, W), Werte {0, 255}
    Außenellipse weiß (255) gefüllt, Innenellipse schwarz (0) ausgestanzt.
    """
    H, W = shape[:2]
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.ellipse(
        mask,
        (int(round(outer.cx)), int(round(outer.cy))),
        (int(round(outer.a)),  int(round(outer.b))),
        np.degrees(outer.alpha), 0, 360, 255, -1,
    )
    cv2.ellipse(
        mask,
        (int(round(inner.cx)), int(round(inner.cy))),
        (int(round(inner.a)),  int(round(inner.b))),
        np.degrees(inner.alpha), 0, 360, 0, -1,
    )
    return mask


def generate_mask(
    shape: tuple,
    holland: HollandResult,
) -> tuple[np.ndarray, MaskQuality]:
    """
    Erzeugt Käfig-Ringmaske und Qualitätsbericht für ein einzelnes Bild.

    Eingang
    -------
    shape   : tuple (H, W)   – Bildgröße, typisch (1024, 1024)
    holland : HollandResult  – Holland-Parameter für dieses Bild

    Ausgang
    -------
    mask    : np.ndarray (H, W, uint8) – Ringmaske {0, 255}
    quality : MaskQuality              – Qualitätsbericht
    """
    mask = generate_ring_mask(shape, holland.inner_ellipse, holland.outer_ellipse)
    quality = check_quality(mask, holland)
    return mask, quality


# ===========================================================================
# QUALITÄTSPRÜFUNG
# ===========================================================================

def check_quality(
    mask: np.ndarray,
    holland: HollandResult,
) -> MaskQuality:
    """
    Prüft geometrische Konsistenz der erzeugten Ellipsen-Ringmaske.

    Checks:
        1  min(a_outer-a_inner, b_outer-b_inner) < MIN_RING_WIDTH_PX
        2  Mittelpunkt-Offset (Euklidisch) > MAX_CENTER_OFFSET_PX
        3  Leere Maske (cage_area == 0)
    """
    min_ring_width = min(
        holland.outer_ellipse.a - holland.inner_ellipse.a,
        holland.outer_ellipse.b - holland.inner_ellipse.b,
    )
    dx = holland.outer_ellipse.cx - holland.inner_ellipse.cx
    dy = holland.outer_ellipse.cy - holland.inner_ellipse.cy
    center_offset = np.sqrt(dx ** 2 + dy ** 2)

    cage_area = int(np.sum(mask > 0))
    total_px  = mask.shape[0] * mask.shape[1]
    coverage  = 100.0 * cage_area / total_px

    problems = []
    if min_ring_width < MIN_RING_WIDTH_PX:
        problems.append(1)
    if center_offset > MAX_CENTER_OFFSET_PX:
        problems.append(2)
    if cage_area == 0:
        problems.append(3)

    return MaskQuality(
        filename=holland.filename,
        flag="OK" if not problems else "CHECK",
        min_ring_width_px=min_ring_width,
        center_offset_px=center_offset,
        cage_area_px=cage_area,
        mask_coverage=coverage,
        problems=problems,
    )
