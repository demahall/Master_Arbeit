"""
eval_params.py – EvalParams dataclass
======================================
Typed, centralised access to the static geometry and calibration fields of
evalParam.mat.  Covers every field listed in CLAUDE.md §evalParam.mat.

Per-frame arrays (cageNewtonInner / cageNewtonOuter, edge masks) are NOT
included here — those remain in the dict returned by mat_loader.load_mat().

Usage
-----
    from mat_loader.eval_params import EvalParams

    params = EvalParams.from_mat("D:/path/to/evalParam.mat")

    # calibration
    scale = params.pixel_to_mm          # mm/px

    # coordinate origin (outer ring centre)
    cx, cy = params.bearing_center      # (x, y) in px

    # cage geometry
    clearance_px = params.guidboard_clearance_px
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import h5py
import numpy as np


# ===========================================================================
# PUBLIC DATACLASSES
# ===========================================================================

@dataclass
class BearingInfo:
    """
    Manufacturing parameters from evalParam.bearing (MATLAB struct).

    These are recording-level constants that describe the physical bearing,
    not per-frame measurements.
    """
    name:               Optional[str]    # bearing designation, e.g. "B7006C"
    tolerance:          Optional[str]    # tolerance class, e.g. "P4A"
    outer_diameter_mm:  Optional[float]  # [mm] bearing outer diameter
    fuehrungsspiel_mm:  Optional[float]  # [mm] Führungsspiel (radial cage clearance)
    taschenspiel_mm:    Optional[float]  # [mm] Taschenspiel (pocket clearance)


@dataclass
class EvalParams:
    """
    Static geometry and calibration fields from evalParam.mat.

    Loaded once per recording via EvalParams.from_mat().

    Fields
    ------
    x_bearing_center, y_bearing_center : float [px]
        Centre of the outer ring.  This is the coordinate origin (0, 0)
        after the coordinate-system shift.  Source: evalParam.xBearingCenter /
        yBearingCenter.

    outer_ring_radius : float [px]
        Radius of the fixed, circular outer ring.
        Source: evalParam.outerRingRadius.

    pixel_to_mm : float [mm/px]
        Pixel-to-mm conversion factor.
        Source: evalParam.UmrechenfaktorPx2mm.
        Multiply a pixel distance by this value to obtain millimetres.

    image_frequency : float [fps]
        Camera frame rate.  Source: evalParam.imageFrequency.

    outer_cage_diameter_mm : Optional[float] [mm]
        Cage outer edge diameter measured from the bearing centre.
        Source: evalParam.OuterCageDiameter_mm.

    guidboard_diameter_mm / guidboard_diameter_px : Optional[float]
        Führungsbord diameter in mm and px.
        Source: evalParam.GuidboardDiameter_mm / _px.

    guidboard_clearance_mm / guidboard_clearance_px : Optional[float]
        Führungsspiel — clearance between cage outer edge and Führungsbord.
        Note: Führungsbord ≠ outer ring (Führungsbord is slightly smaller).
        Source: evalParam.GuidboardClearance_mm / _px.

    bearing : Optional[BearingInfo]
        Nested cage manufacturing constants from evalParam.bearing.
    """

    # ── Outer ring (fixed reference, not deformed) ───────────────────────────
    x_bearing_center: float     # [px]
    y_bearing_center: float     # [px]
    outer_ring_radius: float    # [px]

    # ── Calibration ──────────────────────────────────────────────────────────
    pixel_to_mm:      float     # [mm/px]  UmrechenfaktorPx2mm
    image_frequency:  float     # [fps]

    # ── Cage geometry ─────────────────────────────────────────────────────────
    outer_cage_diameter_mm:  Optional[float]  # [mm]
    guidboard_diameter_mm:   Optional[float]  # [mm]
    guidboard_diameter_px:   Optional[float]  # [px]
    guidboard_clearance_mm:  Optional[float]  # [mm]
    guidboard_clearance_px:  Optional[float]  # [px]

    # ── Bearing metadata ──────────────────────────────────────────────────────
    bearing: Optional[BearingInfo]

    # ── Convenience ───────────────────────────────────────────────────────────

    @property
    def bearing_center(self) -> tuple[float, float]:
        """Outer ring centre as (x, y) [px] — the coordinate origin."""
        return (self.x_bearing_center, self.y_bearing_center)

    # ── Constructor ───────────────────────────────────────────────────────────

    @classmethod
    def from_mat(cls, mat_path: str | Path) -> "EvalParams":
        """
        Load EvalParams from evalParam.mat (MATLAB v7.3 / HDF5).

        The file is opened and closed inside this call; no handle is kept.

        Raises
        ------
        KeyError
            If evalParam group or a required scalar field is missing.
            Use mat_loader.explore_mat() to inspect an unknown file.
        """
        mat_path = str(mat_path)

        with h5py.File(mat_path, "r") as f:
            if "evalParam" not in f:
                raise KeyError(
                    f"'evalParam' not found in '{Path(mat_path).name}'. "
                    f"Root keys: {[k for k in f.keys() if not k.startswith('#')]}"
                )

            ep = f["evalParam"]

            # Required scalars — raise KeyError with context if absent
            x_bc  = _require_scalar(ep, "xBearingCenter",     mat_path)
            y_bc  = _require_scalar(ep, "yBearingCenter",     mat_path)
            r_or  = _require_scalar(ep, "outerRingRadius",    mat_path)
            px2mm = _require_scalar(ep, "UmrechenfaktorPx2mm", mat_path)
            freq  = _require_scalar(ep, "imageFrequency",     mat_path)

            # Optional cage geometry
            outer_cage_mm = _scalar(ep, "OuterCageDiameter_mm")
            gb_diam_mm    = _scalar(ep, "GuidboardDiameter_mm")
            gb_diam_px    = _scalar(ep, "GuidboardDiameter_px")
            gb_clear_mm   = _scalar(ep, "GuidboardClearance_mm")
            gb_clear_px   = _scalar(ep, "GuidboardClearance_px")

            # Bearing struct (evalParam.bearing)
            bearing = _read_bearing(ep)

        return cls(
            x_bearing_center=x_bc,
            y_bearing_center=y_bc,
            outer_ring_radius=r_or,
            pixel_to_mm=px2mm,
            image_frequency=freq,
            outer_cage_diameter_mm=outer_cage_mm,
            guidboard_diameter_mm=gb_diam_mm,
            guidboard_diameter_px=gb_diam_px,
            guidboard_clearance_mm=gb_clear_mm,
            guidboard_clearance_px=gb_clear_px,
            bearing=bearing,
        )


# ===========================================================================
# INTERNAL HELPERS
# ===========================================================================

def _scalar(group: h5py.Group, name: str) -> Optional[float]:
    """Read a (1, 1) float64 scalar dataset. Returns None if field absent."""
    if name not in group:
        return None
    try:
        return float(group[name][()].flatten()[0])
    except Exception:
        return None


def _require_scalar(group: h5py.Group, name: str, mat_path: str) -> float:
    """Read a required scalar; raises KeyError with file context if absent."""
    val = _scalar(group, name)
    if val is None:
        raise KeyError(
            f"Required field 'evalParam.{name}' not found in "
            f"'{Path(mat_path).name}'. "
            f"Available evalParam fields: {sorted(group.keys())}\n"
            f"Tip: run mat_loader.explore_mat(mat_path) to inspect the file."
        )
    return val


def _string(group: h5py.Group, name: str) -> Optional[str]:
    """
    Read a MATLAB char-array field from an HDF5 group.

    MATLAB stores char arrays as uint16 code-point arrays in HDF5 v7.3.
    Falls back to bytes / native HDF5 string types for older formats.
    Returns None if the field is absent or unreadable.
    """
    if name not in group:
        return None
    try:
        raw = group[name][()]
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace").rstrip("\x00")
        if raw.dtype.kind in ("S", "U"):
            decoded = np.char.decode(raw.flatten().astype("S"), "utf-8")
            return str(decoded[0]).rstrip("\x00")
        # MATLAB uint16 char array
        chars = [chr(int(c)) for c in raw.flatten() if c != 0]
        return "".join(chars) or None
    except Exception:
        return None


def _scalar_or(group: h5py.Group, *names: str) -> Optional[float]:
    """Try field names in order; return the first non-None scalar found."""
    for name in names:
        val = _scalar(group, name)
        if val is not None:
            return val
    return None


def _read_bearing(ep: h5py.Group) -> Optional[BearingInfo]:
    """
    Build BearingInfo from evalParam.bearing (MATLAB struct → HDF5 Group).

    Field names inside the struct are not standardised across recordings;
    common variants are tried in order.  Returns None if the group is absent.
    """
    if "bearing" not in ep:
        return None

    bg = ep["bearing"]
    if not isinstance(bg, h5py.Group):
        return None

    return BearingInfo(
        name=_string(bg, "name") or _string(bg, "Name"),
        tolerance=_string(bg, "tolerance") or _string(bg, "Tolerance"),
        outer_diameter_mm=_scalar_or(
            bg, "outerDiameter_mm", "outerDiameter", "OuterDiameter_mm"
        ),
        fuehrungsspiel_mm=_scalar_or(
            bg, "Fuehrungsspiel_mm", "Fuehrungsspiel", "fuehrungsspiel",
            "Fuehrungsspiel_px",
        ),
        taschenspiel_mm=_scalar_or(
            bg, "Taschenspiel_mm", "Taschenspiel", "taschenspiel",
        ),
    )
