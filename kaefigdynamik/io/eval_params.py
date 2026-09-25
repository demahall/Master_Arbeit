"""EvalParams-Dataclass – einzige öffentliche Schnittstelle zu evalParam.mat.

Lädt statische Kalibrierungs-/Geometrieparameter und per-Frame-Holland-
Ergebnisse (Zhou-Operator-Ellipsen) aus der HDF5/MATLAB-v7.3-Datei
evalParam.mat. Enthält außerdem explore_mat() (Debug-Ausgabe der
.mat-Struktur) und LazyEdgeMasks (On-demand-Loader für Kantenpunkt-Masken).

Importiert von praktisch allen Modulen, die Holland-Referenzdaten laden,
u.a. mask_generator.py, evaluate.py, datensplit.py, scripts/train/evaluate.py sowie
beide Validierung-Skripte.

Usage
-----
    from kaefigdynamik.io.eval_params import EvalParams, explore_mat

    # Ohne Kantenpunkt-Masken (Datei wird intern geschlossen):
    params = EvalParams.from_mat("path/to/evalParam.mat")
    scale  = params.pixel_to_mm
    cx, cy = params.bearing_center
    x_arr  = params.cage_outer.x_center  # np.ndarray [N_frames]
    params.close()

    # Mit Kantenpunkt-Masken – Context-Manager empfohlen:
    with EvalParams.from_mat("path/to/evalParam.mat") as params:
        edge_mask = params.outer_cage_edge[frame_idx]  # bool 1024×1024

Author: Danil Almahalli
Date: September 2026
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import h5py
import numpy as np

_logger = logging.getLogger("kaefigdynamik.io")


# ===========================================================================
# LAZY EDGE MASKS
# ===========================================================================

class LazyEdgeMasks:
    """
    On-demand-Loader für per-Frame-Kantenpunkt-Masken.

    Verhält sich wie eine Liste von N bool-Arrays (1024×1024).
    Jeder Frame wird erst beim Zugriff geladen.
    Die zugehörige h5py.File muss bis zum letzten Zugriff geöffnet bleiben
    → EvalParams.close() / Context-Manager aufrufen wenn fertig.
    """
    def __init__(self, refs: np.ndarray, f: h5py.File) -> None:
        self._refs = refs
        self._f    = f
        self._n    = len(refs)

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int) -> np.ndarray:
        ref = self._refs[idx]
        if hasattr(ref, "item"):
            ref = ref.item()
        return _load_edge_frame(ref, self._f)


# ===========================================================================
# DEBUG-HILFSFUNKTION
# ===========================================================================

def explore_mat(mat_path: str | Path, verbose: bool = True) -> str:
    """Listet alle Felder von evalParam in der .mat-Datei auf (Debug/Überblick).

    Parameters
    ----------
    mat_path : str or Path
        Pfad zur .mat-Datei.
    verbose : bool, optional
        True → Ausgabe auf stdout; False → nur Rückgabe als String
        (Default True).

    Returns
    -------
    result : str
        Formatierte Übersicht.
    """
    lines = []
    mat_path = str(mat_path)

    with h5py.File(mat_path, "r") as f:
        lines.append("=" * 60)
        lines.append(f"Datei     : {os.path.basename(mat_path)}")

        if "evalParam" not in f:
            lines.append("⚠  'evalParam' nicht gefunden.")
            lines.append(f"Root-Keys : {[k for k in f.keys() if not k.startswith('#')]}")
            lines.append("=" * 60)
        else:
            ep = f["evalParam"]
            lines.append(f"evalParam – {len(ep)} Felder:")
            lines.append("=" * 60)
            for key in ep.keys():
                obj = ep[key]
                if isinstance(obj, h5py.Group):
                    lines.append(f"  [GROUP]  evalParam/{key}")
                elif isinstance(obj, h5py.Dataset):
                    lines.append(
                        f"  [DS]     evalParam/{key}"
                        f"  shape={obj.shape}  dtype={obj.dtype}"
                    )

    result = "\n".join(lines)
    if verbose:
        print(result)
    return result


# ===========================================================================
# PUBLIC DATACLASSES
# ===========================================================================

@dataclass
class CageEllipse:
    """Per-Frame Zhou-Operator Käfig-Ellipsenparameter aus evalParam.cageZhouInner/Outer.

    alpha ist in rad (native MATLAB-Einheit).
    Beim Zeichnen konvertieren: angle_deg = np.degrees(alpha)

    Attributes
    ----------
    x_center : np.ndarray, shape (N_frames,)
        Ellipsenzentrum X [px].
    y_center : np.ndarray, shape (N_frames,)
        Ellipsenzentrum Y [px].
    a : np.ndarray, shape (N_frames,)
        Große Halbachse [px].
    b : np.ndarray, shape (N_frames,)
        Kleine Halbachse [px].
    alpha : np.ndarray, shape (N_frames,)
        Rotationswinkel [rad].
    """
    x_center: np.ndarray  # [N_frames] float64, [px]
    y_center: np.ndarray  # [N_frames] float64, [px]
    a:        np.ndarray  # [N_frames] float64, große Halbachse [px]
    b:        np.ndarray  # [N_frames] float64, kleine Halbachse [px]
    alpha:    np.ndarray  # [N_frames] float64, Rotationswinkel [rad]


@dataclass
class BearingInfo:
    """Fertigungsparameter aus evalParam.bearing (MATLAB struct).

    Aufnahme-konstante Werte – keine per-Frame-Messungen.

    Attributes
    ----------
    name : str or None
        Lagerbezeichnung, z.B. "B7006C".
    tolerance : str or None
        Toleranzklasse, z.B. "P4A".
    outer_diameter_mm : float or None
        Außendurchmesser [mm].
    fuehrungsspiel_mm : float or None
        Führungsspiel (radialer Käfigspalt) [mm].
    taschenspiel_mm : float or None
        Taschenspiel [mm].
    """
    name:               Optional[str]    # Lagerbezeichnung, z.B. "B7006C"
    tolerance:          Optional[str]    # Toleranzklasse, z.B. "P4A"
    outer_diameter_mm:  Optional[float]  # [mm] Außendurchmesser
    fuehrungsspiel_mm:  Optional[float]  # [mm] Führungsspiel (radialer Käfigspalt)
    taschenspiel_mm:    Optional[float]  # [mm] Taschenspiel


@dataclass
class EvalParams:
    """
    Statische Geometrie, Kalibrierung und per-Frame-Holland-Ergebnisse
    aus evalParam.mat.

    Laden via EvalParams.from_mat(). Datei bleibt geöffnet (für LazyEdgeMasks);
    nach Verwendung close() oder Context-Manager aufrufen.

    Statische Felder (Skalare)
    --------------------------
    x_bearing_center, y_bearing_center  – Außenring-Mittelpunkt = Koordinatenursprung [px]
    outer_ring_radius                    – Außenring-Radius [px]
    pixel_to_mm                          – Umrechnungsfaktor [mm/px]
    image_frequency                      – Bildrate [fps]
    outer_cage_diameter_mm               – Käfig-Außendurchmesser [mm]
    guidboard_diameter_mm/px             – Führungsbord-Durchmesser [mm / px]
    guidboard_clearance_mm/px            – Führungsspiel [mm / px]
    bearing                              – BearingInfo (Fertigungsparameter)

    Per-Frame-Arrays (Zhou-Operator, Käfig-Ellipse)
    ------------------------------------------------
    cage_outer       – CageEllipse aus cageZhouOuter (xCenter, yCenter, a, b, alpha [rad])
    cage_inner       – CageEllipse aus cageZhouInner (None wenn nicht vorhanden)
    t_zhou_detection – Gesamt-Verarbeitungszeit Zhou-Operator [s] (None wenn fehlt)

    Lazy Edge Masks
    ---------------
    outer_cage_edge  – LazyEdgeMasks für outerCageInnerEdge (None wenn nicht vorhanden)
    inner_cage_edge  – LazyEdgeMasks für innerCageInnerEdge
    """

    # ── Außenring (feste Referenz, nicht verformt) ───────────────────────────
    x_bearing_center: float     # [px]
    y_bearing_center: float     # [px]
    outer_ring_radius: float    # [px]

    # ── Kalibrierung ─────────────────────────────────────────────────────────
    pixel_to_mm:     float      # [mm/px]  UmrechenfaktorPx2mm
    image_frequency: float      # [fps]

    # ── Käfig-Geometrie ───────────────────────────────────────────────────────
    outer_cage_diameter_mm: Optional[float]  # [mm]
    guidboard_diameter_mm:  Optional[float]  # [mm]
    guidboard_diameter_px:  Optional[float]  # [px]
    guidboard_clearance_mm: Optional[float]  # [mm]
    guidboard_clearance_px: Optional[float]  # [px]

    # ── Lager-Metadaten ───────────────────────────────────────────────────────
    bearing: Optional[BearingInfo]

    # ── Frame-Anzahlen ───────────────────────────────────────────────────────
    # n_frames_raw: Rohlänge der Holland-Arrays VOR NaN/Inf-Filterung.
    # n_frames (Property): Länge NACH Filterung = len(cage_outer.x_center).
    # Downstream: n_frames_raw == len(tif_sorted) prüft positionelles Mapping.
    n_frames_raw: int = 0

    # ── Valide Frame-Indices (nach NaN/Inf-Filterung) ────────────────────────
    # Enthält die Original-Array-Indices (0-basiert) der validen Frames.
    # Leer = noch nicht gefiltert (sollte nicht vorkommen nach from_mat()).
    valid_frame_indices: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.intp), repr=False, compare=False
    )

    # ── Per-Frame-Käfig-Ellipsen (Zhou-Operator) ─────────────────────────────
    cage_outer: Optional[CageEllipse] = None   # cageZhouOuter – Pflichtfeld in from_mat()
    cage_inner: Optional[CageEllipse] = None   # cageZhouInner – optional
    t_zhou_detection: Optional[float] = None   # [s] Verarbeitungszeit Zhou-Operator

    # ── Lazy Kantenpunkt-Masken ───────────────────────────────────────────────
    outer_cage_edge: Optional[LazyEdgeMasks] = None  # outerCageInnerEdge
    inner_cage_edge: Optional[LazyEdgeMasks] = None  # innerCageInnerEdge

    # ── Privat: offenes HDF5-Handle (nicht direkt verwenden) ─────────────────
    _h5file: Any = field(default=None, repr=False, compare=False)

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def n_frames(self) -> int:
        """Anzahl der Frames (Länge der per-Frame-Arrays)."""
        if self.cage_outer is not None:
            return len(self.cage_outer.x_center)
        return 0

    @property
    def bearing_center(self) -> tuple[float, float]:
        """Außenring-Mittelpunkt als (x, y) [px] – der Koordinatenursprung."""
        return (self.x_bearing_center, self.y_bearing_center)

    # ── Ressourcen-Verwaltung ─────────────────────────────────────────────────

    def close(self) -> None:
        """Schließt die HDF5-Datei (nach Verwendung von LazyEdgeMasks aufrufen)."""
        if self._h5file is not None and self._h5file.id.valid:
            self._h5file.close()

    def __enter__(self) -> "EvalParams":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ── Konstruktor ───────────────────────────────────────────────────────────

    @classmethod
    def from_mat(cls, mat_path: str | Path) -> "EvalParams":
        """Lädt EvalParams aus evalParam.mat (MATLAB v7.3 / HDF5).

        Die Datei bleibt geöffnet (LazyEdgeMasks benötigt sie).
        Nach Verwendung close() aufrufen oder als Context-Manager verwenden.

        Parameters
        ----------
        mat_path : str or Path
            Pfad zur evalParam.mat.

        Returns
        -------
        params : EvalParams

        Raises
        ------
        KeyError
            Falls evalParam-Gruppe oder ein Pflichtfeld fehlt.
            explore_mat(mat_path) zur Diagnose verwenden.
        """
        mat_path = str(mat_path)
        f = h5py.File(mat_path, "r")

        try:
            if "evalParam" not in f:
                raise KeyError(
                    f"'evalParam' nicht in '{Path(mat_path).name}' gefunden. "
                    f"Root-Keys: {[k for k in f.keys() if not k.startswith('#')]}"
                )

            ep = f["evalParam"]

            # ── Skalare Pflichtfelder ─────────────────────────────────────────
            x_bc  = _require_scalar(ep, "xBearingCenter",      mat_path)
            y_bc  = _require_scalar(ep, "yBearingCenter",      mat_path)
            r_or  = _require_scalar(ep, "outerRingRadius",     mat_path)
            px2mm = _require_scalar(ep, "UmrechenfaktorPx2mm", mat_path)
            freq  = _require_scalar(ep, "imageFrequency",      mat_path)

            # ── Optionale Käfig-Geometrie ─────────────────────────────────────
            outer_cage_mm = _scalar(ep, "OuterCageDiameter_mm")
            gb_diam_mm    = _scalar(ep, "GuidboardDiameter_mm")
            gb_diam_px    = _scalar(ep, "GuidboardDiameter_px")
            gb_clear_mm   = _scalar(ep, "GuidboardClearance_mm")
            gb_clear_px   = _scalar(ep, "GuidboardClearance_px")

            # ── Lager-Struct ──────────────────────────────────────────────────
            bearing = _read_bearing(ep)

            # ── Per-Frame-Arrays (cageZhouOuter / cageZhouInner) ─────────────
            cage_outer_raw = _read_ellipse_struct(ep.get("cageZhouOuter"), f)
            cage_inner_raw = _read_ellipse_struct(ep.get("cageZhouInner"), f)

            if cage_outer_raw is None:
                raise KeyError(
                    f"'evalParam.cageZhouOuter' nicht gefunden in "
                    f"'{Path(mat_path).name}'. Pflichtfeld für per-Frame-Arrays."
                )

            n_frames_raw = len(cage_outer_raw.x_center)

            # ── NaN/Inf-Filterung auf Zhou-Arrays ────────────────────────────
            valid_mask, valid_indices = _filter_invalid_frames({
                "cx_outer":    cage_outer_raw.x_center,
                "cy_outer":    cage_outer_raw.y_center,
                "a_outer":     cage_outer_raw.a,
                "b_outer":     cage_outer_raw.b,
                "alpha_outer": cage_outer_raw.alpha,
                "cx_inner":    cage_inner_raw.x_center if cage_inner_raw else None,
                "cy_inner":    cage_inner_raw.y_center if cage_inner_raw else None,
                "a_inner":     cage_inner_raw.a        if cage_inner_raw else None,
                "b_inner":     cage_inner_raw.b        if cage_inner_raw else None,
                "alpha_inner": cage_inner_raw.alpha    if cage_inner_raw else None,
            })
            cage_outer = _apply_valid_mask_to_ellipse(cage_outer_raw, valid_mask)
            cage_inner = _apply_valid_mask_to_ellipse(cage_inner_raw, valid_mask)
            t_zhou = _scalar(ep, "tZhouDetection")

            # ── Lazy Kantenpunkt-Masken ───────────────────────────────────────
            outer_edge = _build_lazy_masks(ep.get("outerCageInnerEdge"), f)
            inner_edge = _build_lazy_masks(ep.get("innerCageInnerEdge"), f)

        except Exception:
            f.close()
            raise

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
            n_frames_raw=n_frames_raw,
            valid_frame_indices=valid_indices,
            cage_inner=cage_inner,
            cage_outer=cage_outer,
            t_zhou_detection=t_zhou,
            outer_cage_edge=outer_edge,
            inner_cage_edge=inner_edge,
            _h5file=f,
        )


# ===========================================================================
# INTERNE HILFSFUNKTIONEN (nicht von außen importieren)
# ===========================================================================

def _scalar(group: h5py.Group, name: str) -> Optional[float]:
    """Liest ein skalares (1,1) float64-Dataset. Gibt None zurück wenn nicht vorhanden."""
    if name not in group:
        return None
    try:
        return float(group[name][()].flatten()[0])
    except Exception:
        return None


def _require_scalar(group: h5py.Group, name: str, mat_path: str) -> float:
    """Liest ein Pflicht-Skalar; wirft KeyError mit Kontext wenn nicht vorhanden."""
    val = _scalar(group, name)
    if val is None:
        raise KeyError(
            f"Pflichtfeld 'evalParam.{name}' nicht gefunden in "
            f"'{Path(mat_path).name}'. "
            f"Vorhandene evalParam-Felder: {sorted(group.keys())}\n"
            f"Tipp: explore_mat(mat_path) aufrufen zur Diagnose."
        )
    return val


def _string(group: h5py.Group, name: str) -> Optional[str]:
    """
    Liest ein MATLAB char-array-Feld aus einer HDF5-Gruppe.
    MATLAB speichert char-Arrays als uint16-Codepoint-Arrays im HDF5 v7.3.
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
        chars = [chr(int(c)) for c in raw.flatten() if c != 0]
        return "".join(chars) or None
    except Exception:
        return None


def _scalar_or(group: h5py.Group, *names: str) -> Optional[float]:
    """Probiert Feldnamen der Reihe nach; gibt den ersten nicht-None-Wert zurück."""
    for name in names:
        val = _scalar(group, name)
        if val is not None:
            return val
    return None


def _deref_float_array(ds: h5py.Dataset, f: h5py.File) -> np.ndarray:
    """
    Liest ein HDF5-Dataset (dtype=object, shape=(1,N)) mit HDF5-Referenzen
    und gibt ein float64-Array der Länge N zurück.

    Format in evalParam.mat: ds.shape=(1, N_frames), dtype=object,
    jedes Element = Referenz auf ein (1,1) float64-Dataset.
    """
    raw    = ds[()]
    flat   = raw.flatten()
    result = np.empty(len(flat), dtype=np.float64)
    for i, ref in enumerate(flat):
        ref_native = ref.item() if hasattr(ref, "item") else ref
        result[i]  = float(f[ref_native][()].flatten()[0])
    return result



def _read_ellipse_struct(
    group: Optional[h5py.Group],
    f: h5py.File,
) -> Optional["CageEllipse"]:
    """
    Liest xCenter, yCenter, a, b, alpha aus einer HDF5-Gruppe (MATLAB Struct, Zhou-Operator).
    Gibt None zurück wenn group=None. radius und u werden ignoriert.
    """
    if group is None:
        return None

    keys_lower = {k.lower(): k for k in group.keys()}

    def read_field(candidates: list) -> np.ndarray:
        for c in candidates:
            if c in keys_lower:
                return _deref_float_array(group[keys_lower[c]], f)
        raise KeyError(
            f"Feld {candidates} nicht gefunden. "
            f"Verfügbare Felder: {list(group.keys())}"
        )

    xc    = read_field(["xcenter", "x_center", "centerx"])
    yc    = read_field(["ycenter", "y_center", "centery"])
    a     = read_field(["a"])
    b     = read_field(["b"])
    alpha = read_field(["alpha"])
    return CageEllipse(x_center=xc, y_center=yc, a=a, b=b, alpha=alpha)


def _apply_valid_mask_to_ellipse(
    ellipse: Optional["CageEllipse"],
    valid_mask: np.ndarray,
) -> Optional["CageEllipse"]:
    """
    Wendet valid_mask auf ein CageEllipse-Objekt an.
    Längenunterschiede werden gewarnt; gibt None zurück wenn ellipse=None.
    """
    if ellipse is None:
        return None
    n_ellipse = len(ellipse.x_center)
    n_mask    = len(valid_mask)
    if n_ellipse != n_mask:
        _logger.warning(
            "Ellipse-Array-Länge (%d) weicht von Mask-Länge (%d) ab — kein Masking.",
            n_ellipse, n_mask,
        )
        return ellipse
    return CageEllipse(
        x_center=ellipse.x_center[valid_mask],
        y_center=ellipse.y_center[valid_mask],
        a=ellipse.a[valid_mask],
        b=ellipse.b[valid_mask],
        alpha=ellipse.alpha[valid_mask],
    )


def _build_lazy_masks(
    ds: Optional[h5py.Dataset],
    f: h5py.File,
) -> Optional[LazyEdgeMasks]:
    """Erstellt ein LazyEdgeMasks-Objekt aus einem HDF5-Referenz-Dataset."""
    if ds is None:
        return None
    refs = ds[()].flatten()
    return LazyEdgeMasks(refs, f)


def _load_edge_frame(ref: Any, f: h5py.File) -> np.ndarray:
    """
    Lädt einen einzelnen Kantenpunkt-Frame (bool 1024×1024) aus einer HDF5-Referenz.
    Unterstützt Dense-Datasets und MATLAB-Sparse-CSC-Gruppen.
    """
    target = f[ref]

    if isinstance(target, h5py.Dataset):
        return target[()].reshape(1024, 1024).astype(bool)

    if isinstance(target, h5py.Group):
        tkeys = set(target.keys())
        if {"ir", "jc"}.issubset(tkeys):
            ir_arr = target["ir"][()].flatten().astype(int)
            jc_arr = target["jc"][()].flatten().astype(int)

            H, W = 1024, 1024
            if "MATLAB_sparse" in target.attrs:
                dims = np.array(target.attrs["MATLAB_sparse"]).flatten()
                if len(dims) >= 2:
                    H, W = int(dims[0]), int(dims[1])
                elif len(dims) == 1:
                    H = int(dims[0])
                    W = len(jc_arr) - 1

            mask   = np.zeros((H, W), dtype=bool)
            n_cols = len(jc_arr) - 1
            for col in range(n_cols):
                start, end = jc_arr[col], jc_arr[col + 1]
                if start >= end:
                    continue
                row_indices = ir_arr[start:end] - 1  # MATLAB 1-basiert → 0-basiert
                valid = (row_indices >= 0) & (row_indices < H)
                mask[row_indices[valid], col] = True
            return mask

        raise ValueError(
            f"Unbekannte sparse-Struktur. Keys: {list(target.keys())}"
        )

    raise ValueError(f"Unbekannter HDF5-Typ: {type(target)}")


def _filter_invalid_frames(
    arrays: dict[str, Optional[np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Prüft alle per-Frame-Arrays auf NaN und Inf.

    Loggt betroffene Frames (Index 0-basiert) und Spalten als WARNING.
    Loggt abschließend die Gesamtanzahl entfernter Frames als INFO/WARNING.

    Parameters
    ----------
    arrays : dict of str to (np.ndarray or None)
        Spaltenname -> per-Frame-Array (oder None, wenn die Spalte fehlt).

    Returns
    -------
    valid_mask : np.ndarray, shape (N,), dtype bool
        True = valide.
    valid_indices : np.ndarray, dtype intp
        0-basierte Indices der validen Frames.
    """
    n = next((len(v) for v in arrays.values() if v is not None), 0)
    if n == 0:
        return np.ones(0, dtype=bool), np.array([], dtype=np.intp)

    invalid_mask = np.zeros(n, dtype=bool)

    for col_name, arr in arrays.items():
        if arr is None:
            continue
        for idx in np.where(np.isnan(arr))[0]:
            _logger.warning("Frame %d: NaN in column '%s'", int(idx), col_name)
        for idx in np.where(np.isinf(arr))[0]:
            _logger.warning("Frame %d: Inf in column '%s'", int(idx), col_name)
        invalid_mask |= np.isnan(arr) | np.isinf(arr)

    valid_indices = np.where(~invalid_mask)[0].astype(np.intp)
    n_removed = int(invalid_mask.sum())

    if n_removed > 0:
        _logger.warning(
            "%d frames removed (NaN/Inf). Valid frames: %d / %d",
            n_removed, len(valid_indices), n,
        )
    else:
        _logger.info("No invalid frames found. Valid frames: %d / %d", n, n)

    return ~invalid_mask, valid_indices


def _read_bearing(ep: h5py.Group) -> Optional[BearingInfo]:
    """
    Liest BearingInfo aus evalParam.bearing (MATLAB struct → HDF5-Gruppe).
    Gibt None zurück wenn Gruppe nicht vorhanden.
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
