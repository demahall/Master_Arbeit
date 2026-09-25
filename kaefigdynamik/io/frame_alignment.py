"""Zentrales Frame-Matching: Holland .mat ↔ TIF-Dateien.

Baut das positionelle Mapping zwischen Holland-.mat-Array-Indizes und
TIF-Dateien (oder einer sortierten frame_nr-Liste ohne TIF-Verzeichnis) auf.
Einzige öffentliche Schnittstelle für dieses Mapping: kein Downstream-Skript
sortiert TIF-Dateien selbst oder baut einen eigenen Holland-Index-Lookup.

Importiert von mask_generator.py, datensplit.py, visualisierung_komplett.py
sowie beiden Validierung-Skripten.

Mapping-Regel (verbindlich):
    Holland .mat-Array-Index i entspricht dem i-ten TIF-Bild in aufsteigend
    nach signed frame_nr sortierter Reihenfolge. Index 0 = kleinste (negativste)
    frame_nr, aufwärts gezählt. Rein positionell, unabhängig von absoluten
    Framenummern oder Gesamtanzahl der Frames.

Usage
-----
    from kaefigdynamik.io.frame_alignment import build_frame_alignment, get_valid_frames

    alignment = build_frame_alignment(eval_params, Path("D:/Aufnahme/"))
    for fnr, entry in get_valid_frames(alignment).items():
        print(fnr, entry["cage_outer"]["cx"])

Author: Danil Almahalli
Date: September 2026
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .eval_params import EvalParams

_logger = logging.getLogger("kaefigdynamik.io")


def _extract_frame_nr(filename: str) -> int | None:
    """Extrahiert die vorzeichenbehaftete frame_nr aus dem TIF-Dateinamen: 'Y Camera-001500.tif' → -1500."""
    m = re.search(r'(-?\d+)', filename)
    return int(m.group(1)) if m else None


def build_frame_alignment(
    eval_params: "EvalParams",
    tif_dir: Path,
    strict: bool = False,
) -> dict[int, dict]:
    """Baut das positionelle Mapping Holland .mat-Array ↔ TIF-Dateinamen auf.

    Mapping rule: Holland .mat array index i corresponds to the i-th TIF
    image when sorted ascending by signed frame number extracted from the
    filename. Index 0 = smallest (most negative) frame_nr, counting upward.
    This is purely positional and independent of absolute frame numbers
    or total frame count.

    Parameters
    ----------
    eval_params : EvalParams
        Geladene Holland-Daten. Benötigt: n_frames_raw, valid_frame_indices,
        cage_outer, cage_inner.
    tif_dir : Path
        Ordner mit *.tif-Dateien.
    strict : bool, optional
        True  → ValueError bei Längen-Mismatch (n_frames_raw ≠ n_tif).
        False → Warning loggen, Verarbeitung fortsetzen (Default False).

    Returns
    -------
    alignment : dict of int to dict
        frame_nr (signed int aus Dateiname) → {
            "tif_path":        Path,
            "tif_stem":        str,
            "holland_raw_idx": int,        # Sortierposition i (0-basiert)
            "is_valid":        bool,       # True wenn i in valid_frame_indices
            "cage_outer":      dict|None,  # Holland-Daten (nur wenn is_valid)
            "cage_inner":      dict|None,
        }

        cage_outer / cage_inner (wenn not None):
            {"cx": float, "cy": float, "a": float, "b": float, "alpha": float}
            alpha in rad (native MATLAB-Einheit).
    """
    # TIF-Dateien sammeln und nach signed frame_nr aufsteigend sortieren
    tif_files: list[tuple[int, Path]] = []
    for p in tif_dir.glob("*.tif"):
        fnr = _extract_frame_nr(p.name)
        if fnr is not None:
            tif_files.append((fnr, p))
    tif_sorted = sorted(tif_files, key=lambda x: x[0])

    n_tif = len(tif_sorted)
    n_raw = eval_params.n_frames_raw

    # Längenprüfung
    if n_tif != n_raw:
        fnr_min = tif_sorted[0][0]  if tif_sorted else None
        fnr_max = tif_sorted[-1][0] if tif_sorted else None
        msg = (
            f"Frame count mismatch: n_frames_raw={n_raw}, "
            f"len(tif_sorted)={n_tif}. "
            f"TIF frame_nr range: {fnr_min}..{fnr_max}."
        )
        if strict:
            raise ValueError(msg)
        _logger.warning(msg)

    # Reverse-Lookup: Holland-Roh-Index → gefilterter Array-Index j
    raw_to_j: dict[int, int] = {
        int(orig_i): j
        for j, orig_i in enumerate(eval_params.valid_frame_indices)
    }

    cage_out = eval_params.cage_outer
    cage_in  = eval_params.cage_inner

    alignment: dict[int, dict] = {}
    for i, (fnr, tif_path) in enumerate(tif_sorted):
        is_valid = (i < n_raw) and (i in raw_to_j)
        cage_outer_data = None
        cage_inner_data = None

        if is_valid:
            j = raw_to_j[i]
            if cage_out is not None:
                cage_outer_data = {
                    "cx":    float(cage_out.x_center[j]),
                    "cy":    float(cage_out.y_center[j]),
                    "a":     float(cage_out.a[j]),
                    "b":     float(cage_out.b[j]),
                    "alpha": float(cage_out.alpha[j]),
                }
            if cage_in is not None:
                cage_inner_data = {
                    "cx":    float(cage_in.x_center[j]),
                    "cy":    float(cage_in.y_center[j]),
                    "a":     float(cage_in.a[j]),
                    "b":     float(cage_in.b[j]),
                    "alpha": float(cage_in.alpha[j]),
                }

        alignment[fnr] = {
            "tif_path":        tif_path,
            "tif_stem":        tif_path.stem,
            "holland_raw_idx": i,
            "is_valid":        is_valid,
            "cage_outer":      cage_outer_data,
            "cage_inner":      cage_inner_data,
        }

    n_valid = sum(1 for e in alignment.values() if e["is_valid"])
    _logger.info(
        "Frame alignment: %d TIF files, %d valid, %d invalid/missing.",
        n_tif, n_valid, n_tif - n_valid,
    )
    return alignment


def build_alignment_from_frame_nrs(
    eval_params: "EvalParams",
    frame_nrs_sorted: "list[int] | np.ndarray",
    strict: bool = False,
) -> dict[int, dict]:
    """Wie build_frame_alignment(), aber nimmt sortierte frame_nrs aus einer CSV.

    Mapping rule: frame_nrs_sorted[i] entspricht Holland raw index i —
    dieselbe positionelle Regel wie build_frame_alignment().
    frame_nrs_sorted muss aufsteigend sortiert sein (kleinste/negativste zuerst).

    Gedacht für Validierungsskripte, die kein TIF-Verzeichnis haben, aber eine
    CSV mit frame_nr-Spalte (sortiert nach frame_nr ascending).

    Parameters
    ----------
    eval_params : EvalParams
        Geladene Holland-Daten.
    frame_nrs_sorted : list of int or np.ndarray
        Aufsteigend sortierte frame_nr-Werte, Länge muss n_frames_raw
        entsprechen.
    strict : bool, optional
        True → ValueError bei Längen-Mismatch; False → Warning loggen
        (Default False).

    Returns
    -------
    alignment : dict of int to dict
        Gleiche Struktur wie build_frame_alignment(), tif_path und tif_stem
        sind None.
    """
    frame_nrs_list = [int(f) for f in frame_nrs_sorted]
    n_csv = len(frame_nrs_list)
    n_raw = eval_params.n_frames_raw

    if n_csv != n_raw:
        msg = (
            f"Frame count mismatch: n_frames_raw={n_raw}, "
            f"len(frame_nrs_sorted)={n_csv}."
        )
        if strict:
            raise ValueError(msg)
        _logger.warning(msg)

    raw_to_j: dict[int, int] = {
        int(orig_i): j
        for j, orig_i in enumerate(eval_params.valid_frame_indices)
    }

    cage_out = eval_params.cage_outer
    cage_in  = eval_params.cage_inner

    alignment: dict[int, dict] = {}
    for i, fnr in enumerate(frame_nrs_list):
        is_valid = (i < n_raw) and (i in raw_to_j)
        cage_outer_data = None
        cage_inner_data = None

        if is_valid:
            j = raw_to_j[i]
            if cage_out is not None:
                cage_outer_data = {
                    "cx":    float(cage_out.x_center[j]),
                    "cy":    float(cage_out.y_center[j]),
                    "a":     float(cage_out.a[j]),
                    "b":     float(cage_out.b[j]),
                    "alpha": float(cage_out.alpha[j]),
                }
            if cage_in is not None:
                cage_inner_data = {
                    "cx":    float(cage_in.x_center[j]),
                    "cy":    float(cage_in.y_center[j]),
                    "a":     float(cage_in.a[j]),
                    "b":     float(cage_in.b[j]),
                    "alpha": float(cage_in.alpha[j]),
                }

        alignment[fnr] = {
            "tif_path":        None,
            "tif_stem":        None,
            "holland_raw_idx": i,
            "is_valid":        is_valid,
            "cage_outer":      cage_outer_data,
            "cage_inner":      cage_inner_data,
        }

    n_valid = sum(1 for e in alignment.values() if e["is_valid"])
    _logger.info(
        "Frame alignment (from frame_nrs): %d entries, %d valid, %d invalid.",
        len(alignment), n_valid, len(alignment) - n_valid,
    )
    return alignment


def get_valid_frames(alignment: dict[int, dict]) -> dict[int, dict]:
    """Gibt nur die Einträge mit is_valid=True aus dem Alignment-Dict zurück.

    Parameters
    ----------
    alignment : dict of int to dict
        Ausgabe von build_frame_alignment() oder
        build_alignment_from_frame_nrs().

    Returns
    -------
    valid : dict of int to dict
        Teilmenge von alignment, gefiltert auf is_valid=True, nach frame_nr
        geordnet.
    """
    return {fnr: entry for fnr, entry in alignment.items() if entry["is_valid"]}
