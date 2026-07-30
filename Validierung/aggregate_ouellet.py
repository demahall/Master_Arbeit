"""
aggregate_ouellet.py – Aggregation Ouellet-Ergebnisse → Bewertungsmatrix
=========================================================================

Liest pro Aufnahme die {aufnahme}_ergebnisse.csv aus OUELLET_DIR,
joiniert mit Holland .mat über frame_nr, berechnet Centroid-Abweichung
und schreibt eine Zeile pro Aufnahme in die Bewertungsmatrix.

Ouellet ist deterministisch (kein Multi-Run).
Keine Segmentierungs- oder Split-Spalten.

Verwendung (aus Projektstamm):
    python -m Validierung.aggregate_ouellet

Output:
    D:/Masterthesis/Output_Data/Ergebnisse/ouellet_bewertungsmatrix.csv
"""

from __future__ import annotations

import sys
import csv
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import (BASE_DIR, BASE_TIF_DIR, ALL_RECORDINGS,
                   get_output_dir, load_mat_from_data_subfolder)
from mat_loader.frame_alignment import build_frame_alignment, get_valid_frames

_ERGEBNISSE_DIR = BASE_DIR / "Output_Data" / "Ergebnisse"
_OUT_CSV        = _ERGEBNISSE_DIR / "ouellet_bewertungsmatrix.csv"

_OUTPUT_COLS = [
    "recording", "n_frames",
    "centroid_dev_mm_avg", "centroid_dev_mm_min",
    "centroid_dev_mm_max", "centroid_dev_mm_std",
    "centroid_dev_px_avg", "centroid_dev_px_min",
    "centroid_dev_px_max", "centroid_dev_px_std",
    "inference_ms_avg", "inference_ms_min",
    "inference_ms_max", "inference_ms_range",
    "boundary_iou_avg",
]


# ===========================================================================
# LADEN
# ===========================================================================

def _load_ouellet_csv(csv_path: Path) -> dict[int, dict]:
    """Liest {aufnahme}_ergebnisse.csv und gibt dict[frame_nr → row] zurück."""
    rows: dict[int, dict] = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                fnr = int(row["frame_nr"])
            except (KeyError, ValueError):
                continue
            rows[fnr] = row
    return rows


def _safe_float(s: str) -> float | None:
    """Parst float aus String; None bei leerem String, Fehler oder NaN."""
    try:
        v = float(s)
        return None if (v != v) else v
    except (ValueError, TypeError):
        return None


# ===========================================================================
# AGGREGATION
# ===========================================================================

def aggregate_recording(recording: str) -> dict | None:
    """
    Aggregiert Ouellet-Ergebnisse für eine Aufnahme.

    Join: Holland-valide Frames (EvalParams-gefiltert) ∩ Ouellet-Frames (status=ok).
    Centroid-Abweichung: euklidische Distanz Ouellet (x,y) vs. Holland cage_outer (cx,cy).
    Gibt None zurück wenn CSV oder .mat fehlt oder kein gemeinsamer Frame vorliegt.
    """
    recording_dir = BASE_TIF_DIR / recording
    ouellet_dir   = get_output_dir("ouellet", recording_dir)
    csv_path      = ouellet_dir / f"{recording}_ergebnisse.csv"

    if not csv_path.exists():
        print(f"  [WARN] Keine Ouellet-CSV: {csv_path}")
        return None

    try:
        params = load_mat_from_data_subfolder(recording_dir)
    except FileNotFoundError as e:
        print(f"  [WARN] {e}")
        return None

    px2mm        = params.pixel_to_mm
    alignment    = build_frame_alignment(params, recording_dir)
    valid_h      = get_valid_frames(alignment)
    params.close()

    ouellet_rows = _load_ouellet_csv(csv_path)

    dev_px_list: list[float] = []
    infer_ms_list: list[float] = []
    # boundary_iou (DD#70): Ouellet-ergebnisse.csv hat aktuell KEINE
    # boundary_iou-Spalte (klassischer Ellipsendetektor ohne Segmentierungs-
    # maske) - _safe_float() liefert dann durchgehend None, die Liste bleibt
    # leer und boundary_iou_avg wird "" (statt Fehler). Zukunftssicher, falls
    # die Spalte spaeter ergaenzt wird.
    boundary_iou_list: list[float] = []
    n_skipped_no_ouellet = 0
    n_skipped_status     = 0
    n_skipped_coords     = 0

    for fnr, h_entry in valid_h.items():
        orow = ouellet_rows.get(fnr)
        if orow is None:
            n_skipped_no_ouellet += 1
            continue
        if orow.get("status", "").strip() != "ok":
            n_skipped_status += 1
            continue

        cx_o = _safe_float(orow.get("x_center", ""))
        cy_o = _safe_float(orow.get("y_center", ""))
        if cx_o is None or cy_o is None:
            n_skipped_coords += 1
            continue

        cx_h = h_entry["cage_outer"]["cx"]
        cy_h = h_entry["cage_outer"]["cy"]
        dev_px_list.append(float(np.hypot(cx_o - cx_h, cy_o - cy_h)))

        t_ms = _safe_float(orow.get("t_total_ms", ""))
        if t_ms is not None:
            infer_ms_list.append(t_ms)

        b_iou = _safe_float(orow.get("boundary_iou", ""))
        if b_iou is not None:
            boundary_iou_list.append(b_iou)

    n = len(dev_px_list)
    skip_info = ""
    if n_skipped_no_ouellet or n_skipped_status or n_skipped_coords:
        skip_info = (f"  (übersprungen: {n_skipped_no_ouellet} kein Ouellet-Eintrag, "
                     f"{n_skipped_status} status≠ok, {n_skipped_coords} leere Koordinaten)")
    print(f"  {recording:<50}  {n:>5} Frames{skip_info}")

    if n == 0:
        print(f"  [WARN] Keine gemeinsamen validen Frames für {recording}")
        return None

    px_arr = np.array(dev_px_list,  dtype=float)
    mm_arr = px_arr * px2mm
    ms_arr = np.array(infer_ms_list, dtype=float) if infer_ms_list else None

    def _f6(x: float) -> str:
        return f"{x:.6f}"

    return {
        "recording":           recording,
        "n_frames":            n,
        "centroid_dev_mm_avg": _f6(float(np.mean(mm_arr))),
        "centroid_dev_mm_min": _f6(float(np.min(mm_arr))),
        "centroid_dev_mm_max": _f6(float(np.max(mm_arr))),
        "centroid_dev_mm_std": _f6(float(np.std(mm_arr))),
        "centroid_dev_px_avg": _f6(float(np.mean(px_arr))),
        "centroid_dev_px_min": _f6(float(np.min(px_arr))),
        "centroid_dev_px_max": _f6(float(np.max(px_arr))),
        "centroid_dev_px_std": _f6(float(np.std(px_arr))),
        "inference_ms_avg":    _f6(float(np.mean(ms_arr)))             if ms_arr is not None else "",
        "inference_ms_min":    _f6(float(np.min(ms_arr)))              if ms_arr is not None else "",
        "inference_ms_max":    _f6(float(np.max(ms_arr)))              if ms_arr is not None else "",
        "inference_ms_range":  _f6(float(np.max(ms_arr) - np.min(ms_arr))) if ms_arr is not None else "",
        "boundary_iou_avg":    _f6(float(np.mean(boundary_iou_list)))  if boundary_iou_list else "",
    }


# ===========================================================================
# SPEICHERN
# ===========================================================================

def save_bewertungsmatrix(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_OUTPUT_COLS, extrasaction="ignore")
        w.writeheader()
        for row in results:
            w.writerow(row)
    print(f"\n  Bewertungsmatrix gespeichert: {path}")


# ===========================================================================
# KONSOLENTABELLE
# ===========================================================================

def _f(v, fmt=".4f"):
    if v is None or v == "" or v == "nan":
        return "  nan"
    try:
        return f"{float(v):{fmt}}"
    except (ValueError, TypeError):
        return str(v)


def print_bewertungsmatrix(results: list[dict]) -> None:
    print(f"\n  {'='*95}")
    print(f"  Ouellet  Bewertungsmatrix  (deterministisch, 1 Lauf)")
    print(f"  {'='*95}")
    hdr = (f"  {'Aufnahme':<50} {'n':>6}"
           f" {'dev_px avg':>10} {'dev_px std':>10}"
           f" {'dev_mm avg':>10} {'dev_mm std':>10}"
           f" {'ms/img avg':>10}")
    print(hdr)
    print(f"  {'-'*105}")

    for r in results:
        rec   = r["recording"]
        n     = r["n_frames"]
        dpxa  = _f(r.get("centroid_dev_px_avg"), fmt=".3f")
        dpxs  = _f(r.get("centroid_dev_px_std"), fmt=".3f")
        dmma  = _f(r.get("centroid_dev_mm_avg"), fmt=".4f")
        dmms  = _f(r.get("centroid_dev_mm_std"), fmt=".4f")
        ms    = _f(r.get("inference_ms_avg"),    fmt=".1f")
        print(f"   {rec:<50} {n:>6}"
              f" {dpxa:>10} {dpxs:>10}"
              f" {dmma:>10} {dmms:>10}"
              f" {ms:>10}")

    print(f"\n  {'='*95}")
    print(f"   Legende: dev = Abweichung Ouellet vs. Holland (cage_outer), "
          f"std = Std. über Frames, ms = t_total_ms")
    print(f"  {'='*95}\n")


# ===========================================================================
# HAUPTPROGRAMM
# ===========================================================================

def main(args_list=None) -> list[dict]:
    parser = argparse.ArgumentParser(
        description="Aggregation Ouellet-Ergebnisse → ouellet_bewertungsmatrix.csv"
    )
    parser.add_argument(
        "--out", type=str, default=None,
        help=f"Ausgabe-CSV (Standard: {_OUT_CSV})"
    )
    args = parser.parse_args(args_list)

    out_path = Path(args.out) if args.out else _OUT_CSV

    print(f"\n  {'='*60}")
    print(f"  Ouellet Aggregation – {len(ALL_RECORDINGS)} Aufnahmen")
    print(f"  {'='*60}")

    results = []
    for rec in ALL_RECORDINGS:
        row = aggregate_recording(rec)
        if row is not None:
            results.append(row)

    if not results:
        print("\n  [FEHLER] Keine Ergebnisse. Ouellet-Pipeline zuerst ausführen.")
        return []

    save_bewertungsmatrix(results, out_path)
    print_bewertungsmatrix(results)
    return results


if __name__ == "__main__":
    main()
