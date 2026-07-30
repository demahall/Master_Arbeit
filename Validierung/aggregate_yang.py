"""
aggregate_yang.py – B5: Aggregation ueber 3 Yang-Laeufe  ->  Bewertungsmatrix
===============================================================================

Liest yang_eval_summary_run1/2/3.csv aus MASK_DIR, aggregiert avg/min/max/range
pro (Aufnahme, Metrik) und gibt die Bewertungsmatrix auf der Konsole aus sowie
als CSV.

Verwendung (aus Projektstamm):
    python -m Validierung.aggregate_yang

Voraussetzung: alle 3 Laeufe wurden mit run_yang_eval.py abgeschlossen
    python -m Validierung.run_yang_eval --run_index 1
    python -m Validierung.run_yang_eval --run_index 2
    python -m Validierung.run_yang_eval --run_index 3

Output:
    MASK_DIR/yang_bewertungsmatrix.csv   (agg. Ergebnisse, alle Aufnahmen)

Tabellenstruktur (V1 – bereinigt):
    Meta          : recording, eval_split, domain_label, n_frames
    Segmentierung : accuracy, precision, recall, f1, iou  [avg/min/max/range]
    Centroid      : centroid_dev_px  [avg / global_min / global_max / std_avg]
                    centroid_dev_mm  [avg / global_min / global_max / std_avg]
                    (avg/global_min/global_max aus Frame-Mittel je Lauf,
                     min/max UEBER die Laeufe; std_avg = Mittel der Frame-Std)
    Inferenz      : inference_ms  [avg/min/max/range]
                    (leer, falls Summary-CSV keine Zeitspalte hat – V2 klaert das)

L->S-Zwilling und confoundierte Targets werden explizit markiert.
"""

from __future__ import annotations

import sys
import csv
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import MASK_DIR, ALL_RECORDINGS

# L->S-Zwilling: selbe Bedingungen wie Source, nur S-Lagerung statt L
_L2S_ZWILLING = "GMNS_6_5k_127N_noAir_norattle_001_OK"

# Method-Tag fuer Output-Dateinamen (analog run_yang_eval.py): 'sup' bleibt
# untagged (Rueckwaertskompat. zu bereits abgeschlossenen B5-Laeufen).
def _tag(method: str) -> str:
    return "" if method == "sup" else f"_{method}"

# ── Aggregations-Schema (V1) ────────────────────────────────────────────────
# Segmentierungsmetriken: 4 Stats (avg/min/max/range) UEBER die Laeufe.
_SEG_METRICS = ["accuracy", "precision", "recall", "f1", "iou"]

# Centroid: reduzierte Spalten pro Einheit (px/mm).
#   {prefix}_avg        = Mittel UEBER Laeufe des per-Lauf-Frame-Mittels
#   {prefix}_global_min = min  UEBER Laeufe  (= min(mean_run1, mean_run2, mean_run3))
#   {prefix}_global_max = max  UEBER Laeufe
#   {prefix}_std_avg    = Mittel UEBER Laeufe der per-Lauf-Frame-Std
# Die Summary-CSV liefert je Lauf nur Frame-Mittel/-Std (kein Frame-min/max),
# darum ist global_min/max die Lauf-zu-Lauf-Spanne der Frame-Mittel (DD#3).
# (prefix, src_mean_col, src_std_col)  – src-Spalten stammen aus der Summary-CSV
_CENTROID_SPECS = [
    ("centroid_dev_px", "centroid_dev_mean_px", "centroid_dev_std_px"),
    ("centroid_dev_mm", "centroid_dev_mean_mm", "centroid_dev_std_mm"),
]

# Inferenzzeit: 4 Stats (avg/min/max/range) UEBER die Laeufe.
# Quellspalte in der Summary-CSV (V2 klaert evtl. Umbenennung/Ergaenzung upstream).
_INFER_SRC = "inference_ms_mean"
_INFER_OUT = "inference_ms"

# Boundary IoU (Postprocessing-Diagnostik, DD#70): kein Summary-CSV-Feld,
# sondern per-Frame-Spalte in yang_eval[_apmt]_run{k}_perframe.csv
# (evaluate_recording_cross_domain(), DD#70). boundary_iou_avg = Mittel ueber
# alle Frames EINES Laufs, dann gemittelt UEBER die Laeufe (analog zum
# bestehenden avg-Muster der anderen Stats). Aeltere Laeufe (vor DD#70) ohne
# 'boundary_iou'-Spalte in der per-Frame-CSV liefern einfach keine Werte ->
# "nan" statt Fehler.
_BOUNDARY_IOU_OUT = "boundary_iou_avg"


# Spalten der Aggregations-CSV (Reihenfolge = Ausgabe-Reihenfolge)
def _agg_cols():
    cols = ["recording", "eval_split", "domain_label", "n_frames"]
    for m in _SEG_METRICS:
        for stat in ("avg", "min", "max", "range"):
            cols.append(f"{m}_{stat}")
    for prefix, _, _ in _CENTROID_SPECS:
        cols += [
            f"{prefix}_avg",
            f"{prefix}_global_min",
            f"{prefix}_global_max",
            f"{prefix}_std_avg",
        ]
    for stat in ("avg", "min", "max", "range"):
        cols.append(f"{_INFER_OUT}_{stat}")
    cols.append(_BOUNDARY_IOU_OUT)
    return cols


def _perframe_csv_path(rec: str, run_index: int, method: str) -> Path:
    """Pfad zur per-Frame-CSV eines Laufs (run_yang_eval.py::eval_recording())."""
    return MASK_DIR / rec / f"yang_eval{_tag(method)}_run{run_index}_perframe.csv"


def _load_perframe_boundary_iou(rec: str, run_index: int, method: str) -> list[float]:
    """
    Liest die 'boundary_iou'-Spalte aus der per-Frame-CSV eines Laufs
    (DD#70), NaN/leere Werte uebersprungen. Fehlende Datei/Spalte (aeltere
    Laeufe vor DD#70) -> leere Liste, kein Fehler.
    """
    path = _perframe_csv_path(rec, run_index, method)
    if not path.exists():
        return []
    vals = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            v = row.get("boundary_iou", "")
            try:
                fv = float(v)
            except (ValueError, TypeError):
                continue
            if fv == fv:  # NaN-Filter
                vals.append(fv)
    return vals


def _domain_label(rec: str, eval_split: str) -> str:
    if eval_split == "K1_source":
        return "In-Domain (K1)"
    if rec == _L2S_ZWILLING:
        return "L->S Transfer (K3)"
    return "Confounded (K3)"


# ===========================================================================
# LESEN DER SUMMARY-CSVS
# ===========================================================================

def load_run_csv(run_index: int, method: str = "sup") -> list[dict]:
    """Liest yang_eval_summary[_{method}]_run{k}.csv und gibt Liste von row-dicts zurueck."""
    path = MASK_DIR / f"yang_eval_summary{_tag(method)}_run{run_index}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Summary CSV fuer Lauf {run_index} (method={method!r}) nicht gefunden: {path}\n"
            f"Zuerst ausführen:\n"
            f"  python -m Validierung.run_yang_eval --run_index {run_index} --method {method}"
        )
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    print(f"  Gelesen: {path.name}  ({len(rows)} Aufnahmen)")
    return rows


# ===========================================================================
# AGGREGATION
# ===========================================================================

def _collect(rows: list[dict], col: str) -> list[float]:
    """Endliche float-Werte einer Spalte ueber alle Laeufe (NaN/leer uebersprungen)."""
    vals = []
    for r in rows:
        v = r.get(col, "")
        try:
            f = float(v)
        except (ValueError, TypeError):
            continue
        if f == f:  # NaN-Filter
            vals.append(f)
    return vals


def _stats_over_runs(vals: list[float]) -> dict | None:
    """avg/min/max/range UEBER die Laeufe; None wenn keine Werte."""
    if not vals:
        return None
    arr = np.array(vals, dtype=float)
    return {
        "avg":   float(np.mean(arr)),
        "min":   float(np.min(arr)),
        "max":   float(np.max(arr)),
        "range": float(np.max(arr) - np.min(arr)),
    }


def _fmt6(x: float) -> str:
    return f"{x:.6f}"


def aggregate(all_rows: list[list[dict]], method: str = "sup") -> list[dict]:
    """
    all_rows[k] = Liste von rows fuer Lauf k+1.
    Gibt Liste von agg.-Dicts (eine Zeile pro Aufnahme) zurueck.

    Aggregationsebene: die Summary-CSV liefert je Lauf bereits Frame-Mittel
    (centroid_dev_mean_*) und Frame-Std (centroid_dev_std_*). Hier wird nur
    noch UEBER die 3 Laeufe aggregiert (Reproduzierbarkeit, DD#3), nicht erneut
    ueber Frames. Ausnahme: boundary_iou_avg (DD#70) steht nicht in der
    Summary-CSV, sondern wird je Lauf aus der per-Frame-CSV nachgeladen und
    dort einmal ueber die Frames gemittelt, dann wie die anderen Stats ueber
    die Laeufe gemittelt.
    """
    # Gruppe: recording -> liste von rows (eine je Lauf)
    by_rec: dict[str, list[dict]] = defaultdict(list)
    for run_rows in all_rows:
        for row in run_rows:
            by_rec[row["recording"]].append(row)

    agg_results = []
    for rec in ALL_RECORDINGS:
        rows = by_rec.get(rec, [])
        if not rows:
            print(f"  [WARN] Keine Daten fuer Aufnahme: {rec}")
            continue

        eval_split = rows[0].get("eval_split", "?")
        label      = _domain_label(rec, eval_split)

        # n_frames identisch ueber Laeufe (gleiches Testset / gleiche valide Frames)
        n_frames_vals = _collect(rows, "n_frames")
        n_frames = int(round(np.mean(n_frames_vals))) if n_frames_vals else 0

        agg = {
            "recording":    rec,
            "eval_split":   eval_split,
            "domain_label": label,
            "n_frames":     n_frames,
        }

        # ── Segmentierung: avg/min/max/range ueber Laeufe ──────────────────
        for m in _SEG_METRICS:
            s = _stats_over_runs(_collect(rows, m))
            for stat in ("avg", "min", "max", "range"):
                agg[f"{m}_{stat}"] = _fmt6(s[stat]) if s else "nan"

        # ── Centroid: avg/global_min/global_max (Frame-Mittel) + std_avg ───
        for prefix, src_mean, src_std in _CENTROID_SPECS:
            s_mean   = _stats_over_runs(_collect(rows, src_mean))
            std_vals = _collect(rows, src_std)
            std_avg  = float(np.mean(std_vals)) if std_vals else None

            agg[f"{prefix}_avg"]        = _fmt6(s_mean["avg"]) if s_mean else "nan"
            agg[f"{prefix}_global_min"] = _fmt6(s_mean["min"]) if s_mean else "nan"
            agg[f"{prefix}_global_max"] = _fmt6(s_mean["max"]) if s_mean else "nan"
            agg[f"{prefix}_std_avg"]    = _fmt6(std_avg) if std_avg is not None else "nan"

        # ── Inferenzzeit: avg/min/max/range ueber Laeufe ───────────────────
        # leer, falls Summary-CSV keine Zeitspalte enthaelt (V2 klaert das)
        s_inf = _stats_over_runs(_collect(rows, _INFER_SRC))
        for stat in ("avg", "min", "max", "range"):
            agg[f"{_INFER_OUT}_{stat}"] = _fmt6(s_inf[stat]) if s_inf else ""

        # ── Boundary IoU (DD#70): pro Lauf aus per-Frame-CSV mitteln, dann
        #    ueber die Laeufe mitteln (analog zum avg-Muster oben) ──────────
        biou_run_means = []
        for row in rows:
            try:
                run_idx = int(row["run_index"])
            except (KeyError, ValueError):
                continue
            vals = _load_perframe_boundary_iou(rec, run_idx, method)
            if vals:
                biou_run_means.append(float(np.mean(vals)))
        agg[_BOUNDARY_IOU_OUT] = _fmt6(float(np.mean(biou_run_means))) if biou_run_means else "nan"

        agg_results.append(agg)

    return agg_results


# ===========================================================================
# CSV SPEICHERN
# ===========================================================================

def save_bewertungsmatrix(agg_results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = _agg_cols()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in agg_results:
            w.writerow(row)
    print(f"\n  Bewertungsmatrix gespeichert: {path}")


# ===========================================================================
# KONSOLENTABELLE
# ===========================================================================

def print_bewertungsmatrix(agg_results: list[dict], n_runs: int) -> None:
    """Gibt zwei Tabellen aus: Masken-Metriken und Centroid-Abweichungen."""
    print(f"\n  {'='*90}")
    print(f"  Yang SAM-UNet  Bewertungsmatrix  ({n_runs} Lauefe, avg +/- [min-max])")
    print(f"  {'='*90}")

    # ── Tabelle 1: Segmentierungsmetriken ───────────────────────────────
    print(f"\n  --- Segmentierung (512-Crop-Space) ---")
    hdr = (f"  {'Aufnahme':<44} {'Domain':<22}"
           f" {'IoU avg':>8} {'IoU rng':>8}"
           f" {'F1 avg':>7} {'Acc avg':>8}")
    print(hdr)
    print(f"  {'-'*90}")
    for r in agg_results:
        rec   = r["recording"]
        lbl   = r["domain_label"]
        sep   = "  |" if "In-Domain" in lbl else "   "
        iou_a = _f(r.get("iou_avg"))
        iou_r = _f(r.get("iou_range"))
        f1_a  = _f(r.get("f1_avg"))
        acc_a = _f(r.get("accuracy_avg"))
        print(f"{sep} {rec:<44} {lbl:<22}"
              f" {iou_a:>8} {iou_r:>8}"
              f" {f1_a:>7} {acc_a:>8}")

    # ── Tabelle 2: Centroid-Abweichung ───────────────────────────────────
    print(f"\n  --- Centroid-Abweichung (1024-Original-Space) ---")
    hdr2 = (f"  {'Aufnahme':<44} {'Domain':<22}"
            f" {'dev_px avg':>10} {'dev_px rng':>10}"
            f" {'dev_mm avg':>10} {'dev_mm rng':>10}"
            f" {'ms/img':>7}")
    print(hdr2)
    print(f"  {'-'*105}")
    for r in agg_results:
        rec   = r["recording"]
        lbl   = r["domain_label"]
        sep   = "  |" if "In-Domain" in lbl else "   "
        dpxa  = _f(r.get("centroid_dev_px_avg"), fmt=".3f")
        dpxr  = _f(_run_spread(r, "centroid_dev_px"), fmt=".3f")
        dmma  = _f(r.get("centroid_dev_mm_avg"), fmt=".4f")
        dmmr  = _f(_run_spread(r, "centroid_dev_mm"), fmt=".4f")
        ms    = _f(r.get("inference_ms_avg"), fmt=".1f")
        print(f"{sep} {rec:<44} {lbl:<22}"
              f" {dpxa:>10} {dpxr:>10}"
              f" {dmma:>10} {dmmr:>10}"
              f" {ms:>7}")

    print(f"\n  {'='*90}")
    print(f"  Legende:")
    print(f"   In-Domain (K1)       : Source-Aufnahme, Testsplit-Rest nach train_count=900 + 15% Val (split_seed=42, DD#3)")
    print(f"   L->S Transfer (K3)   : gleiche Bedingungen, anderes Gehaeuse (kontrolliert)")
    print(f"   Confounded (K3)      : andere Vorspannung / Drehzahl / Luft (konfundiert)")
    print(f"   rng = max - min ueber {n_runs} Laeufe (Reproduzierbarkeit)")
    print(f"  {'='*90}\n")


def _f(v, fmt=".4f"):
    if v is None or v == "nan" or v == "":
        return "  nan"
    try:
        return f"{float(v):{fmt}}"
    except (ValueError, TypeError):
        return str(v)


def _run_spread(r: dict, prefix: str):
    """Lauf-zu-Lauf-Spanne (global_max - global_min) fuer die Konsolenanzeige."""
    lo = r.get(f"{prefix}_global_min")
    hi = r.get(f"{prefix}_global_max")
    try:
        return f"{float(hi) - float(lo):.6f}"
    except (ValueError, TypeError):
        return None


# ===========================================================================
# HAUPTPROGRAMM
# ===========================================================================

def main(args_list=None) -> list[dict]:
    parser = argparse.ArgumentParser(
        description="B5: Aggregation Yang-Eval ueber 3 Laeufe -> Bewertungsmatrix"
    )
    parser.add_argument(
        "--runs", type=int, nargs="+", default=[1, 2, 3],
        help="Welche Laeufe aggregiert werden (Standard: 1 2 3)"
    )
    parser.add_argument(
        "--method", type=str, default="sup", choices=["sup", "apmt"],
        help="Modelltyp (DD#35-Konvention). 'sup' (Standard) = unveraendert wie bisher. "
             "'apmt' = liest die '_apmt'-getaggten Summary-CSVs und schreibt eine "
             "eigene Bewertungsmatrix, ohne die Supervised-Matrix zu ueberschreiben."
    )
    parser.add_argument(
        "--out", type=str, default=None,
        help="Ausgabe-CSV (Standard: MASK_DIR/yang_bewertungsmatrix[_apmt].csv)"
    )
    args = parser.parse_args(args_list)

    run_indices = args.runs
    method = args.method
    print(f"\n  {'='*60}")
    print(f"  Yang B5 Aggregation  –  Laeufe: {run_indices}  –  method={method}")
    print(f"  {'='*60}")

    # Alle Summary-CSVs laden
    available: list[list[dict]] = []
    missing: list[int] = []
    for k in run_indices:
        try:
            rows = load_run_csv(k, method)
            available.append(rows)
        except FileNotFoundError as e:
            print(f"  [WARN] {e}")
            missing.append(k)

    if not available:
        print("\n  [FEHLER] Keine Summary-CSVs gefunden. Zuerst run_yang_eval.py ausfuehren.")
        return []

    if missing:
        print(f"\n  [WARN] Fehlende Laeufe: {missing} – Aggregation mit {len(available)} Lauf/Laeufe.")

    agg = aggregate(available, method)

    out_path = Path(args.out) if args.out else MASK_DIR / f"yang_bewertungsmatrix{_tag(method)}.csv"
    save_bewertungsmatrix(agg, out_path)

    print_bewertungsmatrix(agg, n_runs=len(available))

    return agg


if __name__ == "__main__":
    main()
