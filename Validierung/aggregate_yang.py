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

Tabellenstruktur:
    Spalte    : recording, eval_split, domain_label
    Metriken  : accuracy, precision, recall, f1, iou  [avg/min/max/range]
                centroid_dev_mean_px, centroid_dev_std_px  [avg/min/max/range]
                centroid_dev_mean_mm, centroid_dev_std_mm  [avg/min/max/range]
                inference_ms_mean  [avg/min/max/range]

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

from paths import MASK_DIR, SOURCE_RECORDING, TARGET_RECORDINGS

# Aufnahmen-Reihenfolge (K1 zuerst, dann K3 Targets in Reihenfolge aus paths.py)
_ALL_RECORDINGS = [SOURCE_RECORDING] + list(TARGET_RECORDINGS)

# L->S-Zwilling: selbe Bedingungen wie Source, nur S-Lagerung statt L
_L2S_ZWILLING = "GMNS_6_5k_127N_noAir_norattle_001_OK"

# Metriken, ueber die aggregiert wird (numerische Spalten)
_METRIC_COLS = [
    "accuracy", "precision", "recall", "f1", "iou",
    "centroid_dev_mean_px", "centroid_dev_std_px",
    "centroid_dev_mean_mm", "centroid_dev_std_mm",
    "inference_ms_mean",
]

# Spalten der Aggregations-CSV
def _agg_cols():
    cols = ["recording", "eval_split", "domain_label", "n_frames_avg"]
    for m in _METRIC_COLS:
        for stat in ("avg", "min", "max", "range"):
            cols.append(f"{m}_{stat}")
    return cols


def _domain_label(rec: str, eval_split: str) -> str:
    if eval_split == "K1_source":
        return "In-Domain (K1)"
    if rec == _L2S_ZWILLING:
        return "L->S Transfer (K3)"
    return "Confounded (K3)"


# ===========================================================================
# LESEN DER SUMMARY-CSVS
# ===========================================================================

def load_run_csv(run_index: int) -> list[dict]:
    """Liest yang_eval_summary_run{k}.csv und gibt Liste von row-dicts zurueck."""
    path = MASK_DIR / f"yang_eval_summary_run{run_index}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Summary CSV fuer Lauf {run_index} nicht gefunden: {path}\n"
            f"Zuerst ausführen:\n"
            f"  python -m Validierung.run_yang_eval --run_index {run_index}"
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

def aggregate(all_rows: list[list[dict]]) -> list[dict]:
    """
    all_rows[k] = Liste von rows fuer Lauf k+1.
    Gibt Liste von agg.-Dicts (eine Zeile pro Aufnahme) zurueck.
    """
    # Gruppe: recording -> liste von rows (eine je Lauf)
    by_rec: dict[str, list[dict]] = defaultdict(list)
    for run_rows in all_rows:
        for row in run_rows:
            rec = row["recording"]
            by_rec[rec].append(row)

    agg_results = []
    for rec in _ALL_RECORDINGS:
        rows = by_rec.get(rec, [])
        if not rows:
            print(f"  [WARN] Keine Daten fuer Aufnahme: {rec}")
            continue

        eval_split = rows[0].get("eval_split", "?")
        label = _domain_label(rec, eval_split)

        # n_frames: Durchschnitt ueber Laeufe (sollte identisch sein)
        n_frames_vals = [float(r["n_frames"]) for r in rows if r.get("n_frames")]
        n_frames_avg = np.mean(n_frames_vals) if n_frames_vals else float("nan")

        agg = {
            "recording":    rec,
            "eval_split":   eval_split,
            "domain_label": label,
            "n_frames_avg": f"{n_frames_avg:.1f}",
        }

        for m in _METRIC_COLS:
            vals = []
            for r in rows:
                v = r.get(m, "")
                try:
                    vals.append(float(v))
                except (ValueError, TypeError):
                    pass

            if not vals:
                for stat in ("avg", "min", "max", "range"):
                    agg[f"{m}_{stat}"] = "nan"
                continue

            arr = np.array(vals, dtype=float)
            agg[f"{m}_avg"]   = f"{np.mean(arr):.6f}"
            agg[f"{m}_min"]   = f"{np.min(arr):.6f}"
            agg[f"{m}_max"]   = f"{np.max(arr):.6f}"
            agg[f"{m}_range"] = f"{np.max(arr) - np.min(arr):.6f}"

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
        dpxa  = _f(r.get("centroid_dev_mean_px_avg"), fmt=".3f")
        dpxr  = _f(r.get("centroid_dev_mean_px_range"), fmt=".3f")
        dmma  = _f(r.get("centroid_dev_mean_mm_avg"), fmt=".4f")
        dmmr  = _f(r.get("centroid_dev_mean_mm_range"), fmt=".4f")
        ms    = _f(r.get("inference_ms_mean_avg"), fmt=".1f")
        print(f"{sep} {rec:<44} {lbl:<22}"
              f" {dpxa:>10} {dpxr:>10}"
              f" {dmma:>10} {dmmr:>10}"
              f" {ms:>7}")

    print(f"\n  {'='*90}")
    print(f"  Legende:")
    print(f"   In-Domain (K1)       : Source-Aufnahme, 10%-Testset (split_seed=42)")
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
        "--out", type=str, default=None,
        help="Ausgabe-CSV (Standard: MASK_DIR/yang_bewertungsmatrix.csv)"
    )
    args = parser.parse_args(args_list)

    run_indices = args.runs
    print(f"\n  {'='*60}")
    print(f"  Yang B5 Aggregation  –  Laeufe: {run_indices}")
    print(f"  {'='*60}")

    # Alle Summary-CSVs laden
    available: list[list[dict]] = []
    missing: list[int] = []
    for k in run_indices:
        try:
            rows = load_run_csv(k)
            available.append(rows)
        except FileNotFoundError as e:
            print(f"  [WARN] {e}")
            missing.append(k)

    if not available:
        print("\n  [FEHLER] Keine Summary-CSVs gefunden. Zuerst run_yang_eval.py ausfuehren.")
        return []

    if missing:
        print(f"\n  [WARN] Fehlende Laeufe: {missing} – Aggregation mit {len(available)} Lauf/Laeufe.")

    agg = aggregate(available)

    out_path = Path(args.out) if args.out else MASK_DIR / "yang_bewertungsmatrix.csv"
    save_bewertungsmatrix(agg, out_path)

    print_bewertungsmatrix(agg, n_runs=len(available))

    return agg


if __name__ == "__main__":
    main()
