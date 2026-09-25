"""Delta Supervised vs. APMT pro Aufnahme.

Liest zwei von scripts/train/evaluate.py erzeugte Summary-CSVs (ein --method sup-Lauf,
ein --method apmt-Lauf DESSELBEN materialisierten Split-Ordners) und
berechnet pro kurz_id das Delta (APMT - Supervised) für IoU und
Centroid-Abweichung [px/mm]. Bewusst als separates Skript (nicht Teil von
scripts/train/evaluate.py): das Delta ist nur berechenbar, wenn beide Läufe bereits
existieren - kein Zwang, bei jeder Einzelauswertung beide Checkpoints
griffbereit zu haben.

Diagnose-Entscheidungsdiagramm (für die Interpretation von delta_iou/
delta_centroid_dev_px pro Aufnahme):
    Kollaps trotz Mixed-Training        -> APMT-Mechanik ist die Ursache
    kein Kollaps + gute Werte           -> das alte Transfer-Setting war die
                                            Ursache (Mixed-Ansatz behebt es)
    kein Kollaps, Supervised gleichauf  -> Mean-Teacher/Pseudo-Labels tragen
                                            nichts bei (Supervised reicht)

Usage
-----
    python -m kaefigdynamik.evaluation.compare \
        --sup_summary <split_dir>/yang_eval_summary_sup_run1.csv \
        --apmt_summary <split_dir>/yang_eval_summary_apmt_run1.csv \
        --out <split_dir>/delta_sup_vs_apmt_run1.csv

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

DELTA_COLS = [
    "recording", "iou_sup", "iou_apmt", "delta_iou",
    "centroid_dev_mean_px_sup", "centroid_dev_mean_px_apmt", "delta_centroid_dev_px",
    "centroid_dev_mean_mm_sup", "centroid_dev_mean_mm_apmt", "delta_centroid_dev_mm",
]


def _load_summary(path: Path) -> dict[str, dict]:
    """Lädt eine evaluate.SUMMARY_COLS-Summary-CSV.

    Parameters
    ----------
    path : Path
        Pfad zur Summary-CSV.

    Returns
    -------
    rows : dict of str to dict
        recording -> Zeile (dict, alle Spalten als str, wie im CSV).
    """
    with open(path, newline="", encoding="utf-8") as f:
        return {row["recording"]: row for row in csv.DictReader(f)}


def _f(row: dict, key: str) -> float:
    """Liest ein Feld als float; NaN bei fehlendem Key oder ungültigem Wert."""
    try:
        return float(row[key])
    except (KeyError, ValueError):
        return float("nan")


def compute_delta(sup_summary: Path, apmt_summary: Path) -> list[dict]:
    """Berechnet Delta (APMT - Supervised) pro kurz_id, die in BEIDEN Summary-CSVs vorkommen.

    Aufnahmen, die nur in einer der beiden Dateien stehen, werden mit einer
    Warnung übersprungen (keine Teilzeile mit fehlenden Werten).

    Parameters
    ----------
    sup_summary : Path
        Summary-CSV des --method sup-Laufs.
    apmt_summary : Path
        Summary-CSV des --method apmt-Laufs (desselben Split-Ordners).

    Returns
    -------
    rows : list of dict
        Eine Zeile pro gemeinsamer kurz_id, Spalten siehe DELTA_COLS.
    """
    sup_rows = _load_summary(sup_summary)
    apmt_rows = _load_summary(apmt_summary)

    common = sorted(set(sup_rows) & set(apmt_rows))
    only_one_side = sorted(set(sup_rows) ^ set(apmt_rows))
    if only_one_side:
        print(f"  [WARN] Nur in einer der beiden Summaries vorhanden, übersprungen: {only_one_side}")

    rows = []
    for kurz_id in common:
        s, a = sup_rows[kurz_id], apmt_rows[kurz_id]

        iou_sup, iou_apmt = _f(s, "iou"), _f(a, "iou")
        dev_px_sup, dev_px_apmt = _f(s, "centroid_dev_mean_px"), _f(a, "centroid_dev_mean_px")
        dev_mm_sup, dev_mm_apmt = _f(s, "centroid_dev_mean_mm"), _f(a, "centroid_dev_mean_mm")

        rows.append({
            "recording": kurz_id,
            "iou_sup": iou_sup, "iou_apmt": iou_apmt, "delta_iou": iou_apmt - iou_sup,
            "centroid_dev_mean_px_sup": dev_px_sup, "centroid_dev_mean_px_apmt": dev_px_apmt,
            "delta_centroid_dev_px": dev_px_apmt - dev_px_sup,
            "centroid_dev_mean_mm_sup": dev_mm_sup, "centroid_dev_mean_mm_apmt": dev_mm_apmt,
            "delta_centroid_dev_mm": dev_mm_apmt - dev_mm_sup,
        })
    return rows


def write_delta_csv(rows: list[dict], out_path: Path) -> None:
    """Schreibt die Delta-Zeilen als CSV (Spalten: DELTA_COLS).

    Parameters
    ----------
    rows : list of dict
        Zeilen wie von compute_delta() zurückgegeben.
    out_path : Path
        Zielpfad der CSV.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DELTA_COLS)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                c: (f"{row[c]:.6f}" if isinstance(row[c], float) else row[c])
                for c in DELTA_COLS
            })


def main(args_list=None) -> None:
    """Parst CLI-Argumente, berechnet das Delta und schreibt die CSV.

    Parameters
    ----------
    args_list : list of str or None, optional
        Argumentliste für Tests; None liest sys.argv.
    """
    parser = argparse.ArgumentParser(
        description="Delta Supervised vs. APMT pro Aufnahme"
    )
    parser.add_argument("--sup_summary", required=True, type=Path)
    parser.add_argument("--apmt_summary", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(args_list)

    rows = compute_delta(args.sup_summary, args.apmt_summary)
    write_delta_csv(rows, args.out)

    print(f"\n{'recording':12s} {'IoU sup':>8s} {'IoU apmt':>8s} {'Diff IoU':>8s} "
          f"{'Dev sup[px]':>12s} {'Dev apmt[px]':>12s} {'Diff Dev[px]':>10s}")
    for row in rows:
        print(
            f"{row['recording']:12s} {row['iou_sup']:8.4f} {row['iou_apmt']:8.4f} "
            f"{row['delta_iou']:+8.4f} {row['centroid_dev_mean_px_sup']:12.3f} "
            f"{row['centroid_dev_mean_px_apmt']:12.3f} {row['delta_centroid_dev_px']:+10.3f}"
        )
    print(f"\nGespeichert: {args.out}")


if __name__ == "__main__":
    main()
