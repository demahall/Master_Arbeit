"""
test_evaluate_summary_schema.py – Unit-Test: append_summary_row() Schema-Guard (T19, DD#75)

Verifiziert die T19-Ergänzung an append_summary_row(): SUMMARY_COLS wurde um
'boundary_iou_avg' erweitert. Ein Anhängen an eine VOR dieser Erweiterung
erzeugte Summary-CSV (eine Spalte weniger im Header) darf NICHT still eine
Zeile mit mehr Werten als Spaltennamen anhängen (Spaltenversatz) - stattdessen
muss ein klarer ValueError geworfen werden, ohne die Datei zu verändern.
"""

import csv
from pathlib import Path

from Yang_Algorithmus.pipeline.evaluate import SUMMARY_COLS, append_summary_row

_OLD_SUMMARY_COLS = [
    "run_index", "recording", "eval_split", "n_frames",
    "accuracy", "precision", "recall", "f1", "iou",
    "centroid_dev_mean_px", "centroid_dev_std_px",
    "centroid_dev_mean_mm", "centroid_dev_std_mm",
    "inference_ms_mean", "pixel_to_mm",
]


def _new_row() -> dict:
    return {
        "run_index": 1, "recording": "A", "eval_split": "mixed_test", "n_frames": 10,
        "accuracy": 0.99, "precision": 0.98, "recall": 0.97, "f1": 0.975, "iou": 0.95,
        "centroid_dev_mean_px": 1.0, "centroid_dev_std_px": 0.1,
        "centroid_dev_mean_mm": 0.02, "centroid_dev_std_mm": 0.002,
        "inference_ms_mean": 10.0, "pixel_to_mm": 0.02,
        "boundary_iou_avg": 0.87,
        "single_contour_pct": 98.5,
    }


def test_summary_cols_includes_boundary_iou_avg():
    assert "boundary_iou_avg" in SUMMARY_COLS


def test_summary_cols_includes_single_contour_pct():
    assert "single_contour_pct" in SUMMARY_COLS


def test_append_summary_row_fresh_file_writes_current_schema(tmp_path):
    out_csv = tmp_path / "summary.csv"
    append_summary_row(_new_row(), out_csv)

    with open(out_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    assert rows[0] == SUMMARY_COLS
    assert rows[1][SUMMARY_COLS.index("boundary_iou_avg")] == "0.87000000"


def test_append_summary_row_raises_on_schema_mismatch_without_modifying_file(tmp_path):
    """Eine vor T19 erzeugte Summary-CSV (alter Header, eine Spalte weniger) -
    Anhaengen muss mit ValueError abbrechen, OHNE die Datei zu veraendern
    (kein stiller Spaltenversatz)."""
    out_csv = tmp_path / "old_summary.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(_OLD_SUMMARY_COLS)
        w.writerow(["1", "A", "mixed_test", "10", "0.99", "0.98", "0.97", "0.975",
                    "0.95", "1.0", "0.1", "0.02", "0.002", "10.0", "0.02"])

    content_before = out_csv.read_text(encoding="utf-8")

    try:
        append_summary_row(_new_row(), out_csv)
        assert False, "sollte ValueError werfen (Schema-Mismatch)"
    except ValueError as e:
        assert "boundary_iou_avg" in str(e) or "Schema-Mismatch" in str(e)

    content_after = out_csv.read_text(encoding="utf-8")
    assert content_after == content_before  # Datei unveraendert - kein Spaltenversatz
