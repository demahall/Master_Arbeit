"""
test_aggregate_yang.py – Unit-Test: boundary_iou_avg in der Bewertungsmatrix (DD#70)

Verifiziert die 30.07.2026er Ergaenzung an aggregate_yang.py: eine neue Spalte
'boundary_iou_avg' im 36+1-Spalten-Schema, gespeist aus der per-Frame-CSV
(yang_eval[_apmt]_run{k}_perframe.csv, DD#70 - dort liegt boundary_iou pro
Frame, NICHT in der Summary-CSV). Pro Lauf wird ueber die Frames gemittelt,
dann UEBER die Laeufe (analog zum bestehenden avg-Muster der anderen Stats).

Deckt außerdem ab, dass die schon vorher vorhandene Streuungs-Spalte
(centroid_dev_mm_std_avg) weiterhin plausibel befuellt wird (Task-Vorgabe:
"Werte plausibel: std > 0, boundary_iou_avg im Bereich [0, 1]").
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Validierung import aggregate_yang as ay

REC = "TEST_REC"


def _write_perframe_csv(path: Path, boundary_iou_values: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_nr", "x_center", "y_center", "a", "b", "angle_deg",
                    "inference_ms", "boundary_iou", "single_contour"])
        for i, v in enumerate(boundary_iou_values):
            w.writerow([i, "1.0", "1.0", "1.0", "1.0", "0.0", "1.0",
                        f"{v:.4f}", "True"])


def _summary_row(run_index: int) -> dict:
    return {
        "recording": REC, "eval_split": "K1_source", "run_index": str(run_index),
        "n_frames": "3", "accuracy": "0.99", "precision": "0.98", "recall": "0.97",
        "f1": "0.975", "iou": "0.95",
        "centroid_dev_mean_px": "1.0", "centroid_dev_std_px": "0.1",
        "centroid_dev_mean_mm": "0.02", "centroid_dev_std_mm": "0.002",
        "inference_ms_mean": "10.0", "pixel_to_mm": "0.02",
    }


def test_boundary_iou_avg_column_present_and_plausible(tmp_path, monkeypatch):
    monkeypatch.setattr(ay, "MASK_DIR", tmp_path)
    monkeypatch.setattr(ay, "ALL_RECORDINGS", [REC])

    per_run_boundary_ious = [[0.90, 0.80, 0.85], [0.70, 0.75, 0.72], [0.95, 0.93, 0.94]]
    for run_idx, vals in enumerate(per_run_boundary_ious, start=1):
        _write_perframe_csv(tmp_path / REC / f"yang_eval_run{run_idx}_perframe.csv", vals)

    all_rows = [[_summary_row(k)] for k in (1, 2, 3)]

    assert "boundary_iou_avg" in ay._agg_cols()

    agg = ay.aggregate(all_rows, method="sup")
    assert len(agg) == 1
    row = agg[0]

    biou = float(row["boundary_iou_avg"])
    assert 0.0 <= biou <= 1.0

    # bestehende Streuungs-Spalte bleibt plausibel (Task-Vorgabe: std > 0)
    std_avg = float(row["centroid_dev_mm_std_avg"])
    assert std_avg > 0.0


def test_boundary_iou_avg_missing_perframe_csv_yields_nan(tmp_path, monkeypatch):
    """Aeltere Laeufe (vor DD#70) ohne per-Frame-CSV/boundary_iou-Spalte ->
    'nan' statt Fehler (Rueckwaertskompatibilitaet)."""
    monkeypatch.setattr(ay, "MASK_DIR", tmp_path)
    monkeypatch.setattr(ay, "ALL_RECORDINGS", [REC])

    all_rows = [[_summary_row(1)]]
    agg = ay.aggregate(all_rows, method="sup")

    assert agg[0]["boundary_iou_avg"] == "nan"
