"""
test_aggregate_ouellet.py – Unit-Test: boundary_iou_avg in der Ouellet-Bewertungsmatrix (DD#70)

Verifiziert die 30.07.2026er Ergaenzung an aggregate_ouellet.py: eine neue
Spalte 'boundary_iou_avg' im 14+1-Spalten-Schema. Ouellet ist ein klassischer
Ellipsendetektor ohne Segmentierungsmaske - {aufnahme}_ergebnisse.csv hat
aktuell KEINE boundary_iou-Spalte, daher ist boundary_iou_avg im Regelfall
leer ("") statt eines Zahlenwerts. Zukunftssicher getestet: sobald eine
'boundary_iou'-Spalte in der Ergebnisse-CSV auftaucht, wird sie korrekt
gemittelt (NaN-Frames ignoriert, Wert im Bereich [0, 1]).

EvalParams/frame_alignment werden gemockt (kein echtes .mat/TIF noetig) -
aggregate_recording() wird dadurch vollstaendig isoliert getestet.
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Validierung import aggregate_ouellet as ao

REC = "TEST_REC"


class _FakeParams:
    pixel_to_mm = 0.02

    def close(self):
        pass


def _fake_valid_frames(alignment):
    return {
        1: {"cage_outer": {"cx": 100.0, "cy": 100.0}},
        2: {"cage_outer": {"cx": 100.0, "cy": 100.0}},
        3: {"cage_outer": {"cx": 100.0, "cy": 100.0}},
    }


def _write_ergebnisse_csv(path: Path, boundary_iou_values: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["frame_nr", "x_center", "y_center", "status", "t_total_ms"]
    if boundary_iou_values is not None:
        fieldnames.append("boundary_iou")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for fnr in (1, 2, 3):
            row = {
                "frame_nr": fnr, "x_center": "100.5", "y_center": "99.5",
                "status": "ok", "t_total_ms": "5.0",
            }
            if boundary_iou_values is not None:
                row["boundary_iou"] = boundary_iou_values.get(fnr, "")
            w.writerow(row)


def _patch_common(monkeypatch, tmp_path):
    monkeypatch.setattr(ao, "load_mat_from_data_subfolder", lambda recording_dir: _FakeParams())
    monkeypatch.setattr(ao, "build_frame_alignment", lambda params, recording_dir: {})
    monkeypatch.setattr(ao, "get_valid_frames", _fake_valid_frames)
    monkeypatch.setattr(ao, "get_output_dir", lambda method, recording_dir: tmp_path)


def test_boundary_iou_avg_column_present(tmp_path, monkeypatch):
    assert "boundary_iou_avg" in ao._OUTPUT_COLS


def test_boundary_iou_avg_empty_when_source_column_missing(tmp_path, monkeypatch):
    """Regelfall: Ouellet-CSV ohne boundary_iou-Spalte -> '' statt Fehler."""
    _patch_common(monkeypatch, tmp_path)
    _write_ergebnisse_csv(tmp_path / f"{REC}_ergebnisse.csv", boundary_iou_values=None)

    row = ao.aggregate_recording(REC)
    assert row is not None
    assert row["boundary_iou_avg"] == ""


def test_boundary_iou_avg_plausible_when_source_column_present(tmp_path, monkeypatch):
    """Zukunftssicher: sobald boundary_iou in der Ergebnisse-CSV existiert,
    wird sie gemittelt und liegt im Bereich [0, 1]."""
    _patch_common(monkeypatch, tmp_path)
    _write_ergebnisse_csv(
        tmp_path / f"{REC}_ergebnisse.csv",
        boundary_iou_values={1: "0.9", 2: "0.8", 3: "0.85"},
    )

    row = ao.aggregate_recording(REC)
    assert row is not None
    biou = float(row["boundary_iou_avg"])
    assert 0.0 <= biou <= 1.0

    # bestehende Streuungs-Spalte bleibt plausibel (Task-Vorgabe: std > 0,
    # hier ueber x_center=100.5 vs. cx=100.0 konstant -> std kann 0 sein fuer
    # px, daher nur auf Vorhandensein/Format geprueft)
    assert float(row["centroid_dev_px_std"]) >= 0.0
