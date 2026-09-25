"""
test_run_apmt_eval.py – Unit-Test: Boundary IoU + --recording-Filter (T19, DD#75)

Deckt die drei Testkriterien aus CLAUDE.md-Task T19 ab:
    (a) eval_recording_mixed() liefert Boundary-IoU-Werte, die mit einem
        manuellen boundary_iou()-Aufruf auf denselben Masken übereinstimmen.
    (b) --recording (main()) wertet exakt die angegebene(n) kurz_id(s) aus;
        eine unbekannte kurz_id bricht mit Fehlermeldung ab.
    (c) Der Schema-Guard von append_summary_row() wird bereits in
        Yang_Algorithmus/tests/test_evaluate_summary_schema.py abgedeckt.

Für (a) werden die I/O-lastigen Abhängigkeiten von eval_recording_mixed()
(Checkpoint-Laden, TIF-Inferenz-Dataset, Holland-.mat-Laden) gemockt - nur
_gt_mask_512() (echte Holland-Ellipse -> Ringmaske) und boundary_iou()
(DD#70) selbst laufen unverändert/echt, damit der Vergleich mit einem
manuellen Aufruf aussagekräftig ist.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_apmt_eval as rae
from Yang_Algorithmus.pipeline.evaluate import boundary_iou
from Yang_Algorithmus.pipeline.mask_generator import EllipseFit, HollandResult
from mat_loader.eval_params import EvalParams


def _disc_mask(size: int, center: tuple, radius: float) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    return (((xx - center[0]) ** 2 + (yy - center[1]) ** 2) <= radius ** 2).astype(np.float32)


class _FakeModel:
    """Ignoriert das Eingabebild, liefert eine feste Vorhersage-Scheibe je Sample."""

    def __init__(self, pred_disc_512: np.ndarray):
        self.pred_disc_512 = pred_disc_512  # [512, 512] float32 {0,1}

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        B = images.shape[0]
        fg = torch.from_numpy(np.tile(self.pred_disc_512, (B, 1, 1))).float()
        bg = 1.0 - fg
        return torch.stack([bg, fg], dim=1)  # [B, 2, 512, 512], DD#50-kompatibel (argmax)


class _FakeInferenceDataset(torch.utils.data.Dataset):
    """Ersetzt mittelpunkt_csv.InferenceDataset - keine echten TIF-Dateien noetig."""

    def __init__(self, frames_dir, image_size=512, crop_config=None, eval_frame_set=None):
        self.image_size = image_size
        self.fnrs = sorted(eval_frame_set)

    def __len__(self):
        return len(self.fnrs)

    def __getitem__(self, idx):
        fnr = self.fnrs[idx]
        return {
            "image": torch.zeros(3, self.image_size, self.image_size, dtype=torch.float32),
            "image_id": f"frame{fnr}.tif",
        }


class _FakeParams:
    pixel_to_mm = 0.02

    def close(self):
        pass


def _synthetic_holland(fnr: int) -> HollandResult:
    """Outer-Ellipse (1024-Space): Kreis r=200 bei (512,512). Kleine Innenellipse
    (Loch) - fuer die Aussenkontur/boundary_iou irrelevant."""
    return HollandResult(
        filename=f"frame{fnr}", frame_nr=fnr,
        inner_ellipse=EllipseFit(cx=512.0, cy=512.0, a=20.0, b=20.0, alpha=0.0),
        outer_ellipse=EllipseFit(cx=512.0, cy=512.0, a=200.0, b=200.0, alpha=0.0),
    )


@pytest.fixture
def _mocked_eval_env(monkeypatch, tmp_path):
    """Mockt alle I/O-lastigen Abhaengigkeiten von eval_recording_mixed()."""
    fnrs = [100, 101]
    holland_list = [_synthetic_holland(f) for f in fnrs]

    monkeypatch.setattr(rae.paths, "get_aufnahme", lambda kurz_id: (tmp_path, tmp_path / "fake.mat"))
    monkeypatch.setattr(rae.paths, "get_output_dir", lambda method, frames_dir: tmp_path / "out")
    monkeypatch.setattr(rae, "load_crop_for_recording", lambda frames_dir, out_dir: (None, "default"))
    monkeypatch.setattr(rae, "_load_holland_data", lambda frames_dir, mat_path: holland_list)
    monkeypatch.setattr(rae, "_filter_bad_frames", lambda holland: holland)  # alle "gut"
    monkeypatch.setattr(EvalParams, "from_mat", classmethod(lambda cls, path: _FakeParams()))
    monkeypatch.setattr(rae, "InferenceDataset", _FakeInferenceDataset)

    # Vorhersage-Scheibe (512-Space), leicht verschoben ggue. der GT-Scheibe
    # (GT: r=200@(512,512) in 1024-Space -> resized r=100@(256,256) in 512-Space)
    pred_disc = _disc_mask(512, center=(260, 256), radius=95)
    monkeypatch.setattr(rae, "_load_model_from_checkpoint",
                         lambda checkpoint_path, device: (_FakeModel(pred_disc), "Fake"))

    return {"fnrs": fnrs, "pred_disc": pred_disc}


def test_eval_recording_mixed_boundary_iou_matches_manual_call(_mocked_eval_env, tmp_path):
    env = _mocked_eval_env
    fnrs = env["fnrs"]
    out_dir = tmp_path / "eval_out"

    result = rae.eval_recording_mixed(
        kurz_id="A", test_frame_nrs=set(fnrs), checkpoint_path=Path("fake_ckpt.pt"),
        run_index=1, method="apmt", out_dir=out_dir,
        batch_size=8, num_workers=0, device=torch.device("cpu"),
    )

    assert "boundary_iou_avg" in result
    assert not np.isnan(result["boundary_iou_avg"])

    # single_contour_pct bleibt zusaetzlich als Aggregat in der Summary
    # (DD#76, unveraendert). Beide (identischen) Frames haben genau eine Kontur.
    assert "single_contour_pct" in result
    assert result["single_contour_pct"] == pytest.approx(100.0, abs=1e-6)

    # Manueller Referenzwert: dieselbe GT-Maske (_gt_mask_512, unveraendert/echt)
    # + dieselbe Vorhersage-Scheibe, direkt an boundary_iou() (DD#70) uebergeben.
    gt_mask = rae._gt_mask_512(_synthetic_holland(fnrs[0]), crop_config=None, image_size=512)
    expected_biou, expected_single = boundary_iou(
        env["pred_disc"].astype(np.uint8), gt_mask, d=1,
    )
    assert expected_single is True  # Vorhersage-Scheibe hat genau eine Kontur

    assert result["boundary_iou_avg"] == pytest.approx(expected_biou, abs=1e-4)

    # Per-Frame-CSV enthaelt denselben Wert fuer BEIDE (identischen) Frames.
    # Spalten a/b/angle_deg vorhanden; single_contour wieder per-Frame (Revision
    # der DD#76-Entscheidung, 23.08.2026) - beide Frames single_contour=True,
    # identisch zu expected_single oben.
    perframe_csv = out_dir / "A_apmt_run1_perframe.csv"
    assert perframe_csv.exists()
    with open(perframe_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for col in ("a", "b", "angle_deg", "single_contour"):
            assert col in reader.fieldnames
        rows = list(reader)
    assert len(rows) == len(fnrs)
    for row in rows:
        assert float(row["boundary_iou"]) == pytest.approx(expected_biou, abs=1e-4)
        assert float(row["a"]) > 0
        assert float(row["b"]) > 0
        assert row["single_contour"] == str(expected_single)


def test_recording_filter_evaluates_only_requested_kurz_id(_mocked_eval_env, tmp_path, monkeypatch):
    """--recording wertet exakt die angegebene kurz_id aus (Summary hat genau
    eine Zeile); mehrere kurz_ids im Manifest, nur eine angefordert."""
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    manifest = split_dir / "split_manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["original_pfad", "kurz_id", "rolle", "neuer_name", "seed", "strategie"])
        w.writerow(["x", "A", "test", "A_frame_100.tif", "42", "mixed"])
        w.writerow(["x", "A", "test", "A_frame_101.tif", "42", "mixed"])
        w.writerow(["x", "B", "test", "B_frame_200.tif", "42", "mixed"])

    monkeypatch.setattr(rae, "eval_recording_mixed", lambda **kwargs: {
        "recording": kwargs["kurz_id"], "n_frames": 1,
        "accuracy": 0.9, "precision": 0.9, "recall": 0.9, "f1": 0.9, "iou": 0.9,
        "centroid_dev_mean_px": 1.0, "centroid_dev_std_px": 0.1,
        "centroid_dev_mean_mm": 0.02, "centroid_dev_std_mm": 0.002,
        "inference_ms_mean": 5.0, "pixel_to_mm": 0.02, "boundary_iou_avg": 0.9,
    })

    rae.main([
        "--method", "apmt", "--checkpoint", str(tmp_path / "ckpt.pt"),
        "--split_dir", str(split_dir), "--run_index", "1", "--recording", "A",
    ])

    summary_csv = split_dir / "yang_eval_summary_apmt_run1.csv"
    with open(summary_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["recording"] == "A"


def test_recording_filter_unknown_kurz_id_raises(tmp_path):
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    manifest = split_dir / "split_manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["original_pfad", "kurz_id", "rolle", "neuer_name", "seed", "strategie"])
        w.writerow(["x", "A", "test", "A_frame_100.tif", "42", "mixed"])

    with pytest.raises(ValueError, match="Unbekannte kurz_id"):
        rae.main([
            "--method", "apmt", "--checkpoint", str(tmp_path / "ckpt.pt"),
            "--split_dir", str(split_dir), "--run_index", "1", "--recording", "ZZZ",
        ])
