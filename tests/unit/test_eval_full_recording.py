"""
test_eval_full_recording.py – Unit-Test: Full-Recording Eval-Modus (Orbit-Daten)

Verifiziert eval_full_recording.py (30.07.2026):
    1. _get_all_valid_frames() liest ALLE flag=='OK'-Frames aus metadata.csv
       (kein Split) - Frameanzahl muss mit dem flag=='OK'-Count uebereinstimmen.
    2. _full_output_csv_path() erzeugt einen Dateinamen, der auf '_full.csv'
       endet (DD#35-Konvention + Pflicht-Suffix, Kontaminationsschutz fuer
       eine etwaige Aggregation).
    3. InferenceDataset (mittelpunkt_csv.py) waehlt bei eval_frame_set=
       _get_all_valid_frames(...) exakt die validen Frames aus - keine
       echte Modell-Inferenz noetig, um das zu pruefen.
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kaefigdynamik.inference.eval_full_recording import (
    _get_all_valid_frames,
    _full_output_csv_path,
)
from kaefigdynamik.inference.mittelpunkt_csv import InferenceDataset


def _write_metadata_csv(path: Path, flags: dict) -> None:
    """flags: dict[frame_nr, flag_value]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "filename", "frame_nr", "cx_inner", "cy_inner", "a_inner", "b_inner",
        "alpha_inner", "cx_outer", "cy_outer", "a_outer", "b_outer",
        "alpha_outer", "flag", "problem",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for fnr, flag in flags.items():
            w.writerow({
                "filename": f"Y Camera-{fnr:06d}.tif", "frame_nr": fnr,
                "cx_inner": "1.0", "cy_inner": "1.0", "a_inner": "1.0",
                "b_inner": "1.0", "alpha_inner": "0.0",
                "cx_outer": "1.0", "cy_outer": "1.0", "a_outer": "1.0",
                "b_outer": "1.0", "alpha_outer": "0.0",
                "flag": flag, "problem": "",
            })


def test_get_all_valid_frames_returns_only_ok_flagged(tmp_path):
    flags = {1: "OK", 2: "OK", 3: "BAD_MASK", 4: "OK", -5: "EMPTY_MASK"}
    _write_metadata_csv(tmp_path / "metadata.csv", flags)

    valid = _get_all_valid_frames(tmp_path)

    assert valid == {1, 2, 4}
    n_ok_in_metadata = sum(1 for v in flags.values() if v == "OK")
    assert len(valid) == n_ok_in_metadata


def test_get_all_valid_frames_missing_metadata_raises(tmp_path):
    try:
        _get_all_valid_frames(tmp_path)
        assert False, "sollte FileNotFoundError werfen"
    except FileNotFoundError:
        pass


def test_full_output_csv_path_ends_with_full_suffix(tmp_path):
    path = _full_output_csv_path(tmp_path, "GMNL_127N_6-5k_noAir_001_OK", "apmt", 1)

    assert path.name == "GMNL_127N_6-5k_noAir_001_OK_apmt_run_1_full.csv"
    assert path.stem.endswith("_full")


def test_inference_dataset_frame_count_matches_valid_frames(tmp_path):
    """Ohne echte Modell-Inferenz: InferenceDataset mit eval_frame_set=
    _get_all_valid_frames(...) muss GENAU so viele Samples liefern wie es
    flag=='OK'-Eintraege in metadata.csv gibt (Task-Testkriterium)."""
    flags = {1: "OK", 2: "OK", 3: "BAD_MASK", 4: "OK"}
    _write_metadata_csv(tmp_path / "metadata.csv", flags)

    tif_dir = tmp_path / "tif"
    tif_dir.mkdir()
    dummy_img = np.zeros((32, 32, 3), dtype=np.uint8)
    for fnr in flags:
        # Kein Bindestrich vor der Ziffernfolge -> positiver frame_nr beim
        # Parsen (_parse_frame_nr-Konvention: 'Y Camera000001.tif' -> 1,
        # 'Y Camera-000001.tif' waere -1).
        cv2.imwrite(str(tif_dir / f"Y Camera{fnr:06d}.tif"), dummy_img)

    valid = _get_all_valid_frames(tmp_path)
    dataset = InferenceDataset(tif_dir, image_size=32, eval_frame_set=valid)

    assert len(dataset) == len(valid) == 3
