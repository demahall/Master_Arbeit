"""Unit-Tests für scripts/apply/predict_centroids.py (U5).

Prüft die Dateinamens-Konvention-Prüfung (_check_filenames, DD#15): bricht
mit einer deutschen Fehlermeldung ab, statt Dateien still zu überspringen
oder mit einer unklaren Exception abzustürzen (siehe InferenceDataset/
_parse_frame_nr).
"""
import pytest

from scripts.apply.predict_centroids import _check_filenames


def _touch(path, name):
    (path / name).write_bytes(b"")


def test_check_filenames_passes_for_valid_convention(tmp_path):
    _touch(tmp_path, "Y Camera-000001.tif")
    _touch(tmp_path, "Y Camera000002.tif")
    _check_filenames(tmp_path)  # darf nicht werfen


def test_check_filenames_raises_for_bad_name(tmp_path):
    _touch(tmp_path, "Y Camera-000001.tif")
    _touch(tmp_path, "frame_abc.tif")

    with pytest.raises(ValueError) as exc_info:
        _check_filenames(tmp_path)

    message = str(exc_info.value)
    assert "frame_abc.tif" in message
    assert "Y Camera-000001.tif" not in message  # nur die fehlerhafte Datei wird genannt


def test_check_filenames_raises_for_empty_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        _check_filenames(tmp_path)
