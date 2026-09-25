"""Unit-Tests für kaefigdynamik/paths.py (U4: YAML-Konfiguration, lazy).

Prüft:
    1. Fehlende paths.yaml -> verständliche deutsche Fehlermeldung (Verweis
       auf paths.example.yaml) - aber erst BEIM ZUGRIFF auf eine
       trainingsbezogene Konstante, nicht beim Import von
       kaefigdynamik.paths selbst.
    2. paths.yaml ohne 'base_dir' (Anwendungspfad, keine Trainings-
       Schlüssel) -> Import von kaefigdynamik.inference funktioniert
       weiterhin unverändert.
    3. paths.yaml vorhanden, aber ohne 'base_dir' -> ebenfalls klare
       Fehlermeldung erst bei Zugriff (nicht Datei fehlt, sondern Schlüssel).
"""
import importlib
import sys

import pytest

import kaefigdynamik.paths as paths_module


@pytest.fixture(autouse=True)
def _reset_config_cache():
    """Setzt den gecachten Config-Zustand vor/nach jedem Test zurück."""
    paths_module._CONFIG_CACHE = None
    yield
    paths_module._CONFIG_CACHE = None


def test_missing_yaml_raises_clear_error_on_access(tmp_path, monkeypatch):
    """Fehlende paths.yaml -> FileNotFoundError mit Verweis auf paths.example.yaml."""
    missing = tmp_path / "does_not_exist.yaml"
    monkeypatch.setenv("KAEFIGDYNAMIK_CONFIG", str(missing))

    with pytest.raises(FileNotFoundError) as exc_info:
        _ = paths_module.BASE_TIF_DIR

    message = str(exc_info.value)
    assert "paths.example.yaml" in message
    assert str(missing) in message


def test_import_paths_succeeds_without_yaml(tmp_path, monkeypatch):
    """`import kaefigdynamik.paths` darf nicht scheitern, auch wenn keine
    paths.yaml existiert - erst der Zugriff auf eine trainingsbezogene
    Konstante löst den Fehler aus (siehe test oben)."""
    missing = tmp_path / "does_not_exist.yaml"
    monkeypatch.setenv("KAEFIGDYNAMIK_CONFIG", str(missing))

    sys.modules.pop("kaefigdynamik.paths", None)
    reimported = importlib.import_module("kaefigdynamik.paths")
    assert reimported.PROJECT_DIR.exists()
    assert reimported.CHECK_POINT_PATH is not None


def test_application_only_yaml_allows_inference_import(tmp_path, monkeypatch):
    """Eine paths.yaml ohne 'base_dir' (nur Anwendungs-Schlüssel, hier leer)
    darf den Import von kaefigdynamik.inference nicht verhindern."""
    app_only_yaml = tmp_path / "paths.yaml"
    app_only_yaml.write_text("# keine Trainings-Schluessel noetig\n", encoding="utf-8")
    monkeypatch.setenv("KAEFIGDYNAMIK_CONFIG", str(app_only_yaml))

    for mod_name in list(sys.modules):
        if mod_name.startswith("kaefigdynamik.inference") or mod_name == "kaefigdynamik.paths":
            del sys.modules[mod_name]

    importlib.import_module("kaefigdynamik.inference.model_loading")
    importlib.import_module("kaefigdynamik.inference.dataset")
    importlib.import_module("kaefigdynamik.inference.predict")


def test_missing_base_dir_key_raises_clear_error(tmp_path, monkeypatch):
    """paths.yaml existiert, aber ohne 'base_dir' -> klare Fehlermeldung bei
    Zugriff auf eine trainingsbezogene Konstante (Datei ist da, Schlüssel fehlt)."""
    app_only_yaml = tmp_path / "paths.yaml"
    app_only_yaml.write_text("some_other_key: 'value'\n", encoding="utf-8")
    monkeypatch.setenv("KAEFIGDYNAMIK_CONFIG", str(app_only_yaml))

    with pytest.raises(KeyError) as exc_info:
        _ = paths_module.MASK_DIR

    message = str(exc_info.value)
    assert "base_dir" in message
    assert "paths.example.yaml" in message


def test_config_path_env_override(tmp_path, monkeypatch):
    """KAEFIGDYNAMIK_CONFIG überschreibt den Standardpfad config/paths.yaml."""
    custom = tmp_path / "custom_paths.yaml"
    custom.write_text(f'base_dir: "{tmp_path.as_posix()}"\n', encoding="utf-8")
    monkeypatch.setenv("KAEFIGDYNAMIK_CONFIG", str(custom))

    assert paths_module._config_path() == custom
    assert paths_module.BASE_TIF_DIR == tmp_path / "Ausgewertete_Bilder"


def test_default_config_path_without_env(monkeypatch):
    """Ohne KAEFIGDYNAMIK_CONFIG wird config/paths.yaml relativ zur Repo-Wurzel erwartet."""
    monkeypatch.delenv("KAEFIGDYNAMIK_CONFIG", raising=False)
    expected = paths_module.PROJECT_DIR / "config" / "paths.yaml"
    assert paths_module._config_path() == expected
