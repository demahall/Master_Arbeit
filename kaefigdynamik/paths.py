"""Zentrale Pfadverwaltung – einzige Quelle für alle Projekt- und Aufnahmepfade.

Definiert BASE_DIR/BASE_TIF_DIR/MASK_DIR/OUELLET_DIR sowie die registry-
basierte flache Aufnahme-Konvention (aufnahmen_registry.csv, kurz_id A-O,
get_aufnahme()) für den Mixed-Ansatz. Die aeltere RECORDINGS/
RECORDING_LETTERS-Struktur (Buchstaben A-G, Yang-Reproduktion/APMT-
Transfer-Tasks) wurde beim Repo-Umbau (U3) entfernt, nachdem ihr letzter
Konsument (mittelpunkt_csv.py/eval_full_recording.py) geloescht wurde.

Seit dem Repo-Umbau (U4) kommt BASE_DIR (und alles davon Abgeleitete) aus
config/paths.yaml statt fest im Code zu stehen (siehe config/
paths.example.yaml) - lazy: weder `import kaefigdynamik.paths` noch der
Anwendungspfad (kaefigdynamik.inference, U5: predict_centroids.py) brauchen
dafür eine vorhandene paths.yaml. Nur wer tatsächlich BASE_TIF_DIR/MASK_DIR/
etc. anfordert (Trainingspfad: Registry, .mat, Maskengenerierung, Split-
Erzeugung), bekommt bei fehlender/unvollständiger Konfiguration eine klare
deutsche Fehlermeldung.

Wird von praktisch allen trainingsbezogenen Modulen des Projekts importiert,
u.a. kaefigdynamik.data.registry, kaefigdynamik.data.split,
kaefigdynamik.data.crop, kaefigdynamik.data.dataset, scripts/train/make_split.py, scripts/train/train.py,
scripts/train/evaluate.py. kaefigdynamik/inference/* ist bewusst NICHT darunter
(braucht keine trainingsbezogenen Pfade, siehe oben).

Author: Danil Almahalli
Date: September 2026
"""
import csv
import os
from pathlib import Path
from typing import Optional

import yaml

# ── Projektverzeichnis ───────────────────────────────────────────────────────
# paths.py liegt seit U2 unter kaefigdynamik/ (ein Verzeichnis tiefer als vor
# dem Repo-Umbau) - PROJECT_DIR bleibt bewusst die Repo-Wurzel (.parent.parent),
# nicht kaefigdynamik/ selbst, da CHECK_POINT_PATH relativ zur Repo-Wurzel
# gedacht ist.
PROJECT_DIR = Path(__file__).resolve().parent.parent

# ── Konfiguration (config/paths.yaml, U4) ────────────────────────────────────
# BASE_DIR (und alles davon Abgeleitete: BASE_TIF_DIR/MASK_DIR/OUELLET_DIR/
# AUFNAHMEN_*) kommt aus config/paths.yaml statt fest im Code zu stehen -
# einziger Grund: auf Christianes Rechner liegen die Rohdaten woanders als
# D:/Masterthesis. Der Zugriff ist LAZY (siehe __getattr__ unten): weder
# `import kaefigdynamik.paths` noch der Anwendungspfad (predict_centroids,
# U5) brauchen dafuer eine vorhandene paths.yaml - nur wer tatsaechlich
# BASE_TIF_DIR/MASK_DIR/etc. anfordert (Trainingspfad: Registry, .mat,
# Maskengenerierung, Split-Erzeugung), bekommt bei fehlender/unvollstaendiger
# Konfiguration eine klare deutsche Fehlermeldung - erst bei Zugriff, nicht
# beim Import.
_CONFIG_CACHE: Optional[dict] = None


def _config_path() -> Path:
    """Pfad zur paths.yaml - per Umgebungsvariable KAEFIGDYNAMIK_CONFIG überschreibbar."""
    override = os.environ.get("KAEFIGDYNAMIK_CONFIG")
    if override:
        return Path(override)
    return PROJECT_DIR / "config" / "paths.yaml"


def _load_config() -> dict:
    """Lädt config/paths.yaml (gecacht, wird nur beim ersten Pfadzugriff gelesen).

    Returns
    -------
    config : dict
        Geparste paths.yaml (leeres dict wenn die Datei leer ist).

    Raises
    ------
    FileNotFoundError
        Mit deutscher Erklärung + Verweis auf paths.example.yaml, wenn die
        Datei fehlt.
    """
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None:
        return _CONFIG_CACHE

    cfg_path = _config_path()
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Konfigurationsdatei nicht gefunden: {cfg_path}\n\n"
            f"Bitte config/paths.example.yaml nach config/paths.yaml kopieren "
            f"und die Pfade an die lokale Umgebung anpassen. Alternativ die "
            f"Umgebungsvariable KAEFIGDYNAMIK_CONFIG auf eine andere Datei "
            f"setzen."
        )
    with open(cfg_path, encoding="utf-8") as f:
        _CONFIG_CACHE = yaml.safe_load(f) or {}
    return _CONFIG_CACHE


def _require(key: str) -> str:
    """Liest einen Pflicht-Schlüssel aus config/paths.yaml.

    Parameters
    ----------
    key : str
        Erwarteter Schlüssel in paths.yaml.

    Returns
    -------
    value : str

    Raises
    ------
    FileNotFoundError
        Wenn paths.yaml fehlt (siehe _load_config()).
    KeyError
        Mit deutscher Erklärung, wenn der Schlüssel fehlt oder leer ist.
    """
    cfg = _load_config()
    value = cfg.get(key)
    if not value:
        raise KeyError(
            f"Schlüssel {key!r} fehlt oder ist leer in {_config_path()}. "
            f"Siehe config/paths.example.yaml für alle verfügbaren Schlüssel "
            f"und ihre Bedeutung. Dieser Schlüssel wird nur für den "
            f"Trainingspfad (Registry/.mat/Masken/Splits) benötigt, nicht "
            f"für predict_centroids.py."
        )
    return value


def _base_dir() -> Path:
    """Wurzelverzeichnis der Rohdaten (paths.yaml-Schlüssel 'base_dir')."""
    return Path(_require("base_dir"))


def _base_tif_dir() -> Path:
    """Aufnahmen liegen flach direkt in Ausgewertete_Bilder/<ordner> (behoben
    30.07.2026: der vormalige Zwischenordner "GMNS_mit ZhouWerten" existiert
    nicht mehr - Aufnahme-Ordner + mat/ + aufnahmen_registry.csv liegen
    seither direkt unter Ausgewertete_Bilder/, identisch zu AUFNAHMEN_DIR).
    """
    return _base_dir() / "Ausgewertete_Bilder"


def _mask_dir() -> Path:
    """Masken + metadata.csv je Aufnahme."""
    return _base_dir() / "Output_Data" / "Yang_Algorithmus"


def _ouellet_dir() -> Path:
    """NPZ + CSV je Aufnahme (Ouellet-Algorithmus)."""
    return _base_dir() / "Output_Data" / "Ouellet_Algorithmus"


def _aufnahmen_dir() -> Path:
    """Seit dem BASE_TIF_DIR-Fix (30.07.2026) identisch zu BASE_TIF_DIR (beide
    zeigen auf dieselbe flache Ausgewertete_Bilder/-Ebene) - als Alias
    übernommen statt zweiten Literal-Pfad zu pflegen.
    """
    return _base_tif_dir()


def _aufnahmen_mat_dir() -> Path:
    return _aufnahmen_dir() / "mat"


def _aufnahmen_registry_csv() -> Path:
    return _aufnahmen_dir() / "aufnahmen_registry.csv"


# Öffentliche Namen -> lazy Accessor. __getattr__ (PEP 562) berechnet diese
# erst bei tatsächlichem Zugriff (`paths.BASE_TIF_DIR` bzw.
# `from kaefigdynamik.paths import BASE_TIF_DIR`) - Signaturen/Nutzung an
# allen Aufrufstellen bleiben dadurch unverändert.
_LAZY_PATH_ATTRS = {
    "BASE_DIR":               _base_dir,
    "BASE_TIF_DIR":           _base_tif_dir,
    "MASK_DIR":               _mask_dir,
    "OUELLET_DIR":            _ouellet_dir,
    "AUFNAHMEN_DIR":          _aufnahmen_dir,
    "AUFNAHMEN_MAT_DIR":      _aufnahmen_mat_dir,
    "AUFNAHMEN_REGISTRY_CSV": _aufnahmen_registry_csv,
}


def __getattr__(name: str):
    """PEP 562 Modul-Hook: berechnet BASE_DIR/BASE_TIF_DIR/etc. lazy.

    Wichtig: greift nur bei EXTERNEM Zugriff (`paths.X`, `from paths import
    X`) - Code INNERHALB dieser Datei muss die privaten _xxx()-Funktionen
    direkt aufrufen, da ein bloßer Namenszugriff (z.B. `AUFNAHMEN_DIR` ohne
    `paths.`-Präfix) innerhalb desselben Moduls diesen Hook nicht auslöst
    (Python löst das über das Modul-`globals()`-Dict auf, nicht über
    `getattr()`).
    """
    if name in _LAZY_PATH_ATTRS:
        return _LAZY_PATH_ATTRS[name]()
    raise AttributeError(f"Modul {__name__!r} hat kein Attribut {name!r}")


def load_aufnahmen_registry() -> dict[str, dict]:
    """Lädt aufnahmen_registry.csv als dict[kurz_id, row].

    Öffentliche SSOT-Schnittstelle auf die Registry (z.B. datensplit.py
    braucht alle Zeilen, nicht nur Einzel-Lookups wie get_aufnahme()).

    Returns
    -------
    registry : dict of str to dict
        kurz_id -> Registry-Zeile (alle Spalten als str, wie im CSV).

    Raises
    ------
    FileNotFoundError
        Wenn aufnahmen_registry.csv nicht existiert.
    """
    registry_csv = _aufnahmen_registry_csv()
    if not registry_csv.exists():
        raise FileNotFoundError(
            f"{registry_csv} nicht gefunden. "
            f"Zuerst build_registry.py (T11) ausfuehren."
        )
    with open(registry_csv, encoding="utf-8") as f:
        return {row["kurz_id"]: row for row in csv.DictReader(f)}


def get_aufnahme(kurz_id: str) -> tuple[Path, Path]:
    """Registry-basierter Pfad-Resolver für die flache Aufnahme-Konvention.

    Ersetzt für neuen Mixed-Ansatz-Code die alte find_mat_file()/
    load_mat_from_data_subfolder()-Logik (DEPRECATED, siehe dort).

    Parameters
    ----------
    kurz_id : str
        Kurz-ID (A-O, siehe aufnahmen_registry.csv), case-insensitiv.

    Returns
    -------
    frames_dir : Path
        Aufnahme-Ordner, enthält *.tif direkt (kein Evaluation/Data-
        Unterordner mehr vorausgesetzt).
    mat_path : Path
        mat/{aufnahme_name}.mat (Spalte mat_pfad der Registry).

    Raises
    ------
    KeyError
        Wenn kurz_id nicht in der Registry vorkommt.
    FileNotFoundError
        Wenn frames_dir oder mat_path nicht (mehr) existieren.
    """
    registry = load_aufnahmen_registry()
    kurz_id = kurz_id.upper()
    if kurz_id not in registry:
        raise KeyError(f"Unbekannter kurz_id: {kurz_id!r}. Bekannt: {sorted(registry)}")

    row = registry[kurz_id]
    frames_dir = _aufnahmen_dir() / row["original_ordner"]
    mat_path = Path(row["mat_pfad"])

    if not frames_dir.exists():
        raise FileNotFoundError(f"frames_dir nicht gefunden: {frames_dir}")
    if not mat_path.exists():
        raise FileNotFoundError(f"mat_path nicht gefunden: {mat_path}")

    return frames_dir, mat_path


def list_tif_frames(frames_dir: Path) -> list[Path]:
    """Listet *.tif-Dateien direkt in frames_dir (flache Konvention).

    Filtert strikt auf Dateien mit Endung .tif (case-insensitiv); Ordner
    (z.B. Rest-Unterordner wie Evaluation/) und andere Dateitypen werden
    ohne Fehler ignoriert.

    Parameters
    ----------
    frames_dir : Path
        Aufnahme-Ordner (siehe get_aufnahme()).

    Returns
    -------
    files : list of Path
        .tif-Dateien, alphabetisch nach Dateiname sortiert.
    """
    return sorted(
        (p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() == ".tif"),
        key=lambda p: p.name,
    )


def find_mat_file(recording_dir: Path) -> Optional[Path]:
    """Sucht *.mat in <recording_dir>/Evaluation/Data/.

    .. deprecated::
        Setzt die alte Aufnahme_Ordner/Evaluation/Data/-Struktur voraus, die
        nicht mehr für alle Aufnahmen existiert. Für neuen Code die flache
        Konvention via get_aufnahme(kurz_id) verwenden. Bleibt für ihren
        einzigen verbleibenden Konsumenten load_mat_from_data_subfolder()
        (intern aufgerufen von evaluate.py::evaluate_recording_cross_domain(),
        derzeit ohne aktive Aufrufer) unverändert erhalten.

    Parameters
    ----------
    recording_dir : Path
        Aufnahme-Ordner (A-G-Konvention, mit Evaluation/Data-Unterordner).

    Returns
    -------
    mat_path : Path or None
        Erste gefundene .mat-Datei, oder None wenn keine gefunden wurde.
    """
    eval_data = recording_dir / "Evaluation" / "Data"
    if not eval_data.exists():
        print(f"  [WARN] Kein Evaluation/Data-Ordner unter {recording_dir.name}/")
        return None
    mat_files = list(eval_data.glob("*.mat"))
    if not mat_files:
        print(f"  [WARN] Keine *.mat in {eval_data}")
        return None
    if len(mat_files) > 1:
        print(f"  [INFO] {len(mat_files)} .mat-Dateien gefunden, nehme {mat_files[0].name}")
    return mat_files[0]


def load_mat_from_data_subfolder(recording_dir: Path) -> "EvalParams":
    """Lädt EvalParams aus <recording_dir>/Evaluation/Data/*.mat.

    .. deprecated::
        Siehe find_mat_file() - setzt die alte Evaluation/Data-Struktur
        voraus. Für neuen Code get_aufnahme(kurz_id) +
        EvalParams.from_mat(mat_path) verwenden.

    Parameters
    ----------
    recording_dir : Path
        Aufnahme-Ordner (A-G-Konvention, mit Evaluation/Data-Unterordner).

    Returns
    -------
    params : EvalParams

    Raises
    ------
    FileNotFoundError
        Wenn keine .mat-Datei gefunden wurde.
    """
    from kaefigdynamik.io.eval_params import EvalParams
    mat_path = find_mat_file(recording_dir)
    if mat_path is None:
        raise FileNotFoundError(
            f"Keine .mat-Datei in {recording_dir / 'Evaluation' / 'Data'}"
        )
    return EvalParams.from_mat(mat_path)


# ── Legacy Fallback-Default ───────────────────────────────────────────────────
# Zeigt seit dem Legacy-Cleanup (Sept. 2026) auf keinen existierenden Ordner
# mehr (unveraendert vom Vor-Umbau-Zustand) - echte Checkpoints liegen unter
# kaefigdynamik/experiments/. Nur als CLI-Default-Fallback in
# visualisierung.py referenziert, wird in der Praxis immer
# per --checkpoint explizit ueberschrieben.
CHECK_POINT_PATH = PROJECT_DIR / "kaefigdynamik" / "checkpoints" / "best_model.pt"


def get_recording_dir() -> Path:
    """Öffnet einen Ordner-Auswahldialog und gibt den gewählten Aufnahme-Ordner zurück.

    Startet im BASE_TIF_DIR (sofern konfiguriert und vorhanden) - fehlt
    config/paths.yaml oder der Schlüssel 'base_dir' (Anwendungspfad ohne
    Trainings-Konfiguration), öffnet sich der Dialog ohne Start-Ordner
    (tkinter-Default) statt abzubrechen.

    Returns
    -------
    recording_dir : Path
        Vom Nutzer gewählter Ordner.

    Raises
    ------
    SystemExit
        Wenn kein Ordner gewählt wurde.
    """
    import tkinter as tk
    from tkinter import filedialog

    try:
        base_tif_dir = _base_tif_dir()
        initial_dir = str(base_tif_dir) if base_tif_dir.exists() else str(_base_dir())
    except (FileNotFoundError, KeyError):
        initial_dir = None

    root = tk.Tk()
    root.withdraw()
    root.lift()
    root.attributes("-topmost", True)

    askdir_kwargs = {
        "title": "Aufnahme-Ordner auswählen (enthält .tif-Dateien)",
        "mustexist": True,
    }
    if initial_dir is not None:
        askdir_kwargs["initialdir"] = initial_dir
    folder = filedialog.askdirectory(**askdir_kwargs)
    root.destroy()

    if not folder:
        raise SystemExit("Kein Ordner ausgewählt. Abbruch.")
    return Path(folder)


def get_output_dir(method: str, recording_dir: Path) -> Path:
    """Gibt das Ausgabeverzeichnis für eine Methode und eine Aufnahme zurück.

    Yang    → MASK_DIR / recording_dir.name
    Ouellet → OUELLET_DIR / 'Output_' + recording_dir.name

    Parameters
    ----------
    method : str
        'yang' oder 'ouellet' (case-insensitiv).
    recording_dir : Path
        Pfad zum Aufnahme-Ordner (z.B. BASE_TIF_DIR / 'FAG_M_...').

    Returns
    -------
    output_dir : Path

    Raises
    ------
    ValueError
        Wenn method weder 'yang' noch 'ouellet' ist.
    """
    m = method.lower()
    if m == "yang":
        return _mask_dir() / recording_dir.name
    if m == "ouellet":
        return _ouellet_dir() / f"Output_{recording_dir.name}"
    raise ValueError(f"Unbekannte Methode: {method!r}. Erwartet 'yang' oder 'ouellet'.")


