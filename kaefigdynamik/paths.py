"""Zentrale Pfadverwaltung – einzige Quelle für alle Projekt- und Aufnahmepfade.

Definiert BASE_DIR/BASE_TIF_DIR/MASK_DIR/OUELLET_DIR sowie zwei parallele
Aufnahme-Konventionen: die ältere RECORDINGS/RECORDING_LETTERS-Struktur
(Buchstaben A-G, Yang-Reproduktion/APMT-Transfer-Tasks) und die neuere,
registry-basierte flache Konvention (aufnahmen_registry.csv, kurz_id A-O,
get_aufnahme()) für den Mixed-Ansatz.

Wird von praktisch allen Modulen des Projekts importiert, u.a.
kaefigdynamik.data.registry, run_mixed_apmt.py, run_apmt_eval.py sowie
kaefigdynamik/data/*, kaefigdynamik/training/*, kaefigdynamik/inference/*,
kaefigdynamik/evaluation/*, kaefigdynamik/visualization/* und diagnostics/*.

Author: Danil Almahalli
Date: September 2026
"""
import csv
from pathlib import Path
from typing import Optional

# ── Projektverzeichnis ───────────────────────────────────────────────────────
# paths.py liegt seit U2 unter kaefigdynamik/ (ein Verzeichnis tiefer als vor
# dem Repo-Umbau) - PROJECT_DIR bleibt bewusst die Repo-Wurzel (.parent.parent),
# nicht kaefigdynamik/ selbst, da CHECK_POINT_PATH relativ zur Repo-Wurzel
# gedacht ist.
PROJECT_DIR = Path(__file__).resolve().parent.parent

# ── Rohdaten ─────────────────────────────────────────────────────────────────
BASE_DIR     = Path("D:/Masterthesis")
# Aufnahmen liegen flach direkt in Ausgewertete_Bilder/<ordner> (behoben
# 30.07.2026: der vormalige Zwischenordner "GMNS_mit ZhouWerten" existiert
# nicht mehr - Aufnahme-Ordner + mat/ + aufnahmen_registry.csv liegen seither
# direkt unter Ausgewertete_Bilder/, identisch zu AUFNAHMEN_DIR unten).
# RECORDINGS[x]['path'] (A-G, Evaluation/Data-Struktur pro Ordner unveraendert
# vorhanden) und jeder --mode apmt --source/--target-Aufruf sind davon
# betroffen und funktionieren mit diesem Fix wieder; .name-only-Nutzung
# (z.B. get_output_dir()) war nie betroffen.
BASE_TIF_DIR = BASE_DIR / "Ausgewertete_Bilder"

# ── Ausgabe ───────────────────────────────────────────────────────────────────
MASK_DIR    = BASE_DIR / "Output_Data" / "Yang_Algorithmus"    # Masken + metadata.csv je Aufnahme
OUELLET_DIR = BASE_DIR / "Output_Data" / "Ouellet_Algorithmus" # NPZ + CSV je Aufnahme

# ── Mixed-Ansatz: flache Aufnahme-Konvention ─────────────────────────────────
# tif direkt im Aufnahme-Ordner, mat unter mat/{aufnahme_name}.mat.
# aufnahmen_registry.csv (befuellt von build_registry.py/validate_mat.py) ist
# die SSOT fuer alle 15 Aufnahmen (kurz_id A-O) unter dieser Konvention -
# unabhaengig von RECORDING_LETTERS/RECORDINGS (A-G, Yang-Reproduktion/
# APMT-Transfer-Tasks). RECORDING_LETTERS bleibt bewusst unveraendert bei A-G:
# eine Erweiterung wuerde ALL_RECORDINGS sofort vergroessern und
# confirm_crop_all.py beim naechsten Lauf auf unvorbereitete Aufnahmen
# treffen lassen. get_aufnahme()
# ist der Registry-basierte Pfad-Resolver fuer neuen Mixed-Ansatz-Code
# (datensplit.py etc.); BASE_TIF_DIR/RECORDINGS bleiben fuer den bestehenden
# Yang-Reproduktions-Pfad unangetastet.
# AUFNAHMEN_DIR ist seit dem BASE_TIF_DIR-Fix (30.07.2026) identisch zu
# BASE_TIF_DIR (beide zeigen auf dieselbe flache Ausgewertete_Bilder/-Ebene) -
# als Alias uebernommen statt zweiten Literal-Pfad zu pflegen.
AUFNAHMEN_DIR          = BASE_TIF_DIR
AUFNAHMEN_MAT_DIR      = AUFNAHMEN_DIR / "mat"
AUFNAHMEN_REGISTRY_CSV = AUFNAHMEN_DIR / "aufnahmen_registry.csv"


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
    if not AUFNAHMEN_REGISTRY_CSV.exists():
        raise FileNotFoundError(
            f"{AUFNAHMEN_REGISTRY_CSV} nicht gefunden. "
            f"Zuerst build_registry.py (T11) ausfuehren."
        )
    with open(AUFNAHMEN_REGISTRY_CSV, encoding="utf-8") as f:
        return {row["kurz_id"]: row for row in csv.DictReader(f)}


def get_aufnahme(kurz_id: str) -> tuple[Path, Path]:
    """Registry-basierter Pfad-Resolver für die flache Aufnahme-Konvention.

    Ersetzt für neuen Mixed-Ansatz-Code die alte find_mat_file()/
    load_mat_from_data_subfolder()-Logik (DEPRECATED, siehe dort) - keine
    Rückwirkung auf RECORDINGS/RECORDING_LETTERS (A-G).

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
    frames_dir = AUFNAHMEN_DIR / row["original_ordner"]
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
        Konvention via get_aufnahme(kurz_id) verwenden. Bleibt für die
        bestehende RECORDINGS-Konstruktion (A-G) und ihren einzigen
        verbleibenden Konsumenten load_mat_from_data_subfolder() (intern
        aufgerufen von evaluate.py::evaluate_recording_cross_domain())
        unverändert erhalten.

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


def _recording_class(name: str) -> str:
    """Leitet Führungsspiel-Klasse (S/L) aus dem GMNS/GMNL-Präfix des Aufnahmenamens ab.

    Parameters
    ----------
    name : str
        Voller Aufnahmename (z.B. 'GMNL_127N_6-5k_noAir_001_OK').

    Returns
    -------
    klasse : str
        'S' oder 'L'.

    Raises
    ------
    ValueError
        Wenn der Name mit keinem der beiden Präfixe beginnt.
    """
    if name.startswith("GMNS"):
        return "S"
    if name.startswith("GMNL"):
        return "L"
    raise ValueError(f"Kann Klasse (S/L) nicht aus Namen ableiten: {name!r}")


# ── Aufnahme-Konventionen (SSOT, aus aufnahmen_registry.csv abgeleitet) ──────
# Vollständige Ordnernamen (inkl. _001_OK-Suffix) relativ zu BASE_TIF_DIR.
# Buchstaben-Mapping: A = Source, B–G = Targets (= Aufnahme_0 bis Aufnahme_6).
#
# Die Ordnernamen selbst kommen aus aufnahmen_registry.csv (kurz_id A-G ist
# per Konstruktion identisch zu diesen Buchstaben) statt hartkodiert zu sein -
# nur die Buchstaben-Menge {A..G} (welche kurz_ids überhaupt zur
# Yang-Reproduktion/APMT-Transfer-Task-Konvention gehören) bleibt hier fest
# verankert; das kann die Registry allein nicht ausdrücken (sie kennt nur
# "alle 15 Aufnahmen", nicht "diese 7 sind RECORDING_LETTERS"). Warnung statt
# Absturz bei fehlendem/ungültigem Registry-Eintrag (Fallback analog
# find_mat_file(): Downstream-Code toleriert bereits fehlende Werte).
#
# build_registry.py importiert dies bewusst NICHT (dort: eine lokale, davon
# unabhängige Kopie dieser 7 Namen, siehe Kommentar dort) - ein Import hier
# hätte einen Bootstrap-Zirkelbezug erzeugt (Registry lesen, um die Registry
# zu schreiben).
_RECORDING_LETTER_KEYS = ["A", "B", "C", "D", "E", "F", "G"]


def _build_recording_letters() -> dict[str, str]:
    """Baut RECORDING_LETTERS (A-G -> Aufnahmename) aus der Registry.

    Liest je Buchstabe in _RECORDING_LETTER_KEYS die Registry-Zeile; fehlt
    die Registry-Datei komplett, wird ein leeres Dict zurückgegeben (mit
    Warnung). Fehlt ein einzelner Buchstabe oder ist er laut Registry nicht
    valide, wird das ebenfalls nur gewarnt statt abzubrechen.

    Returns
    -------
    letters : dict of str to str
        Buchstabe -> original_ordner, nur für tatsächlich in der Registry
        gefundene Buchstaben.
    """
    try:
        registry = load_aufnahmen_registry()
    except FileNotFoundError:
        print(
            f"  [WARN] {AUFNAHMEN_REGISTRY_CSV} nicht gefunden - RECORDING_LETTERS "
            f"bleibt leer. Downstream-Code (RECORDINGS, ALL_RECORDINGS, ...) ist "
            f"davon betroffen. Zuerst build_registry.py ausfuehren."
        )
        return {}

    result: dict[str, str] = {}
    for letter in _RECORDING_LETTER_KEYS:
        row = registry.get(letter)
        if row is None:
            print(f"  [WARN] RECORDING_LETTERS: kurz_id {letter!r} nicht in Registry gefunden.")
            continue
        if row.get("valide") != "True":
            print(
                f"  [WARN] RECORDING_LETTERS: kurz_id {letter!r} "
                f"({row['original_ordner']!r}) ist laut Registry nicht valide."
            )
        result[letter] = row["original_ordner"]
    return result


RECORDING_LETTERS = _build_recording_letters()

# Zentrales Dict: Buchstabe -> {name, path, class, mat_path, role}.
# SSOT für Aufnahme-Metadaten. "role": "source" (A) oder "target" (B-G).
RECORDINGS = {
    letter: {
        "name": name,
        "path": BASE_TIF_DIR / name,
        "class": _recording_class(name),
        "mat_path": find_mat_file(BASE_TIF_DIR / name),
        "role": "source" if letter == "A" else "target",
    }
    for letter, name in RECORDING_LETTERS.items()
}

# Reverse-Lookup: voller Aufnahmename -> RECORDINGS-Eintrag. Für
# Domain-Erkennung (role) in Downstream-Skripten, die mit Namen statt
# Buchstaben arbeiten.
RECORDINGS_BY_NAME = {info["name"]: info for info in RECORDINGS.values()}

# Reverse-Lookup: voller Aufnahmename -> Buchstabe. Für Skripte, die mit
# einem Aufnahme-Namen arbeiten, aber den kurzen Buchstaben für
# Transfer-Task-Dateinamen brauchen (z.B. mittelpunkt_csv.py).
LETTER_BY_NAME = {info["name"]: letter for letter, info in RECORDINGS.items()}

# Aufnahmen-Reihenfolge: Source zuerst, dann Targets (= RECORDINGS-Reihenfolge).
ALL_RECORDINGS = [info["name"] for info in RECORDINGS.values()]


def letter_to_path(letter: str) -> Path:
    """Löst einen Buchstaben aus RECORDINGS zum vollständigen Aufnahme-Pfad auf.

    Parameters
    ----------
    letter : str
        Buchstabe A-G, case-insensitiv.

    Returns
    -------
    path : Path
        RECORDINGS[letter]['path'].

    Raises
    ------
    KeyError
        Wenn letter nicht in RECORDINGS vorkommt.
    """
    letter = letter.upper()
    if letter not in RECORDINGS:
        raise KeyError(f"Unbekannter Buchstabe: {letter!r}. Bekannt: {sorted(RECORDINGS)}")
    return RECORDINGS[letter]["path"]


# ── Legacy Fallback-Default ───────────────────────────────────────────────────
# Zeigt seit dem Legacy-Cleanup (Sept. 2026) auf keinen existierenden Ordner
# mehr (unveraendert vom Vor-Umbau-Zustand) - echte Checkpoints liegen unter
# kaefigdynamik/experiments/. Nur als CLI-Default-Fallback in
# mittelpunkt_csv.py/visualisierung.py referenziert, wird in der Praxis immer
# per --checkpoint explizit ueberschrieben.
CHECK_POINT_PATH = PROJECT_DIR / "kaefigdynamik" / "checkpoints" / "best_model.pt"


def get_recording_dir() -> Path:
    """Öffnet einen Ordner-Auswahldialog und gibt den gewählten Aufnahme-Ordner zurück.

    Startet im BASE_TIF_DIR (sofern vorhanden).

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

    root = tk.Tk()
    root.withdraw()
    root.lift()
    root.attributes("-topmost", True)

    folder = filedialog.askdirectory(
        title="Aufnahme-Ordner auswählen (enthält .tif-Dateien)",
        initialdir=str(BASE_TIF_DIR) if BASE_TIF_DIR.exists() else str(BASE_DIR),
        mustexist=True,
    )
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
        return MASK_DIR / recording_dir.name
    if m == "ouellet":
        return OUELLET_DIR / f"Output_{recording_dir.name}"
    raise ValueError(f"Unbekannte Methode: {method!r}. Erwartet 'yang' oder 'ouellet'.")


def get_transfer_output_dir(source_letter: str, target_letter: str) -> Path:
    """Ausgabeverzeichnis für eine APMT-Transfer-Task.

    MASK_DIR/Transfer_Aufgaben/<source>_nach_<target>/ — enthält Per-Frame-CSVs
    ({Buchstabe}_{methode}_run_{k}.csv) und eval_summary_{source}_nach_{target}.csv
    (Format identisch zu evaluate.SUMMARY_COLS).

    Parameters
    ----------
    source_letter : str
        Source-Buchstabe (A-G), case-insensitiv.
    target_letter : str
        Target-Buchstabe (A-G), case-insensitiv.

    Returns
    -------
    output_dir : Path

    Raises
    ------
    KeyError
        Wenn source_letter oder target_letter nicht in RECORDINGS vorkommt.
    """
    source_letter = source_letter.upper()
    target_letter = target_letter.upper()
    if source_letter not in RECORDINGS:
        raise KeyError(f"Unbekannter Source-Buchstabe: {source_letter!r}. Bekannt: {sorted(RECORDINGS)}")
    if target_letter not in RECORDINGS:
        raise KeyError(f"Unbekannter Target-Buchstabe: {target_letter!r}. Bekannt: {sorted(RECORDINGS)}")
    return MASK_DIR / "Transfer_Aufgaben" / f"{source_letter}_nach_{target_letter}"
