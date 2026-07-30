# paths.py – Zentrale Pfadverwaltung
import csv
from pathlib import Path
from typing import Optional

# ── Projektverzeichnis ───────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).parent.resolve()

# ── Rohdaten ─────────────────────────────────────────────────────────────────
BASE_DIR     = Path("D:/Masterthesis")
# Aufnahmen liegen flach direkt in Ausgewertete_Bilder/<ordner> (behoben
# 30.07.2026: der vormalige Zwischenordner "GMNS_mit ZhouWerten" existiert seit
# der T11-Vorbereitung nicht mehr - Aufnahme-Ordner + mat/ + aufnahmen_registry.csv
# liegen seither direkt unter Ausgewertete_Bilder/, identisch zu AUFNAHMEN_DIR
# unten). RECORDINGS[x]['path'] (A-G, Evaluation/Data-Struktur pro Ordner
# unveraendert vorhanden) und jeder --mode apmt --source/--target-Aufruf sind
# davon betroffen und funktionieren mit diesem Fix wieder; .name-only-Nutzung
# (z.B. get_output_dir()) war nie betroffen.
BASE_TIF_DIR = BASE_DIR / "Ausgewertete_Bilder"

# ── Ausgabe ───────────────────────────────────────────────────────────────────
MASK_DIR    = BASE_DIR / "Output_Data" / "Yang_Algorithmus"    # Masken + metadata.csv je Aufnahme
OUELLET_DIR = BASE_DIR / "Output_Data" / "Ouellet_Algorithmus" # NPZ + CSV je Aufnahme

# ── Mixed-Ansatz: flache Aufnahme-Konvention (T11-T13) ───────────────────────
# tif direkt im Aufnahme-Ordner, mat unter mat/{aufnahme_name}.mat.
# aufnahmen_registry.csv (T11, befuellt von build_registry.py/validate_mat.py)
# ist die SSOT fuer alle 15 Aufnahmen (kurz_id A-O) unter dieser Konvention -
# unabhaengig von RECORDING_LETTERS/RECORDINGS (A-G, Yang-Reproduktion/
# APMT-Transfer-Tasks). RECORDING_LETTERS bleibt bewusst unveraendert bei A-G
# (siehe T11-Diskussion: eine Erweiterung wuerde ALL_RECORDINGS sofort
# vergroessern und run_yang_eval.py/aggregate_yang.py/confirm_crop_all.py/
# plot_results.py beim naechsten Lauf auf unvorbereitete Aufnahmen treffen
# lassen). get_aufnahme() ist der Registry-basierte Pfad-Resolver fuer neuen
# Mixed-Ansatz-Code (T14 datensplit.py etc.); BASE_TIF_DIR/RECORDINGS bleiben
# fuer den bestehenden Yang-Reproduktions-Pfad unangetastet.
# AUFNAHMEN_DIR ist seit dem BASE_TIF_DIR-Fix (30.07.2026) identisch zu
# BASE_TIF_DIR (beide zeigen auf dieselbe flache Ausgewertete_Bilder/-Ebene) -
# als Alias uebernommen statt zweiten Literal-Pfad zu pflegen.
AUFNAHMEN_DIR          = BASE_TIF_DIR
AUFNAHMEN_MAT_DIR      = AUFNAHMEN_DIR / "mat"
AUFNAHMEN_REGISTRY_CSV = AUFNAHMEN_DIR / "aufnahmen_registry.csv"


def load_aufnahmen_registry() -> dict[str, dict]:
    """
    Laedt aufnahmen_registry.csv (T11/T12) als dict[kurz_id, row].

    Oeffentliche SSOT-Schnittstelle auf die Registry (T14: datensplit.py
    braucht alle Zeilen, nicht nur Einzel-Lookups wie get_aufnahme()).
    """
    if not AUFNAHMEN_REGISTRY_CSV.exists():
        raise FileNotFoundError(
            f"{AUFNAHMEN_REGISTRY_CSV} nicht gefunden. "
            f"Zuerst build_registry.py (T11) ausfuehren."
        )
    with open(AUFNAHMEN_REGISTRY_CSV, encoding="utf-8") as f:
        return {row["kurz_id"]: row for row in csv.DictReader(f)}


def get_aufnahme(kurz_id: str) -> tuple[Path, Path]:
    """
    Registry-basierter Pfad-Resolver (T13) fuer die flache Aufnahme-Konvention.

    Loest einen kurz_id (A-O, siehe aufnahmen_registry.csv) zu
    (frames_dir, mat_path) auf:
        frames_dir : Aufnahme-Ordner, enthaelt *.tif direkt (kein
                     Evaluation/Data-Unterordner mehr vorausgesetzt).
        mat_path   : mat/{aufnahme_name}.mat (Spalte mat_pfad der Registry).

    Ersetzt fuer neuen Mixed-Ansatz-Code (T14+) die alte
    find_mat_file()/load_mat_from_data_subfolder()-Logik (DEPRECATED, siehe
    dort) - keine Rueckwirkung auf RECORDINGS/RECORDING_LETTERS (A-G).

    Wirft KeyError bei unbekanntem kurz_id, FileNotFoundError wenn
    frames_dir oder mat_path nicht (mehr) existieren.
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
    """
    Listet *.tif-Dateien direkt in frames_dir (T13: flache Konvention).

    Filtert strikt auf Dateien mit Endung .tif (case-insensitiv); Ordner
    (z.B. Rest-Unterordner wie Evaluation/) und andere Dateitypen werden
    ohne Fehler ignoriert. Alphabetisch nach Dateiname sortiert.
    """
    return sorted(
        (p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() == ".tif"),
        key=lambda p: p.name,
    )


def find_mat_file(recording_dir: Path) -> Optional[Path]:
    """
    DEPRECATED (T13): setzt die alte Aufnahme_Ordner/Evaluation/Data/-Struktur
    voraus, die nicht mehr fuer alle Aufnahmen existiert. Fuer neuen Code die
    flache Konvention via get_aufnahme(kurz_id) verwenden. Bleibt fuer die
    bestehende RECORDINGS-Konstruktion (A-G) und ihre Downstream-Konsumenten
    (run.py, evaluate.py, mask_generator.py, plot_results.py,
    aggregate_ouellet.py, visualisierung_komplett.py) unveraendert erhalten.

    Sucht *.mat in <recording_dir>/Evaluation/Data/.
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
    """
    DEPRECATED (T13): siehe find_mat_file() - setzt die alte
    Evaluation/Data-Struktur voraus. Fuer neuen Code get_aufnahme(kurz_id)
    + EvalParams.from_mat(mat_path) verwenden.

    Lädt EvalParams aus <recording_dir>/Evaluation/Data/*.mat.
    Wirft FileNotFoundError wenn kein .mat gefunden.
    """
    from mat_loader.eval_params import EvalParams
    mat_path = find_mat_file(recording_dir)
    if mat_path is None:
        raise FileNotFoundError(
            f"Keine .mat-Datei in {recording_dir / 'Evaluation' / 'Data'}"
        )
    return EvalParams.from_mat(mat_path)


def _recording_class(name: str) -> str:
    """Leitet Führungsspiel-Klasse (S/L) aus dem GMNS/GMNL-Präfix des Aufnahmenamens ab."""
    if name.startswith("GMNS"):
        return "S"
    if name.startswith("GMNL"):
        return "L"
    raise ValueError(f"Kann Klasse (S/L) nicht aus Namen ableiten: {name!r}")


# ── Aufnahme-Konventionen (SSOT, DD#1) ───────────────────────────────────────
# Vollständige Ordnernamen (inkl. _001_OK-Suffix) relativ zu BASE_TIF_DIR.
# Buchstaben-Mapping (T1): A = Source, B–G = Targets (= Aufnahme_0 bis Aufnahme_6).
RECORDING_LETTERS = {
    "A": "GMNL_127N_6-5k_noAir_001_OK",             # Source -> Aufnahme_0
    "B": "GMNS_6_5k_127N_noAir_norattle_001_OK",    # kontrollierter L→S  -> Aufnahme_1
    "C": "GMNL_127N_6-5k_Air_001_OK",                # -> Aufnahme_2
    "D": "GMNS_6_5k_127N_withAir_tickle_001_OK",     # -> Aufnahme_3
    "E": "GMNS_6_5k_221_noAir_001_OK",               # -> Aufnahme_4
    "F": "GMNS_6_5k_221_withAir_001_OK",             # -> Aufnahme_5
    "G": "GMNL_127N_7-5k_Air_001_OK",                # -> Aufnahme_6
}

# Zentrales Dict (T2): Buchstabe -> {name, path, class, mat_path, role}.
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

# Reverse-Lookup (T3): voller Aufnahmename -> RECORDINGS-Eintrag. Fuer
# Domain-Erkennung (role) in Downstream-Skripten, die mit Namen statt
# Buchstaben arbeiten.
RECORDINGS_BY_NAME = {info["name"]: info for info in RECORDINGS.values()}

# Reverse-Lookup (T6): voller Aufnahmename -> Buchstabe. Fuer Skripte, die
# mit einem Aufnahme-Namen arbeiten, aber den kurzen Buchstaben fuer
# Transfer-Task-Dateinamen brauchen (z.B. mittelpunkt_csv.py).
LETTER_BY_NAME = {info["name"]: letter for letter, info in RECORDINGS.items()}

# Aufnahmen-Reihenfolge (T3): Source zuerst, dann Targets (= RECORDINGS-Reihenfolge).
ALL_RECORDINGS = [info["name"] for info in RECORDINGS.values()]


def letter_to_path(letter: str) -> Path:
    """Löst einen Buchstaben aus RECORDINGS zum vollständigen Aufnahme-Pfad auf."""
    letter = letter.upper()
    if letter not in RECORDINGS:
        raise KeyError(f"Unbekannter Buchstabe: {letter!r}. Bekannt: {sorted(RECORDINGS)}")
    return RECORDINGS[letter]["path"]


# ── Yang Algorithmus ──────────────────────────────────────────────────────────
CHECK_POINT_PATH = PROJECT_DIR / "Yang_Algorithmus" / "checkpoints" / "best_model.pt"


def get_recording_dir() -> Path:
    """
    Öffnet einen Ordner-Auswahldialog und gibt den gewählten Aufnahme-Ordner zurück.

    Startet im BASE_TIF_DIR (sofern vorhanden).
    Bricht mit SystemExit ab wenn kein Ordner gewählt wurde.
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
    """
    Gibt das Ausgabeverzeichnis für eine Methode und eine Aufnahme zurück.

    method        : 'yang' oder 'ouellet'
    recording_dir : Pfad zum Aufnahme-Ordner (z.B. BASE_TIF_DIR / 'FAG_M_...')

    Yang    → MASK_DIR / recording_dir.name
    Ouellet → OUELLET_DIR / 'Output_' + recording_dir.name
    """
    m = method.lower()
    if m == "yang":
        return MASK_DIR / recording_dir.name
    if m == "ouellet":
        return OUELLET_DIR / f"Output_{recording_dir.name}"
    raise ValueError(f"Unbekannte Methode: {method!r}. Erwartet 'yang' oder 'ouellet'.")


def get_transfer_output_dir(source_letter: str, target_letter: str) -> Path:
    """
    Ausgabeverzeichnis für eine APMT-Transfer-Task (T6).

    MASK_DIR/Transfer_Aufgaben/<source>_nach_<target>/ — enthält Per-Frame-CSVs
    ({Buchstabe}_{methode}_run_{k}.csv) und eval_summary_{source}_nach_{target}.csv
    (Format identisch zu run_yang_eval.py's Summary-CSV, DD#43).
    """
    source_letter = source_letter.upper()
    target_letter = target_letter.upper()
    if source_letter not in RECORDINGS:
        raise KeyError(f"Unbekannter Source-Buchstabe: {source_letter!r}. Bekannt: {sorted(RECORDINGS)}")
    if target_letter not in RECORDINGS:
        raise KeyError(f"Unbekannter Target-Buchstabe: {target_letter!r}. Bekannt: {sorted(RECORDINGS)}")
    return MASK_DIR / "Transfer_Aufgaben" / f"{source_letter}_nach_{target_letter}"
