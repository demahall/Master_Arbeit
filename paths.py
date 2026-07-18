# paths.py – Zentrale Pfadverwaltung
from pathlib import Path
from typing import Optional

# ── Projektverzeichnis ───────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).parent.resolve()

# ── Rohdaten ─────────────────────────────────────────────────────────────────
BASE_DIR     = Path("D:/Masterthesis")
# Aufnahmen liegen in Ausgewertete_Bilder/GMNS_mit ZhouWerten/<ordner>
BASE_TIF_DIR = BASE_DIR / "Ausgewertete_Bilder" / "GMNS_mit ZhouWerten"

# ── Ausgabe ───────────────────────────────────────────────────────────────────
MASK_DIR    = BASE_DIR / "Output_Data" / "Yang_Algorithmus"    # Masken + metadata.csv je Aufnahme
OUELLET_DIR = BASE_DIR / "Output_Data" / "Ouellet_Algorithmus" # NPZ + CSV je Aufnahme


def find_mat_file(recording_dir: Path) -> Optional[Path]:
    """Sucht *.mat in <recording_dir>/Evaluation/Data/."""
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
