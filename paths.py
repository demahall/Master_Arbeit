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

# ── Aufnahme-Konventionen (SSOT, DD#1) ───────────────────────────────────────
# Vollständige Ordnernamen (inkl. _001_OK-Suffix) relativ zu BASE_TIF_DIR
SOURCE_RECORDING  = "GMNL_127N_6-5k_noAir_001_OK" # -> Aufnahme_0
TARGET_RECORDINGS = [
    "GMNS_6_5k_127N_noAir_norattle_001_OK",   # kontrollierter L→S  -> Aufnahme_1
    "GMNL_127N_6-5k_Air_001_OK", # -> Aufnahme_2
    "GMNS_6_5k_127N_withAir_tickle_001_OK", # -> Aufnahme_3
    "GMNS_6_5k_221_noAir_001_OK", # -> Aufnahme_4
    "GMNS_6_5k_221_withAir_001_OK", # -> Aufnahme_5
    "GMNL_127N_7-5k_Air_001_OK", # -> Aufnahme_6
]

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
