# paths.py – Zentrale Pfadverwaltung
from pathlib import Path

# ── Projektverzeichnis ───────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).parent.resolve()

# ── Rohdaten ─────────────────────────────────────────────────────────────────
BASE_DIR     = Path("D:/Masterthesis")
BASE_TIF_DIR = BASE_DIR / "Ausgewertete_Bilder"   # Root: alle Aufnahme-Ordner

# ── Ausgabe ───────────────────────────────────────────────────────────────────
MASK_DIR    = BASE_DIR / "Output_Data" / "Yang_Algorithmus"    # Masken + metadata.csv je Aufnahme
OUELLET_DIR = BASE_DIR / "Output_Data" / "Ouellet_Algorithmus" # NPZ + CSV je Aufnahme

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
