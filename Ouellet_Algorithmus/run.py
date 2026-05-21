"""
run.py – Interaktiver Einstiegspunkt
==============================================
Führt die komplette Pipeline aus:
  1. Ordner auswählen
  2. ROI laden oder neu definieren
  3. Preprocessing (TIF → NPZ)
  4. Optional: Batch-Pipeline starten (NPZ → CSV)

Aufruf:
    python run.py

Plattform: Windows & macOS (tkinter ist auf beiden plattformübergreifend)
"""

import sys
import tkinter as tk
import tkinter.simpledialog
from tkinter import filedialog, messagebox
from pathlib import Path

# Projekt-Paket importierbar machen
sys.path.insert(0, str(Path(__file__).parent))

from data.paths import OUTPUT_DIR_OUELLET
from Ouellet_Algorithmus.ROI.roi_selector import ROIManager


# ─────────────────────────────────────────────────────────────────────────────
# UI-Hilfsfunktionen  (tkinter, plattformübergreifend)
# ─────────────────────────────────────────────────────────────────────────────

def _tk_root() -> tk.Tk:
    """Verstecktes Tkinter-Hauptfenster – nötig damit Dialoge im Vordergrund erscheinen."""
    root = tk.Tk()
    root.withdraw()
    root.lift()
    root.attributes("-topmost", True)
    return root


def _ask_yes_no(title: str, message: str) -> bool:
    """Öffnet einen Ja/Nein-Dialog und gibt das Ergebnis zurück."""
    root = _tk_root()
    answer = messagebox.askyesno(title=title, message=message)
    root.destroy()
    return answer


def _show_error(title: str, message: str) -> None:
    root = _tk_root()
    messagebox.showerror(title=title, message=message)
    root.destroy()


def _show_info(title: str, message: str) -> None:
    root = _tk_root()
    messagebox.showinfo(title=title, message=message)
    root.destroy()


def _ask_integer(title: str, prompt: str, initial: int = 1,
                 min_val: int = 1, max_val: int = 16) -> int:
    """Öffnet einen Eingabedialog für eine Ganzzahl."""
    root = _tk_root()
    value = tkinter.simpledialog.askinteger(
        title=title,
        prompt=prompt,
        initialvalue=initial,
        minvalue=min_val,
        maxvalue=max_val,
        parent=root,
    )
    root.destroy()
    return value if value is not None else initial


def select_folder() -> Path:
    """Öffnet einen nativen Ordner-Auswahldialog (Windows Explorer / macOS Finder)."""
    root = _tk_root()
    folder = filedialog.askdirectory(
        title="Bilderordner auswählen (enthält .tif-Dateien)",
        mustexist=True,
    )
    root.destroy()
    if not folder:
        print("Kein Ordner ausgewählt. Abbruch.")
        sys.exit(0)
    return Path(folder)


# ─────────────────────────────────────────────────────────────────────────────
# Hauptprogramm
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 55)
    print("  Ouellet Ellipsendetektor – Interaktive Pipeline")
    print("=" * 55)

    # ── 1. Ordner auswählen ──────────────────────────────────────────────────
    print("\nSchritt 1: Bilderordner auswählen ...")
    folder = select_folder()
    print(f"Ausgewählt: {folder}")

    out_base = OUTPUT_DIR_OUELLET / f"Output_{folder.name}"
    out_base.mkdir(parents=True, exist_ok=True)
    print(f"Output-Ordner: {out_base}")

    tif_files = sorted(folder.glob("*.tif"))
    if not tif_files:
        _show_error("Keine Bilder", f"Keine .tif-Dateien im Ordner:\n{folder}")
        sys.exit(1)

    # ── 2. ROI laden oder neu definieren ─────────────────────────────────────
    print("\nSchritt 2: ROI-Konfiguration ...")
    roi_manager = ROIManager(folder, out_base)
    roi_manager.ensure(ask_yes_no=_ask_yes_no)

    # ── 3. Preprocessing ─────────────────────────────────────────────────────
    print("\nSchritt 3: Preprocessing (TIF → NPZ) ...")
    pre_dir = out_base / "preprocessed"

    existing_npz   = list(pre_dir.glob("*.npz")) if pre_dir.exists() else []
    skip_preprocess = False

    if existing_npz:
        skip_preprocess = _ask_yes_no(
            title="Preprocessing vorhanden",
            message=(
                f"{len(existing_npz)} vorverarbeitete Dateien gefunden in:\n"
                f"{pre_dir.name}/\n\n"
                f"JA   → Preprocessing überspringen (vorhandene Daten nutzen)\n"
                f"NEIN → Preprocessing neu starten (überschreiben)"
            ),
        )

    if not skip_preprocess:
        from preprocessing import run_preprocessing
        run_preprocessing(
            input_dir  = str(folder),
            output_dir = str(pre_dir),
            roi_cache  = str(roi_manager.cache_path),
            pattern    = "Y Camera*.tif",
        )
    else:
        print(f"  Preprocessing übersprungen – nutze {pre_dir.name}/")

    # ── 4. Batch-Pipeline ────────────────────────────────────────────────────
    print("\nSchritt 4: Batch-Pipeline (NPZ → Ellipsenparameter) ...")
    run_batch_now = _ask_yes_no(
        title="Batch-Pipeline starten?",
        message=(
            "Preprocessing abgeschlossen.\n\n"
            "Soll die Batch-Pipeline jetzt gestartet werden?\n"
            "(Ouellet-Fit für alle Bilder → CSV)"
        ),
    )

    if run_batch_now:
        csv_path  = out_base / f"{folder.name}_ergebnisse.csv"
        n_workers = _ask_integer(
            title="Parallelisierung",
            prompt="Anzahl paralleler Prozesse (1 = sequenziell):",
            initial=1, min_val=1, max_val=16,
        )

        from batch_pipeline import run_batch
        df = run_batch(
            preprocessed_dir = str(pre_dir),
            output_csv       = str(csv_path),
            n_dilations      = 2,
            n_workers        = n_workers,
        )

        ok_count  = (df["status"] == "ok").sum()
        err_count = (df["status"] != "ok").sum()
        mean_ms   = df[df["status"] == "ok"]["t_total_ms"].mean()

        _show_info(
            title="Pipeline abgeschlossen",
            message=(
                f"✓ {ok_count} Bilder erfolgreich verarbeitet\n"
                f"✗ {err_count} Fehler\n\n"
                f"CSV gespeichert:\n{csv_path.name}\n\n"
                f"Ø Zeit pro Bild: {mean_ms:.1f} ms"
            ),
        )
    else:
        print("  Batch-Pipeline übersprungen.")
        print(f"  Starte später mit:")
        print(f"    python -m ouellet_detector.batch_pipeline")
        print(f"        --preprocessed {pre_dir}")
        print(f"        --output {folder.name}_ergebnisse.csv")

    print("\nFertig.")


if __name__ == "__main__":
    main()