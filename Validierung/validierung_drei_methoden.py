"""
validierung.py – Holland | Ouellet | Yang  (3-Methoden-Vergleich)
=====================================================================
Masterarbeit – Danil Almahalli, TU Darmstadt PTW

Vergleich der Mittelpunkt-Genauigkeit auf denselben Testframes:
    Holland  → Baseline aus .mat-Datei  (alle Frames vorhanden)
    Ouellet  → CSV (beliebig, mit frame_nr-Spalte – wird automatisch gefiltert)
    Yang     → CSV aus mittelpunkt_csv.py (--method sup --run_index N --eval_frame_set @test_split
               bzw. @target_test_split), enthält 'frame_nr'-Spalte

Kanonischer Test-Split (DD#3, get_canonical_test_fnrs()):
    Die Aufnahme wird aus dem .mat-Pfad abgeleitet (<recording_dir>/Evaluation/Data/*.mat,
    DD#22) und anhand von paths.py als Source oder Target erkannt. Für diese Aufnahme
    wird der kanonische Test-Split (Source: train_count=900/test_fraction=0.10 via
    mittelpunkt_csv._get_test_split_frames(); Target: train_count=1000/val_count=30
    via mittelpunkt_csv._get_target_test_split_frames(), T5/T9) berechnet und VOR dem
    Frame-Matching auf Ouellet- und Yang-CSV angewendet – unabhängig davon, ob die
    übergebenen CSVs bereits vorgefiltert sind. So vergleichen alle drei Methoden
    garantiert dieselben Testdateien. Ist die Aufnahme unbekannt oder fehlt
    metadata.csv, wird NICHT gefiltert (Fallback: CSVs wie übergeben).

Frame-Matching-Logik:
    Alle drei CSVs werden nach frame_nr (signed integer) sortiert.
    frame_nr ist der primäre Join-Key für Holland, Ouellet und Yang.
    Holland-Array-Position i = i-te Zeile der nach frame_nr sortierten Ouellet-CSV.
    Nach der Test-Split-Filterung bilden gemeinsame frame_nr-Werte die Schnittmenge
    aller drei Methoden.

Plots:
    A) Abweichungsvergleich (Zeitverlauf + Histogramm)
    B) Mittelpunkt-Trajektorien (x und y getrennt)

Voraussetzungen:
    pip install numpy pandas matplotlib
    mat_loader.py im selben Ordner.
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mat_loader.eval_params import EvalParams, explore_mat
from mat_loader.frame_alignment import build_alignment_from_frame_nrs, get_valid_frames
from paths import RECORDINGS_BY_NAME, get_output_dir


# ===========================================================================
# KANONISCHER TEST-SPLIT (DD#3) – gleiche Testdateien fuer Holland/Ouellet/Yang
# ===========================================================================

def get_canonical_test_fnrs(mat_path) -> "set[int] | None":
    """
    Leitet die Aufnahme aus dem .mat-Pfad ab (DD#22-Konvention:
    <recording_dir>/Evaluation/Data/*.mat) und berechnet die kanonische
    Test-Split-Frame-Menge (DD#3), damit Ouellet, Yang und Holland vor dem
    Plotten auf DIESELBEN Testdateien gefiltert werden koennen – unabhaengig
    davon, ob die uebergebenen CSVs bereits vorgefiltert sind.

    Source (train_count=900, test_fraction=0.10): Rest nach 900 Train + 15% Val,
    via split_dataset()/split_seed (DD#3-Legacy, unveraendert).
    Target (train_count=1000, val_count=30): Rest nach 1000 Train + 30 Val,
    via select_target_split()/frame_selection_seed (T5/T9-Bugfix — vormals
    split_dataset()/split_seed, was seit T1/T2/T5 NICHT mehr denselben Split
    wie training_apmt.py::build_target_val_loader() liefert, siehe
    mittelpunkt_csv._get_target_test_split_frames()-Docstring).

    Gibt None zurueck (mit Warnung), wenn die Aufnahme nicht in paths.py
    (RECORDINGS) bekannt ist oder metadata.csv fehlt – in dem Fall wird
    NICHT gefiltert (Fallback: alle Frames der CSVs).
    """
    from Yang_Algorithmus.tools.mittelpunkt_csv import (
        _get_test_split_frames, _get_target_test_split_frames,
    )

    recording_dir = Path(mat_path).resolve().parent.parent.parent
    name = recording_dir.name

    info = RECORDINGS_BY_NAME.get(name)
    if info is None:
        print(f"  [WARN] Aufnahme '{name}' nicht in RECORDINGS (paths.py) "
              f"– kein kanonischer Test-Split, es wird NICHT gefiltert.")
        return None

    out_dir = get_output_dir('yang', recording_dir)
    try:
        if info["role"] == "source":
            return _get_test_split_frames(
                recording_dir, out_dir, split_seed=42,
                train_count=900, test_fraction=0.10,
            )
        return _get_target_test_split_frames(
            recording_dir, out_dir, frame_selection_seed=42,
            train_count=1000, val_count=30,
        )
    except FileNotFoundError as e:
        print(f"  [WARN] Kanonischer Test-Split nicht berechenbar ({e}) – "
              f"es wird NICHT gefiltert.")
        return None


# ===========================================================================
# DATEI-LADE-FUNKTIONEN
# ===========================================================================

def load_mat_file(mat_path) -> EvalParams:
    """Lädt evalParam.mat als EvalParams und gibt Dateistruktur auf stdout aus."""
    print(f"\n[eval_params] Struktur von {os.path.basename(mat_path)}:")
    explore_mat(mat_path)
    return EvalParams.from_mat(mat_path)


def load_csv_file(csv_path, required_cols):
    """Lädt CSV, prüft Pflicht-Spalten und sortiert nach frame_nr."""
    df = pd.read_csv(csv_path)
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV '{os.path.basename(csv_path)}' fehlt Spalten: {missing}\n"
            f"Vorhandene Spalten: {list(df.columns)}"
        )
    df = df.sort_values('frame_nr').reset_index(drop=True)
    return df


# ===========================================================================
# FRAME-MATCHING: Holland / Ouellet / Yang auf gemeinsame Testframes
# ===========================================================================

def build_aligned_arrays(mat_data, ouellet_df, yang_df):
    """
    Baut gemeinsame, nach frame_nr ausgerichtete Arrays für alle drei Methoden.

    Holland ↔ CSV-Mapping über build_alignment_from_frame_nrs (Ouellet-CSV als Positionsreferenz).
    Yang enthält nur Testframes; gemeinsame frame_nr-Werte bilden die Schnittmenge.

    Parameter
    ----------
    mat_data   : EvalParams
    ouellet_df : DataFrame (muss 'frame_nr', 'x_center', 'y_center' enthalten, sortiert)
    yang_df    : DataFrame (muss 'frame_nr', 'x_center', 'y_center' enthalten)

    Rückgabe
    --------
    frames, hu, hv, ou, ov, yu, yv : np.ndarray [N]
    n_skipped : int
    """
    alignment = build_alignment_from_frame_nrs(mat_data, ouellet_df['frame_nr'].values)
    valid     = get_valid_frames(alignment)

    ouellet_by_fnr = ouellet_df.set_index('frame_nr')
    yang_by_fnr    = yang_df.set_index('frame_nr')

    frames_list = []
    hu_list, hv_list = [], []
    ou_list, ov_list = [], []
    yu_list, yv_list = [], []
    n_skipped = 0

    for frame_nr in yang_df['frame_nr'].values:
        frame_nr = int(frame_nr)

        if frame_nr not in valid:
            print(f"  [WARN] frame_nr={frame_nr} kein valider Holland-Frame – übersprungen.")
            n_skipped += 1
            continue
        co = valid[frame_nr]["cage_outer"]
        if co is None:
            n_skipped += 1
            continue

        # Ouellet
        try:
            row_o = ouellet_by_fnr.loc[frame_nr]
            if isinstance(row_o, pd.DataFrame):
                row_o = row_o.iloc[0]
            ou_val = float(row_o["x_center"])
            ov_val = float(row_o["y_center"])
        except KeyError:
            print(f"  [WARN] frame_nr={frame_nr} nicht in Ouellet-CSV – NaN gesetzt.")
            ou_val = ov_val = np.nan

        # Yang
        try:
            row_y = yang_by_fnr.loc[frame_nr]
            if isinstance(row_y, pd.DataFrame):
                row_y = row_y.iloc[0]
            yu_val = float(row_y["x_center"]) if pd.notna(row_y["x_center"]) else np.nan
            yv_val = float(row_y["y_center"]) if pd.notna(row_y["y_center"]) else np.nan
        except KeyError:
            yu_val = yv_val = np.nan

        # Holland-Referenz: cage_outer-Zentrum (konsistent mit Ouellet + mittelpunkt_csv.py)
        frames_list.append(frame_nr)
        hu_list.append(co["cx"]); hv_list.append(co["cy"])
        ou_list.append(ou_val);   ov_list.append(ov_val)
        yu_list.append(yu_val);   yv_list.append(yv_val)

    frames = np.array(frames_list, dtype=int)
    hu = np.array(hu_list); hv = np.array(hv_list)
    ou = np.array(ou_list); ov = np.array(ov_list)
    yu = np.array(yu_list); yv = np.array(yv_list)

    print(f"  Frame-Matching: {len(frames)} gemeinsame Testframes"
          f"{f', {n_skipped} übersprungen' if n_skipped else ''}.")

    return frames, hu, hv, ou, ov, yu, yv, n_skipped


# ===========================================================================
# HILFSFUNKTIONEN
# ===========================================================================

def euclidean_distance(x1, y1, x2, y2):
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


# ===========================================================================
# PLOT A: Abweichungsvergleich
# ===========================================================================

def plot_center_distance_comparison(
    frames, dist_ouellet, dist_yang,
    base_name, plot_dir, unit="px", has_yang=True,
):
    """
    Zeitverlauf + Histogramm der euklidischen Abweichung von Holland-Baseline.
        Ouellet → blau   (#1f77b4)
        Yang    → orange (#ff7f0e)
    x-Achse: frame_nr (echte Framenummer, nicht Position)
    """
    fig, axes = plt.subplots(
        1, 2, figsize=(16, 6),
        gridspec_kw={"width_ratios": [2.5, 1]},
    )
    subtitle = "Ouellet-Methode  vs.  Yang-Methode (SAM-UNet)" if has_yang else "Ouellet-Methode"
    fig.suptitle(
        f"Mittelpunkt-Abweichung zur Holland-Baseline  |  {len(frames)} Testframes\n{subtitle}",
        fontsize=13, fontweight="bold",
    )

    ax  = axes[0]
    ax2 = axes[1]
    n_bins = min(50, max(10, len(frames) // 10))

    def _draw(dist, color, label):
        valid  = ~np.isnan(dist)
        mean_d = np.nanmean(dist)
        std_d  = np.nanstd(dist)
        ax.plot(frames[valid], dist[valid],
                color=color, linewidth=0.8, alpha=0.75,
                label=f"{label} (Verlauf)", zorder=2)
        ax.axhline(mean_d, color=color, linewidth=1.8, linestyle="--",
                   label=f"{label} – Ø = {mean_d:.3f} {unit}", zorder=3)
        ax.fill_between(frames, mean_d - std_d, mean_d + std_d,
                        color=color, alpha=0.10,
                        label=f"{label} – ±1σ = {std_d:.3f} {unit}")
        if valid.any():
            ax.annotate(f"{mean_d:.3f}",
                        xy=(frames[valid][-1], mean_d),
                        xytext=(5, 4), textcoords="offset points",
                        color=color, fontsize=9)
        ax2.hist(dist[valid], bins=n_bins, orientation="horizontal",
                 color=color, edgecolor="white", linewidth=0.4, alpha=0.55, label=label)
        ax2.axhline(mean_d, color=color, linewidth=1.8, linestyle="--",
                    label=f"Ø = {mean_d:.3f}")

    _draw(dist_ouellet, "#1f77b4", "Ouellet")
    if has_yang:
        _draw(dist_yang, "#ff7f0e", "Yang")

    ax.set_xlabel("Frame-Nr. [–]", fontsize=12)
    ax.set_ylabel(f"Euklidischer Abstand [{unit}]", fontsize=12)
    ax.set_title("Zeitverlauf der Abweichung (Testframes)", fontsize=11)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    ax.set_xlim(frames[0], frames[-1])
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="both", labelsize=10)

    ax2.set_xlabel("Häufigkeit [–]", fontsize=12)
    ax2.set_ylabel(f"Euklidischer Abstand [{unit}]", fontsize=12)
    ax2.set_title("Verteilung", fontsize=11)
    ax2.legend(fontsize=9, loc="upper right")
    ax2.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    ax2.tick_params(axis="both", labelsize=10)

    plt.tight_layout()
    out = os.path.join(plot_dir, f"{base_name}_center_deviation_comparison.svg")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return out


# ===========================================================================
# PLOT B: Mittelpunkt-Trajektorien
# ===========================================================================

def plot_trajectories(
    frames,
    h_x, h_y, o_x, o_y, y_x, y_y,
    base_name, plot_dir, unit="px", has_yang=True,
):
    """
    x_center(frame_nr) und y_center(frame_nr) aller drei Methoden überlagert.
    x-Achse: echte frame_nr (nicht sequentielle Position).
    Holland = rot, Ouellet = blau (--), Yang = orange (-.)
    """
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    fig.suptitle(
        f"Käfig-Mittelpunkt-Trajektorien  |  {len(frames)} Testframes\n"
        "Holland (Baseline)  |  Ouellet  |  Yang",
        fontsize=13, fontweight="bold",
    )

    for ax, (h_v, o_v, y_v, coord) in zip(
        axes,
        [(h_x, o_x, y_x, "x"), (h_y, o_y, y_y, "y")],
    ):
        ax.plot(frames, h_v, color="#d62728", linewidth=1.4, alpha=0.95,
                label="Holland (Baseline)", zorder=3)

        o_valid = ~np.isnan(o_v)
        ax.plot(frames[o_valid], o_v[o_valid],
                color="#1f77b4", linewidth=1.0, alpha=0.85,
                linestyle="--", label="Ouellet", zorder=2)

        if has_yang:
            y_valid = ~np.isnan(y_v)
            ax.plot(frames[y_valid], y_v[y_valid],
                    color="#ff7f0e", linewidth=1.0, alpha=0.85,
                    linestyle="-.", label="Yang (SAM-UNet)", zorder=2)

        ax.set_ylabel(f"{coord}_center [{unit}]", fontsize=12)
        ax.legend(fontsize=10, loc="upper right")
        ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
        ax.tick_params(axis="both", labelsize=10)

    axes[1].set_xlabel("Frame-Nr. [–]", fontsize=12)
    plt.tight_layout()
    out = os.path.join(plot_dir, f"{base_name}_trajectories.svg")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return out


# ===========================================================================
# TERMINAL-AUSGABE
# ===========================================================================

def print_comparison_table(frames, dist_ouellet, dist_yang, unit, has_yang):
    print("\n" + "=" * 62)
    print("  VERGLEICH: Centroid Deviation gegenüber Holland-Baseline")
    print(f"  Testframes: {len(frames)}  |  frame_nr {frames[0]}–{frames[-1]}")
    print("=" * 62)
    header = f"  {'Metrik':<24} {'Ouellet':>14}"
    if has_yang:
        header += f"  {'Yang':>14}"
    print(header)
    print("-" * 62)

    for label, fn in [
        ("Mittelwert",    np.nanmean),
        ("Median",        np.nanmedian),
        ("Std.-Abw.",     np.nanstd),
        ("Min",           np.nanmin),
        ("Max",           np.nanmax),
        ("Gültige Frames", lambda x: np.sum(~np.isnan(x))),
    ]:
        val_o = fn(dist_ouellet)
        fmt = ".4f" if label != "Gültige Frames" else ".0f"
        row = f"  {label:<24} {val_o:>12{fmt}} {unit if label != 'Gültige Frames' else '   '}"
        if has_yang:
            val_y = fn(dist_yang)
            row += f"  {val_y:>12{fmt}}"
        print(row)

    print("=" * 62)
    if has_yang:
        mean_o = np.nanmean(dist_ouellet)
        mean_y = np.nanmean(dist_yang)
        winner = "Ouellet" if mean_o <= mean_y else "Yang (SAM-UNet)"
        delta  = abs(mean_o - mean_y)
        print(f"  → Geringere Ø-Abweichung: {winner}  (Δ = {delta:.4f} {unit})")
    print()


# ===========================================================================
# GUI
# ===========================================================================

class ValidationGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Validierungspipeline – Holland | Ouellet | Yang")
        self.root.resizable(False, False)

        self.mat_paths  = []
        self.csv_paths  = []   # Ouellet
        self.yang_paths = []   # Yang CSV (aus mittelpunkt_csv.py: {aufnahme}_sup_run_{k}.csv)
        self.plot_dir   = tk.StringVar(value=os.path.expanduser("~/Desktop/validation_plots"))

        self._build_ui()

    # ------------------------------------------------------------------
    def _build_ui(self):
        pad = {"padx": 10, "pady": 6}

        # Titel
        tk.Label(
            self.root,
            text="Validierungspipeline\nHolland (Baseline)  |  Ouellet  |  Yang",
            font=("Helvetica", 13, "bold"), justify="center",
        ).grid(row=0, column=0, columnspan=3, pady=(14, 2))
        tk.Label(
            self.root,
            text="Masterarbeit – Danil Almahalli | TU Darmstadt PTW",
            font=("Helvetica", 10), fg="gray",
        ).grid(row=1, column=0, columnspan=3, pady=(0, 10))

        ttk.Separator(self.root, orient="horizontal").grid(
            row=2, column=0, columnspan=3, sticky="ew", padx=10
        )

        # Holland .mat
        tk.Label(self.root, text="Holland-Daten (.mat):",
                 font=("Helvetica", 11, "bold")).grid(row=3, column=0, sticky="w", **pad)
        self.mat_label = tk.Label(
            self.root, text="Keine Datei gewählt", fg="gray",
            width=46, anchor="w", relief="sunken", bg="white",
        )
        self.mat_label.grid(row=3, column=1, sticky="w", padx=(0, 6), pady=6)
        tk.Button(self.root, text="Durchsuchen...",
                  command=self._select_mat, width=13).grid(row=3, column=2, **pad)

        # Ouellet CSV
        tk.Label(self.root, text="Ouellet (.csv):",
                 font=("Helvetica", 11, "bold")).grid(row=4, column=0, sticky="w", **pad)
        self.csv_label = tk.Label(
            self.root, text="Keine Datei gewählt", fg="gray",
            width=46, anchor="w", relief="sunken", bg="white",
        )
        self.csv_label.grid(row=4, column=1, sticky="w", padx=(0, 6), pady=6)
        tk.Button(self.root, text="Durchsuchen...",
                  command=self._select_csv, width=13).grid(row=4, column=2, **pad)

        # Yang CSV
        tk.Label(self.root, text="Yang (.csv, aus mittelpunkt_csv.py):",
                 font=("Helvetica", 11, "bold")).grid(row=5, column=0, sticky="w", **pad)
        self.yang_label = tk.Label(
            self.root,
            text="Optional – leer lassen um Yang zu überspringen",
            fg="gray", width=46, anchor="w", relief="sunken", bg="white",
        )
        self.yang_label.grid(row=5, column=1, sticky="w", padx=(0, 6), pady=6)
        tk.Button(self.root, text="Durchsuchen...",
                  command=self._select_yang_csv, width=13).grid(row=5, column=2, **pad)

        # Ausgabeordner
        tk.Label(self.root, text="Ausgabeordner:",
                 font=("Helvetica", 11, "bold")).grid(row=6, column=0, sticky="w", **pad)
        tk.Entry(self.root, textvariable=self.plot_dir, width=46).grid(
            row=6, column=1, sticky="w", padx=(0, 6), pady=6)
        tk.Button(self.root, text="Durchsuchen...",
                  command=self._select_plot_dir, width=13).grid(row=6, column=2, **pad)

        # Einheit
        tk.Label(self.root, text="Einheit:",
                 font=("Helvetica", 11)).grid(row=7, column=0, sticky="w", **pad)
        self.unit_var = tk.StringVar(value="px")
        unit_frame = tk.Frame(self.root)
        unit_frame.grid(row=7, column=1, sticky="w", padx=(0, 6), pady=6)
        tk.Radiobutton(unit_frame, text="Pixel [px]",
                       variable=self.unit_var, value="px").pack(side="left")
        tk.Radiobutton(unit_frame, text="Millimeter [mm]",
                       variable=self.unit_var, value="mm").pack(side="left", padx=(12, 0))

        ttk.Separator(self.root, orient="horizontal").grid(
            row=8, column=0, columnspan=3, sticky="ew", padx=10, pady=6
        )

        self.summary_label = tk.Label(
            self.root, text="", font=("Helvetica", 10), fg="#333333", justify="left",
        )
        self.summary_label.grid(row=9, column=0, columnspan=3, sticky="w", padx=12, pady=2)

        self.progress_var = tk.DoubleVar()
        ttk.Progressbar(
            self.root, variable=self.progress_var,
            maximum=100, length=450, mode="determinate",
        ).grid(row=10, column=0, columnspan=3, padx=12, pady=6)

        self.status_label = tk.Label(
            self.root, text="", font=("Helvetica", 10), fg="#555555"
        )
        self.status_label.grid(row=11, column=0, columnspan=3, pady=2)

        self.run_btn = tk.Button(
            self.root,
            text="  Analyse starten",
            font=("Helvetica", 12, "bold"),
            bg="#1f77b4", fg="white",
            padx=20, pady=8,
            command=self._start_analysis,
        )
        self.run_btn.grid(row=12, column=0, columnspan=3, pady=(10, 16))

    # ------------------------------------------------------------------
    def _select_mat(self):
        paths = filedialog.askopenfilenames(
            title="Holland .mat Dateien auswählen",
            filetypes=[("MATLAB Dateien", "*.mat"), ("Alle Dateien", "*.*")],
        )
        if paths:
            self.mat_paths = sorted(paths)
            self._update_label(self.mat_label, self.mat_paths)
            self._update_summary()

    def _select_csv(self):
        paths = filedialog.askopenfilenames(
            title="Ouellet CSV auswählen (x_center, y_center)",
            filetypes=[("CSV Dateien", "*.csv"), ("Alle Dateien", "*.*")],
        )
        if paths:
            self.csv_paths = sorted(paths)
            self._update_label(self.csv_label, self.csv_paths)
            self._update_summary()

    def _select_yang_csv(self):
        paths = filedialog.askopenfilenames(
            title="Yang CSV auswählen (aus mittelpunkt_csv.py – Koordinaten in 1024-px)",
            filetypes=[("CSV Dateien", "*.csv"), ("Alle Dateien", "*.*")],
        )
        if paths:
            self.yang_paths = sorted(paths)
            self._update_label(self.yang_label, self.yang_paths)
            self._update_summary()

    def _select_plot_dir(self):
        path = filedialog.askdirectory(title="Ausgabeordner wählen")
        if path:
            self.plot_dir.set(path)

    @staticmethod
    def _update_label(widget, paths, prefix=""):
        n     = len(paths)
        names = ", ".join(os.path.basename(p) for p in paths[:3])
        if n > 3:
            names += f" ... (+{n-3})"
        pre = f"{prefix}: " if prefix else ""
        widget.config(text=f"{pre}{n} Datei(en): {names}", fg="black")

    def _update_summary(self):
        n_mat  = len(self.mat_paths)
        n_csv  = len(self.csv_paths)
        n_yang = len(self.yang_paths)

        if n_mat == 0 or n_csv == 0:
            self.summary_label.config(text="", fg="gray")
            return

        if n_mat != n_csv:
            self.summary_label.config(
                text=f"  ⚠ {n_mat} .mat(s) vs. {n_csv} Ouellet-CSV(s) – Anzahl ungleich!",
                fg="#cc4400",
            )
            return

        yang_line = ""
        if n_yang > 0:
            if n_yang != n_mat:
                yang_line = f"\n  ⚠ Yang: {n_yang} CSV(s) ≠ {n_mat} .mat(s)"
            else:
                yang_line = f"\n  ✓ Yang: {n_yang} CSV(s)"

        pairs = "\n".join(
            f"  Paar {i+1}: {os.path.basename(m)}  ↔  {os.path.basename(c)}"
            for i, (m, c) in enumerate(zip(self.mat_paths, self.csv_paths))
        )
        self.summary_label.config(
            text=f"{n_mat} Dateipaare:{yang_line}\n{pairs}", fg="#226622"
        )

    # ------------------------------------------------------------------
    def _start_analysis(self):
        if not self.mat_paths:
            messagebox.showerror("Fehler", "Bitte mindestens eine .mat Datei auswählen.")
            return
        if not self.csv_paths:
            messagebox.showerror("Fehler", "Bitte Ouellet-CSV auswählen.")
            return
        if len(self.mat_paths) != len(self.csv_paths):
            messagebox.showerror(
                "Fehler",
                f"Anzahl .mat ({len(self.mat_paths)}) ≠ Ouellet-CSV ({len(self.csv_paths)})."
            )
            return
        if self.yang_paths and len(self.yang_paths) != len(self.mat_paths):
            messagebox.showerror(
                "Fehler",
                f"Yang-CSVs ({len(self.yang_paths)}) ≠ .mat ({len(self.mat_paths)}).\n"
                "Gleiche Anzahl wählen oder Yang-Feld leer lassen."
            )
            return

        plot_dir = self.plot_dir.get().strip()
        if not plot_dir:
            messagebox.showerror("Fehler", "Bitte Ausgabeordner angeben.")
            return

        use_mm = self.unit_var.get() == "mm"

        self.run_btn.config(state="disabled")
        self.progress_var.set(0)
        self._set_status("Analyse läuft...")

        self._run_analysis(
            list(self.mat_paths),
            list(self.csv_paths),
            list(self.yang_paths) if self.yang_paths else None,
            plot_dir, use_mm,
        )

    # ------------------------------------------------------------------
    def _run_analysis(self, mat_paths, csv_paths, yang_paths,
                      plot_dir, use_mm):
        os.makedirs(plot_dir, exist_ok=True)
        n_pairs  = len(mat_paths)
        has_yang = yang_paths is not None
        saved    = []

        try:
            for i, (mat_path, csv_path) in enumerate(zip(mat_paths, csv_paths)):
                base = os.path.splitext(os.path.basename(mat_path))[0]
                self._set_status(f"[{i+1}/{n_pairs}] Lade Daten: {base}...")

                mat_data   = load_mat_file(mat_path)
                ouellet_df = load_csv_file(
                    csv_path, required_cols={"frame_nr", "x_center", "y_center"})

                # Yang laden (optional)
                yang_df = None
                if has_yang:
                    self._set_status(f"[{i+1}/{n_pairs}] Lade Yang-CSV...")
                    yang_df = load_csv_file(
                        yang_paths[i],
                        required_cols={"frame_nr", "x_center", "y_center"},
                    )

                # ── Kanonischer Test-Split (DD#3) – gleiche Testdateien vor dem Plot ──
                self._set_status(f"[{i+1}/{n_pairs}] Kanonischen Test-Split ermitteln...")
                test_fnrs = get_canonical_test_fnrs(mat_path)
                if test_fnrs is not None:
                    n_o_before = len(ouellet_df)
                    ouellet_df = ouellet_df[ouellet_df["frame_nr"].isin(test_fnrs)].reset_index(drop=True)
                    print(f"  [Test-Split] Ouellet: {n_o_before} -> {len(ouellet_df)} Frames "
                          f"(kanonisches Testset: {len(test_fnrs)}).")
                    if has_yang:
                        n_y_before = len(yang_df)
                        yang_df = yang_df[yang_df["frame_nr"].isin(test_fnrs)].reset_index(drop=True)
                        print(f"  [Test-Split] Yang: {n_y_before} -> {len(yang_df)} Frames "
                              f"(kanonisches Testset: {len(test_fnrs)}).")

                # Frame-Matching
                self._set_status(f"[{i+1}/{n_pairs}] Frame-Matching...")

                if has_yang:
                    frames, hu, hv, ou, ov, yu, yv, n_skip = build_aligned_arrays(
                        mat_data, ouellet_df, yang_df
                    )
                    if len(frames) == 0:
                        messagebox.showerror(
                            "Fehler",
                            "Kein einziger gemeinsamer Frame nach Matching!\n"
                            "Prüfe frame_nr-Spalten in Ouellet- und Yang-CSV."
                        )
                        return
                else:
                    # Nur Holland + Ouellet: Alignment über build_alignment_from_frame_nrs
                    alignment_o   = build_alignment_from_frame_nrs(mat_data, ouellet_df['frame_nr'].values)
                    valid_o       = get_valid_frames(alignment_o)
                    ouellet_by_fnr = ouellet_df.set_index('frame_nr')

                    frames_l, hu_l, hv_l, ou_l, ov_l = [], [], [], [], []
                    for fnr, entry in valid_o.items():
                        co = entry["cage_outer"]
                        if co is None or fnr not in ouellet_by_fnr.index:
                            continue
                        row = ouellet_by_fnr.loc[fnr]
                        if isinstance(row, pd.DataFrame):
                            row = row.iloc[0]
                        frames_l.append(fnr)
                        hu_l.append(co["cx"]); hv_l.append(co["cy"])
                        ou_l.append(float(row["x_center"])); ov_l.append(float(row["y_center"]))

                    frames = np.array(frames_l, dtype=int)
                    hu = np.array(hu_l); hv = np.array(hv_l)
                    ou = np.array(ou_l); ov = np.array(ov_l)
                    yu = np.full(len(frames), np.nan)
                    yv = np.full(len(frames), np.nan)
                    print(f"  Matching (Ouellet, {len(valid_o)} valide Holland-Frames): {len(frames)} Frames.")

                # Abweichungen von Holland
                dist_ouellet = euclidean_distance(hu, hv, ou, ov)
                dist_yang    = euclidean_distance(hu, hv, yu, yv)

                # Einheit
                scale = mat_data.pixel_to_mm if use_mm else 1.0
                unit  = "mm" if use_mm else "px"

                dist_o_plot = dist_ouellet * scale
                dist_y_plot = dist_yang    * scale
                hu_p = hu * scale;  hv_p = hv * scale
                ou_p = ou * scale;  ov_p = ov * scale
                yu_p = yu * scale;  yv_p = yv * scale

                # Terminal
                print_comparison_table(frames, dist_o_plot, dist_y_plot, unit, has_yang)

                # Plot A
                self._set_status(f"[{i+1}/{n_pairs}] Plot A: Abweichungsvergleich...")
                pA = plot_center_distance_comparison(
                    frames, dist_o_plot, dist_y_plot,
                    base, plot_dir, unit, has_yang,
                )
                saved.append(pA)

                # Plot B
                self._set_status(f"[{i+1}/{n_pairs}] Plot B: Trajektorien...")
                pB = plot_trajectories(
                    frames, hu_p, hv_p, ou_p, ov_p, yu_p, yv_p,
                    base, plot_dir, unit, has_yang,
                )
                saved.append(pB)

                self._set_progress((i + 1) / n_pairs * 100)

                mat_data.close()

            self._set_status(f"Fertig. {len(saved)} Plot(s) gespeichert:\n{plot_dir}")
            messagebox.showinfo("Abgeschlossen", f"{len(saved)} Plot(s):\n{plot_dir}")

        except KeyError as e:
            try:
                detail = f"{e}\n\nDateistruktur:\n{explore_mat(mat_paths[0])}"
            except Exception:
                detail = str(e)
            self._set_status("Strukturfehler – Feldnamen prüfen")
            messagebox.showerror("Strukturfehler", detail)

        except Exception as e:
            import traceback
            self._set_status(f"Fehler: {e}")
            messagebox.showerror("Fehler", f"{e}\n\n{traceback.format_exc()}")

        finally:
            self.root.after(0, lambda: self.run_btn.config(state="normal"))

    def _set_status(self, msg):
        self.root.after(0, lambda: self.status_label.config(text=msg))

    def _set_progress(self, val):
        self.root.after(0, lambda: self.progress_var.set(val))


# ===========================================================================
# EINSTIEGSPUNKT
# ===========================================================================

if __name__ == "__main__":
    root = tk.Tk()
    app = ValidationGUI(root)
    root.mainloop()