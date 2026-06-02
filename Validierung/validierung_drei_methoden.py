"""
validierung.py – Holland | Ouellet | Yang  (3-Methoden-Vergleich)
=====================================================================
Masterarbeit – Danil Almahalli, TU Darmstadt PTW

Vergleich der Mittelpunkt-Genauigkeit auf denselben Testframes:
    Holland  → Baseline aus .mat-Datei  (alle Frames vorhanden)
    Ouellet  → CSV (alle oder nur Testframes, mit/ohne frame_nr-Spalte)
    Yang     → CSV aus export_test_centroids_csv()  (nur Testframes,
               enthält 'frame_nr'-Spalte)

Frame-Matching-Logik:
    Yang-CSV enthält 'filename' als primären Join-Key (z.B. 'frame_0001.tif').
    Darüber werden Holland und Ouellet auf dieselben Frames reduziert.
    Holland-Array-Index wird aus der Zahl im Dateinamen abgeleitet (- offset).
    Ouellet-Join erfolgt per 'filename'-Spalte; 'frame_nr' nur als Fallback
    für ältere CSVs ohne 'filename'-Spalte.

Plots:
    A) Abweichungsvergleich (Zeitverlauf + Histogramm)
    B) Mittelpunkt-Trajektorien (x und y getrennt)

Voraussetzungen:
    pip install numpy pandas matplotlib
    mat_loader.py im selben Ordner.
"""

import os
import re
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


# ===========================================================================
# DATEI-LADE-FUNKTIONEN
# ===========================================================================

def load_mat_file(mat_path) -> EvalParams:
    """Lädt evalParam.mat als EvalParams und gibt Dateistruktur auf stdout aus."""
    print(f"\n[eval_params] Struktur von {os.path.basename(mat_path)}:")
    explore_mat(mat_path)
    return EvalParams.from_mat(mat_path)


def load_csv_file(csv_path, required_cols):
    """Lädt CSV und prüft Pflicht-Spalten."""
    df = pd.read_csv(csv_path)
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV '{os.path.basename(csv_path)}' fehlt Spalten: {missing}\n"
            f"Vorhandene Spalten: {list(df.columns)}"
        )
    return df


# ===========================================================================
# FRAME-MATCHING: Holland / Ouellet / Yang auf gemeinsame Testframes
# ===========================================================================

def build_aligned_arrays(mat_data, ouellet_df, yang_df, frame_nr_offset):
    """
    Baut gemeinsame, nach filename ausgerichtete Arrays für alle drei Methoden.

    Yang-CSV enthält 'filename' als primären Anker (z.B. 'frame_0001.tif').
    Holland und Ouellet werden auf genau diese Frames reduziert.
    Der Holland-Array-Index wird aus der Zahl im Dateinamen abgeleitet.

    Parameter
    ----------
    mat_data         : dict aus load_mat_file()
    ouellet_df       : DataFrame aus Ouellet-CSV (bevorzugt 'filename'-Spalte)
    yang_df          : DataFrame aus Yang-CSV (muss 'filename' enthalten)
    frame_nr_offset  : int, 0 oder 1
                       1 → Dateinamen beginnen bei frame_0001 (Standard)
                           Holland-Index = Dateinummer - 1
                       0 → Dateinamen beginnen bei frame_0000
                           Holland-Index = Dateinummer

    Rückgabe
    --------
    frames   : np.ndarray [N]  – Dateinummern der gemeinsamen Testframes
    hu, hv   : np.ndarray [N]  – Holland x/y
    ou, ov   : np.ndarray [N]  – Ouellet x/y
    yu, yv   : np.ndarray [N]  – Yang x/y  (NaN wenn kein Mittelpunkt)
    n_skipped: int              – übersprungene Frames
    """
    n_holland = mat_data.n_frames

    # Yang-Filenames als primärer Anker
    yang_filenames = yang_df["filename"].values  # z.B. 'frame_0001.tif'

    # Ouellet: filename bevorzugen, frame_nr als Fallback für ältere CSVs
    if "filename" in ouellet_df.columns:
        ouellet_indexed = ouellet_df.set_index("filename")
        ouellet_key = "filename"
    elif "frame_nr" in ouellet_df.columns:
        ouellet_indexed = ouellet_df.set_index("frame_nr")
        ouellet_key = "frame_nr"
    else:
        ouellet_indexed = None
        ouellet_key = None

    frames_list = []
    hu_list, hv_list = [], []
    ou_list, ov_list = [], []
    yu_list, yv_list = [], []
    n_skipped = 0

    for i, fname in enumerate(yang_filenames):
        # Holland-Index aus Dateiname ableiten
        m = re.search(r'(\d+)', str(fname))
        if m is None:
            print(f"  [WARN] Keine Zahl in Dateiname '{fname}' – übersprungen.")
            n_skipped += 1
            continue
        fn = int(m.group(1))
        h_idx = fn - frame_nr_offset
        if h_idx < 0 or h_idx >= n_holland:
            print(f"  [WARN] filename={fname} → Holland-Index {h_idx} außerhalb "
                  f"[0, {n_holland-1}] – übersprungen.")
            n_skipped += 1
            continue

        # Holland
        hu_val = float(mat_data.outer_x_center[h_idx])
        hv_val = float(mat_data.outer_y_center[h_idx])

        # Ouellet – Lookup per filename (primär) oder frame_nr (Fallback)
        if ouellet_indexed is not None:
            lookup_key = fname if ouellet_key == "filename" else fn
            if lookup_key in ouellet_indexed.index:
                row_o = ouellet_indexed.loc[lookup_key]
                if isinstance(row_o, pd.DataFrame):
                    row_o = row_o.iloc[0]
                    print(f"  [WARN] filename={fname} hat mehrere Ouellet-Einträge – ersten verwendet.")
                ou_val = float(row_o["x_center"])
                ov_val = float(row_o["y_center"])
            else:
                print(f"  [WARN] filename={fname} nicht in Ouellet-CSV – NaN gesetzt.")
                ou_val = ov_val = np.nan
        else:
            o_idx = fn - frame_nr_offset
            if 0 <= o_idx < len(ouellet_df):
                row_o  = ouellet_df.iloc[o_idx]
                ou_val = float(row_o["x_center"])
                ov_val = float(row_o["y_center"])
            else:
                print(f"  [WARN] filename={fname} → Ouellet-Zeile {o_idx} "
                      f"außerhalb [0, {len(ouellet_df)-1}] – NaN gesetzt.")
                ou_val = ov_val = np.nan

        # Yang (NaN-Werte aus CSV bleiben erhalten)
        yang_row = yang_df.iloc[i]
        yu_val_raw = yang_row["x_center"]
        yv_val_raw = yang_row["y_center"]
        yu_val = float(yu_val_raw) if pd.notna(yu_val_raw) else np.nan
        yv_val = float(yv_val_raw) if pd.notna(yv_val_raw) else np.nan

        frames_list.append(fn)
        hu_list.append(hu_val);  hv_list.append(hv_val)
        ou_list.append(ou_val);  ov_list.append(ov_val)
        yu_list.append(yu_val);  yv_list.append(yv_val)

    frames = np.array(frames_list, dtype=int)
    hu = np.array(hu_list);   hv = np.array(hv_list)
    ou = np.array(ou_list);   ov = np.array(ov_list)
    yu = np.array(yu_list);   yv = np.array(yv_list)

    print(f"  Frame-Matching: {len(frames)} gemeinsame Testframes"
          f"{f', {n_skipped} uebersprungen' if n_skipped else ''}.")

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
        self.yang_paths = []   # Yang CSV (aus export_test_centroids_csv)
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
        tk.Label(self.root, text="Yang (.csv, aus evaluate.py):",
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

        # Kalibrierung
        tk.Label(self.root, text="Pixel/mm (leer = nur Pixel):",
                 font=("Helvetica", 11)).grid(row=7, column=0, sticky="w", **pad)
        self.px_mm_var = tk.StringVar(value="")
        tk.Entry(self.root, textvariable=self.px_mm_var, width=12).grid(
            row=7, column=1, sticky="w", padx=(0, 6), pady=6)

        # Frame-Nr. Offset
        tk.Label(self.root, text="Frame-Nr. startet bei:",
                 font=("Helvetica", 11)).grid(row=8, column=0, sticky="w", **pad)
        self.frame_offset_var = tk.IntVar(value=1)
        frame_offset_frame = tk.Frame(self.root)
        frame_offset_frame.grid(row=8, column=1, sticky="w", padx=(0, 6), pady=6)
        tk.Radiobutton(frame_offset_frame, text="1  (frame_0001.tif)",
                       variable=self.frame_offset_var, value=1).pack(side="left")
        tk.Radiobutton(frame_offset_frame, text="0  (frame_0000.tif)",
                       variable=self.frame_offset_var, value=0).pack(side="left", padx=(12, 0))

        ttk.Separator(self.root, orient="horizontal").grid(
            row=9, column=0, columnspan=3, sticky="ew", padx=10, pady=6
        )

        self.summary_label = tk.Label(
            self.root, text="", font=("Helvetica", 10), fg="#333333", justify="left",
        )
        self.summary_label.grid(row=10, column=0, columnspan=3, sticky="w", padx=12, pady=2)

        self.progress_var = tk.DoubleVar()
        ttk.Progressbar(
            self.root, variable=self.progress_var,
            maximum=100, length=450, mode="determinate",
        ).grid(row=11, column=0, columnspan=3, padx=12, pady=6)

        self.status_label = tk.Label(
            self.root, text="", font=("Helvetica", 10), fg="#555555"
        )
        self.status_label.grid(row=12, column=0, columnspan=3, pady=2)

        self.run_btn = tk.Button(
            self.root,
            text="  Analyse starten",
            font=("Helvetica", 12, "bold"),
            bg="#1f77b4", fg="white",
            padx=20, pady=8,
            command=self._start_analysis,
        )
        self.run_btn.grid(row=13, column=0, columnspan=3, pady=(10, 16))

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
            title="Yang CSV auswählen (aus export_test_centroids_csv)",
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

        px_per_mm = None
        if self.px_mm_var.get().strip():
            try:
                px_per_mm = float(self.px_mm_var.get().strip().replace(",", "."))
            except ValueError:
                messagebox.showerror("Fehler", "Pixel/mm muss eine Zahl sein.")
                return

        frame_nr_offset = self.frame_offset_var.get()

        self.run_btn.config(state="disabled")
        self.progress_var.set(0)
        self._set_status("Analyse läuft...")

        self._run_analysis(
            list(self.mat_paths),
            list(self.csv_paths),
            list(self.yang_paths) if self.yang_paths else None,
            plot_dir, px_per_mm, frame_nr_offset,
        )

    # ------------------------------------------------------------------
    def _run_analysis(self, mat_paths, csv_paths, yang_paths,
                      plot_dir, px_per_mm, frame_nr_offset):
        os.makedirs(plot_dir, exist_ok=True)
        n_pairs  = len(mat_paths)
        has_yang = yang_paths is not None
        saved    = []

        try:
            for i, (mat_path, csv_path) in enumerate(zip(mat_paths, csv_paths)):
                base = os.path.splitext(os.path.basename(mat_path))[0]
                self._set_status(f"[{i+1}/{n_pairs}] Lade Daten: {base}...")

                mat_data   = load_mat_file(mat_path)
                ouellet_df = load_csv_file(csv_path, required_cols={"x_center", "y_center"})

                # Yang laden (optional)
                yang_df = None
                if has_yang:
                    self._set_status(f"[{i+1}/{n_pairs}] Lade Yang-CSV...")
                    yang_df = load_csv_file(
                        yang_paths[i],
                        required_cols={"filename", "x_center", "y_center"},
                    )

                # Frame-Matching
                self._set_status(f"[{i+1}/{n_pairs}] Frame-Matching...")

                if has_yang:
                    frames, hu, hv, ou, ov, yu, yv, n_skip = build_aligned_arrays(
                        mat_data, ouellet_df, yang_df, frame_nr_offset
                    )
                    if len(frames) == 0:
                        messagebox.showerror(
                            "Fehler",
                            f"Kein einziger gemeinsamer Frame nach Matching!\n"
                            f"Prüfe frame_nr-Offset (aktuell: {frame_nr_offset}) "
                            f"und Spalten der CSVs."
                        )
                        return
                else:
                    # Nur Holland + Ouellet: sequentielles Matching
                    n_frames = min(mat_data.n_frames, len(ouellet_df))
                    frames = np.arange(n_frames)
                    hu = mat_data.outer_x_center[:n_frames]
                    hv = mat_data.outer_y_center[:n_frames]
                    ou = ouellet_df["x_center"].values[:n_frames].astype(float)
                    ov = ouellet_df["y_center"].values[:n_frames].astype(float)
                    yu = np.full(n_frames, np.nan)
                    yv = np.full(n_frames, np.nan)
                    print(f"  Sequentielles Matching: {n_frames} Frames.")

                # Abweichungen von Holland
                dist_ouellet = euclidean_distance(hu, hv, ou, ov)
                dist_yang    = euclidean_distance(hu, hv, yu, yv)

                # Einheit
                if px_per_mm is not None:
                    unit  = "mm"
                    scale = 1.0 / px_per_mm
                else:
                    unit  = "px"
                    scale = 1.0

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