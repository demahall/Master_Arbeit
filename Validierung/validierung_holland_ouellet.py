"""
validierung.py – Holland-Algorithmus vs. implementierte Methode
=====================================================================
Masterarbeit – Danil Almahalli, TU Darmstadt PTW

ÄNDERUNG gegenüber vorheriger Version:
    Alle HDF5-Hilfsfunktionen und load_mat_file() wurden in mat_loader.py
    ausgelagert. Hier wird nur noch importiert.

Starten:
    python validierung_final.py

Voraussetzungen:
    pip install scipy numpy pandas matplotlib
    mat_loader.py muss im gleichen Ordner liegen.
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
import matplotlib.gridspec as gridspec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mat_loader.eval_params import EvalParams, explore_mat


# ===========================================================================
# KONFIGURATION
# ===========================================================================


# ===========================================================================
# LADE-FUNKTIONEN
# ===========================================================================

def load_mat_file(mat_path) -> EvalParams:
    """Lädt evalParam.mat als EvalParams und gibt Dateistruktur auf stdout aus."""
    print(f"\n[eval_params] Struktur von {os.path.basename(mat_path)}:")
    explore_mat(mat_path)
    return EvalParams.from_mat(mat_path)


def load_csv_file(csv_path):
    """Lädt eine CSV-Datei der implementierten Methode, sortiert nach frame_nr."""
    df = pd.read_csv(csv_path)
    required = {"x_center", "y_center", "frame_nr"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV '{os.path.basename(csv_path)}' fehlt Spalten: {missing}\n"
            f"Vorhandene Spalten: {list(df.columns)}"
        )
    df = df.sort_values('frame_nr').reset_index(drop=True)
    return df


# ===========================================================================
# HILFSFUNKTIONEN
# ===========================================================================

def euclidean_distance(x1, y1, x2, y2):
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def extract_edge_points(edge_data, frame_idx):
    """
    Extrahiert Kantenpixel aus outerCageInnerEdge für einen Frame.

    Unterstützt:
      - LazyEdgeMasks (h5py Cell-Array mit Referenzen, jede -> sparse 1024x1024)
      - list von 2D bool arrays
      - 3D numpy array (H, W, N)
      - 2D numpy array (einzelner Frame)

    MATLAB sparse ist 1-basiert; ir-Indizes werden bereits in h5_read_edge_masks
    korrekt in 0-basiert umgerechnet (siehe dort).
    """
    if edge_data is None:
        return None, None
    try:
        # LazyEdgeMasks oder list: __getitem__ gibt 2D bool-Array zurück
        if hasattr(edge_data, "__len__") and not isinstance(edge_data, np.ndarray):
            if frame_idx >= len(edge_data):
                return None, None
            mask = edge_data[frame_idx]
            if mask is None:
                return None, None
            rows, cols = np.where(mask.astype(bool))
            return rows, cols

        if isinstance(edge_data, np.ndarray):
            if edge_data.ndim == 3:
                mask = edge_data[:, :, frame_idx].astype(bool)
            elif edge_data.ndim == 2:
                mask = edge_data.astype(bool)
            else:
                return None, None
            rows, cols = np.where(mask)
            return rows, cols

    except Exception as e:
        print(f"  [extract_edge_points] Frame {frame_idx}: {e}")
    return None, None


def ellipse_point_distances(rows, cols, cx, cy, a, b, theta):
    """
    Geometrisch genäherter Abstand Kantenpunkte → Ellipse.
    Referenz: Taubin (1991), algebraische Abstandsnäherung.
    """
    dx = cols - cx
    dy = rows - cy
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    xr =  dx * cos_t + dy * sin_t
    yr = -dx * sin_t + dy * cos_t
    r_ellipse = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)
    r_eff = np.sqrt(a * b)           # geometrisches Mittel der Halbachsen
    return np.abs(r_ellipse - 1.0) * r_eff


def circle_point_distances(rows, cols, cx, cy, radius):
    """Abstand Kantenpunkte → Kreis."""
    return np.abs(np.sqrt((cols - cx) ** 2 + (rows - cy) ** 2) - radius)


def get_impl_row(csv_by_frame_nr, frame_nr):
    """Holt eine Zeile aus der CSV anhand frame_nr (signed int)."""
    try:
        row = csv_by_frame_nr.loc[frame_nr]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        return row
    except KeyError:
        return None


# ===========================================================================
# PLOT 1: Mittelpunkt-Abstand (Zeitverlauf + Histogramm)
# ===========================================================================

def plot_center_distance(frames, distances, base_name, plot_dir, unit="px"):
    mean_d   = np.nanmean(distances)
    median_d = np.nanmedian(distances)
    std_d    = np.nanstd(distances)

    fig, axes = plt.subplots(
        1, 2, figsize=(16, 6),
        gridspec_kw={"width_ratios": [2.5, 1]},
    )
    fig.suptitle(
        f"Mittelpunkt-Vergleich: Holland-Algorithmus vs. Implementierte Methode\n",
        fontsize=13, fontweight="bold",
    )

    # -- Zeitverlauf --
    ax = axes[0]
    ax.plot(frames, distances,
            color="#1f77b4", linewidth=0.8, alpha=0.85,
            label="Euklidischer Abstand", zorder=2)
    ax.axhline(mean_d, color="#d62728", linewidth=1.8, linestyle="--",
               label=f"Mittelwert = {mean_d:.3f} {unit}", zorder=3)
    ax.axhline(median_d, color="#2ca02c", linewidth=1.8, linestyle="-.",
               label=f"Median = {median_d:.3f} {unit}", zorder=3)
    ax.fill_between(frames,
                    mean_d - std_d, mean_d + std_d,
                    color="#d62728", alpha=0.12,
                    label=f"±1σ = {std_d:.3f} {unit}")
    ax.annotate(f"{mean_d:.3f}", xy=(frames[-1], mean_d),
                xytext=(5, 4), textcoords="offset points",
                color="#d62728", fontsize=9)
    ax.annotate(f"{median_d:.3f}", xy=(frames[-1], median_d),
                xytext=(5, -12), textcoords="offset points",
                color="#2ca02c", fontsize=9)
    ax.set_xlabel("Frame-Nr. [–]", fontsize=12)
    ax.set_ylabel(f"Euklidischer Abstand [{unit}]", fontsize=12)
    ax.set_title("Zeitverlauf", fontsize=11)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    ax.set_xlim(frames[0], frames[-1])
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="both", labelsize=10)

    # -- Histogramm (horizontal, gleiche y-Achse wie Zeitverlauf) --
    ax2 = axes[1]
    n_bins = min(50, max(10, len(distances) // 20))
    ax2.hist(distances[~np.isnan(distances)],
             bins=n_bins, orientation="horizontal",
             color="#1f77b4", edgecolor="white", linewidth=0.4, alpha=0.85)
    ax2.axhline(mean_d, color="#d62728", linewidth=1.8, linestyle="--",
                label=f"Mittelwert = {mean_d:.3f} {unit}")
    ax2.axhline(median_d, color="#2ca02c", linewidth=1.8, linestyle="-.",
                label=f"Median = {median_d:.3f} {unit}")
    ax2.set_xlabel("Häufigkeit [–]", fontsize=12)
    ax2.set_ylabel(f"Euklidischer Abstand [{unit}]", fontsize=12)
    ax2.set_title("Verteilung", fontsize=11)
    ax2.legend(fontsize=9, loc="upper right")
    ax2.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    ax2.tick_params(axis="both", labelsize=10)
    plt.tight_layout()
    out = os.path.join(plot_dir, f"{base_name}_center_distance.svg")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return out


# ===========================================================================
# PLOT 2a: RMSE-Verlauf
# PLOT 2b: Overlay-Einzelframes (2x2 Grid, 4 Frames)
# ===========================================================================

def compute_rmse(frame_nrs, mat_data, csv_by_frame_nr, n_rmse_samples):
    """
    Berechnet RMSE für n_rmse_samples gleichmäßig verteilte Frames.
    Gibt (sample_frame_nrs, sample_h_positions, rmse_holland, rmse_impl) zurück.

    frame_nrs       : signed-integer Frame-Nummern (x-Achse, Ouellet-Lookup-Key)
    sample_h_positions : 0-basierte Holland-Array-Positionen (für mat_data-Zugriff)
    """
    n_frames    = len(frame_nrs)
    samples_pos = np.linspace(0, n_frames - 1, min(n_rmse_samples, n_frames), dtype=int)
    sample_frame_nrs   = frame_nrs[samples_pos]
    rmse_holland = np.full(len(samples_pos), np.nan)
    rmse_methode = np.full(len(samples_pos), np.nan)

    for i, pos in enumerate(samples_pos):
        frame_nr = frame_nrs[pos]
        # LazyEdgeMasks ist ungefiltert → Original-Index aus valid_frame_indices holen
        edge_idx = int(mat_data.valid_frame_indices[pos]) if pos < len(mat_data.valid_frame_indices) else pos
        rows, cols_px = extract_edge_points(mat_data.outer_cage_edge, edge_idx)
        if rows is None or len(rows) == 0:
            continue

        hx = mat_data.cage_outer.x_center[pos]
        hy = mat_data.cage_outer.y_center[pos]
        ha = mat_data.cage_outer.a[pos]
        hb = mat_data.cage_outer.b[pos]
        ht = mat_data.cage_outer.alpha[pos]
        d_h = ellipse_point_distances(rows, cols_px, hx, hy, ha, hb, ht)
        rmse_holland[i] = np.sqrt(np.mean(d_h ** 2))

        row_impl = get_impl_row(csv_by_frame_nr, frame_nr)
        if row_impl is None:
            continue
        cu = float(row_impl["x_center"])
        cv = float(row_impl["y_center"])
        a  = float(row_impl["a"])
        b  = float(row_impl["b"])
        th = float(row_impl["angle_deg"]) * np.pi / 180.0
        d_i = ellipse_point_distances(rows, cols_px, cu, cv, a, b, th)
        rmse_methode[i] = np.sqrt(np.mean(d_i ** 2))

    return sample_frame_nrs, samples_pos, rmse_holland, rmse_methode


def plot_rmse(samples_frames, samples_frames_holland, samples_frames_methode, base_name, plot_dir,
              n_samples_frames, unit="px"):
    """
    Plot 2a: RMSE-Zeitverlauf Holland vs. Implementierte Methode.
    """
    mean_h = np.nanmean(samples_frames_holland)
    mean_i = np.nanmean(samples_frames_methode)

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.suptitle(
        f" Fit-Qualität: Holland-Algorithmus und Implementierte Methode\n"
        f"Kontur gegen Außenkantenpunkte (RMSE), ausgewertet über {n_samples_frames} Frames",
        fontsize=13, fontweight="bold",
    )

    ax.plot(samples_frames, samples_frames_holland,
            color="#d62728", linewidth=1.2, alpha=0.85,
            marker="o", markersize=4,
            label="Holland-Algorithmus (Zhou-Ellipse)")
    ax.plot(samples_frames, samples_frames_methode,
            color="#1f77b4", linewidth=1.2, alpha=0.85,
            marker="s", markersize=4,
            label="Implementierte Methode (Ellipse)")

    ax.axhline(mean_h, color="#d62728", linewidth=1.5, linestyle="--",
               label=f"Mittelwert Holland = {mean_h:.3f} {unit}")
    ax.axhline(mean_i, color="#1f77b4", linewidth=1.5, linestyle="-.",
               label=f"Mittelwert Impl. = {mean_i:.3f} {unit}")

    ax.set_xlabel("Frame-Nr. [–]", fontsize=12)
    ax.set_ylabel(f"RMSE der Außenkantenpunkte [{unit}]", fontsize=12)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    ax.set_xlim(samples_frames[0], samples_frames[-1])
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="both", labelsize=11)

    plt.tight_layout()
    out = os.path.join(plot_dir, f"{base_name}_rmse.svg")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return out


def plot_overlay(sample_frame_nrs, sample_h_positions, mat_data, csv_by_frame_nr,
                 base_name, plot_dir):
    """
    Plot 2b: Overlay 4 gleichmäßig verteilte Frames (2x2 Grid).
    Kantenpunkte + Holland-Kreis + Implementierte Ellipse.

    sample_frame_nrs   : signed frame-nrs (für Titel + Ouellet-Lookup)
    sample_h_positions : 0-basierte Holland-Array-Positionen (für mat_data-Zugriff)
    """
    N_OV = 4
    ov_idx    = np.linspace(0, len(sample_frame_nrs) - 1, N_OV, dtype=int)
    ov_frame_nrs = [int(sample_frame_nrs[i]) for i in ov_idx]
    ov_h_pos     = [int(sample_h_positions[i]) for i in ov_idx]

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    for plot_pos, (frame_nr, h_pos) in enumerate(zip(ov_frame_nrs, ov_h_pos)):
        ax = axes[plot_pos // 2][plot_pos % 2]

        # Kantenpunkte – LazyEdgeMasks ungefiltert → Original-Index verwenden
        edge_idx = int(mat_data.valid_frame_indices[h_pos]) if h_pos < len(mat_data.valid_frame_indices) else h_pos
        rows, cols_px = extract_edge_points(mat_data.outer_cage_edge, edge_idx)
        if rows is not None and len(rows) > 0:
            ax.scatter(cols_px, rows, s=0.5, color="black", alpha=0.35,
                       label="Außenkantenpunkte", zorder=1, rasterized=True)

        # Holland-Ellipse (Zhou)
        hx = mat_data.cage_outer.x_center[h_pos]
        hy = mat_data.cage_outer.y_center[h_pos]
        ha = mat_data.cage_outer.a[h_pos]
        hb = mat_data.cage_outer.b[h_pos]
        ht = mat_data.cage_outer.alpha[h_pos]
        t_h = np.linspace(0, 2 * np.pi, 360)
        xe_h = hx + ha * np.cos(t_h) * np.cos(ht) - hb * np.sin(t_h) * np.sin(ht)
        ye_h = hy + ha * np.cos(t_h) * np.sin(ht) + hb * np.sin(t_h) * np.cos(ht)
        ax.plot(xe_h, ye_h,
                color="#d62728", linewidth=2.0, label="Holland-Algorithmus (Zhou-Ellipse)", zorder=3)
        ax.plot(hx, hy, "x", color="#d62728", markersize=10, markeredgewidth=2, zorder=4)

        # Implementierte Ellipse
        row_impl = get_impl_row(csv_by_frame_nr, frame_nr)
        if row_impl is not None:
            cu = float(row_impl["x_center"])
            cv = float(row_impl["y_center"])
            a  = float(row_impl["a"])
            b  = float(row_impl["b"])
            th = float(row_impl["angle_deg"]) * np.pi / 180.0
            t_e = np.linspace(0, 2 * np.pi, 360)
            xe = cu + a * np.cos(t_e) * np.cos(th) - b * np.sin(t_e) * np.sin(th)
            ye = cv + a * np.cos(t_e) * np.sin(th) + b * np.sin(t_e) * np.cos(th)
            ax.plot(xe, ye, color="#1f77b4", linewidth=2.0,
                    label="Implementierte Methode (Ellipse)", zorder=3)
            ax.plot(cu, cv, "+", color="#1f77b4", markersize=10, markeredgewidth=2, zorder=4)

        ax.set_xlim(0, 1024)
        ax.set_ylim(1024, 0)
        ax.set_aspect("equal")
        ax.set_title(f"Frame {frame_nr}", fontsize=12, fontweight="bold")
        ax.set_xlabel("u [px]", fontsize=11)
        ax.set_ylabel("v [px]", fontsize=11)
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
        ax.legend(fontsize=9, loc="upper left", markerscale=8, scatterpoints=1)

    plt.tight_layout()
    out = os.path.join(plot_dir, f"{base_name}_overlay.svg")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return out


# ===========================================================================
# GUI
# ===========================================================================

class ValidationGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Validierungspipeline – Holland vs. Implementierte Methode")
        self.root.resizable(False, False)

        self.mat_paths = []
        self.csv_paths = []
        self.plot_dir  = tk.StringVar(value=os.path.expanduser("~/Desktop/validation_plots"))

        self._build_ui()

    # ------------------------------------------------------------------
    def _build_ui(self):
        pad = {"padx": 10, "pady": 6}

        # Titel
        tk.Label(
            self.root,
            text="Validierungspipeline\nHolland-Algorithmus  ↔  Implementierte Methode",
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

        # -- .mat Auswahl --
        tk.Label(self.root, text="Holland-Daten (.mat):",
                 font=("Helvetica", 11, "bold")).grid(row=3, column=0, sticky="w", **pad)
        self.mat_label = tk.Label(
            self.root, text="Keine Datei gewählt", fg="gray",
            width=46, anchor="w", relief="sunken", bg="white",
        )
        self.mat_label.grid(row=3, column=1, sticky="w", padx=(0, 6), pady=6)
        tk.Button(self.root, text="Durchsuchen…",
                  command=self._select_mat, width=13).grid(row=3, column=2, **pad)

        # -- CSV Auswahl --
        tk.Label(self.root, text="Implementierung (.csv):",
                 font=("Helvetica", 11, "bold")).grid(row=4, column=0, sticky="w", **pad)
        self.csv_label = tk.Label(
            self.root, text="Keine Datei gewählt", fg="gray",
            width=46, anchor="w", relief="sunken", bg="white",
        )
        self.csv_label.grid(row=4, column=1, sticky="w", padx=(0, 6), pady=6)
        tk.Button(self.root, text="Durchsuchen…",
                  command=self._select_csv, width=13).grid(row=4, column=2, **pad)

        # -- Ausgabeordner --
        tk.Label(self.root, text="Ausgabeordner:",
                 font=("Helvetica", 11, "bold")).grid(row=5, column=0, sticky="w", **pad)
        tk.Entry(self.root, textvariable=self.plot_dir, width=46).grid(
            row=5, column=1, sticky="w", padx=(0, 6), pady=6)
        tk.Button(self.root, text="Durchsuchen…",
                  command=self._select_plot_dir, width=13).grid(row=5, column=2, **pad)

        # -- Einheit --
        tk.Label(self.root, text="Einheit:",
                 font=("Helvetica", 11)).grid(row=6, column=0, sticky="w", **pad)
        self.unit_var = tk.StringVar(value="px")
        unit_frame = tk.Frame(self.root)
        unit_frame.grid(row=6, column=1, sticky="w", padx=(0, 6), pady=6)
        tk.Radiobutton(unit_frame, text="Pixel [px]",
                       variable=self.unit_var, value="px").pack(side="left")
        tk.Radiobutton(unit_frame, text="Millimeter [mm]",
                       variable=self.unit_var, value="mm").pack(side="left", padx=(12, 0))

        # -- Anzahl Frames fuer RMSE --
        tk.Label(self.root, text="Anzahl Frames für RMSE-Auswertung:",
                 font=("Helvetica", 11)).grid(row=7, column=0, sticky="w", **pad)
        self.n_frames_samples_var = tk.StringVar(value="10")
        tk.Entry(self.root, textvariable=self.n_frames_samples_var, width=12).grid(
            row=7, column=1, sticky="w", padx=(0, 6), pady=6)
        tk.Label(self.root, text="(gleichmäßig verteilt)",
                 font=("Helvetica", 9), fg="gray").grid(row=7, column=2, sticky="w")

        ttk.Separator(self.root, orient="horizontal").grid(
            row=8, column=0, columnspan=3, sticky="ew", padx=10, pady=6
        )

        # -- Dateipaare Zusammenfassung --
        self.summary_label = tk.Label(
            self.root, text="", font=("Helvetica", 10), fg="#333333", justify="left",
        )
        self.summary_label.grid(row=9, column=0, columnspan=3, sticky="w", padx=12, pady=2)

        # -- Fortschritt --
        self.progress_var = tk.DoubleVar()
        ttk.Progressbar(
            self.root, variable=self.progress_var,
            maximum=100, length=450, mode="determinate",
        ).grid(row=10, column=0, columnspan=3, padx=12, pady=6)

        self.status_label = tk.Label(
            self.root, text="", font=("Helvetica", 10), fg="#555555"
        )
        self.status_label.grid(row=11, column=0, columnspan=3, pady=2)

        # -- Start-Button --
        self.run_btn = tk.Button(
            self.root,
            text="▶  Analyse starten",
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
            n = len(self.mat_paths)
            names = ", ".join(os.path.basename(p) for p in self.mat_paths[:3])
            if n > 3:
                names += f" … (+{n - 3})"
            self.mat_label.config(text=f"{n} Datei(en): {names}", fg="black")
            self._update_summary()

    def _select_csv(self):
        paths = filedialog.askopenfilenames(
            title="Implementierung CSV Dateien auswählen",
            filetypes=[("CSV Dateien", "*.csv"), ("Alle Dateien", "*.*")],
        )
        if paths:
            self.csv_paths = sorted(paths)
            n = len(self.csv_paths)
            names = ", ".join(os.path.basename(p) for p in self.csv_paths[:3])
            if n > 3:
                names += f" … (+{n - 3})"
            self.csv_label.config(text=f"{n} Datei(en): {names}", fg="black")
            self._update_summary()

    def _select_plot_dir(self):
        path = filedialog.askdirectory(title="Ausgabeordner für Plots wählen")
        if path:
            self.plot_dir.set(path)

    def _update_summary(self):
        n_mat = len(self.mat_paths)
        n_csv = len(self.csv_paths)
        if n_mat > 0 and n_csv > 0:
            if n_mat != n_csv:
                self.summary_label.config(
                    text=f"⚠  {n_mat} .mat-Datei(en) und {n_csv} CSV-Datei(en) – "
                         f"Anzahl stimmt nicht überein!",
                    fg="#cc4400",
                )
            else:
                pairs = "\n".join(
                    f"  Paar {i+1}: {os.path.basename(m)}  ↔  {os.path.basename(c)}"
                    for i, (m, c) in enumerate(zip(self.mat_paths, self.csv_paths))
                )
                self.summary_label.config(
                    text=f"{n_mat} Dateipaare erkannt:\n{pairs}", fg="#226622"
                )
        else:
            self.summary_label.config(text="", fg="gray")

    # ------------------------------------------------------------------
    def _start_analysis(self):
        if not self.mat_paths:
            messagebox.showerror("Fehler", "Bitte mindestens eine .mat Datei auswählen.")
            return
        if not self.csv_paths:
            messagebox.showerror("Fehler", "Bitte mindestens eine CSV Datei auswählen.")
            return
        if len(self.mat_paths) != len(self.csv_paths):
            messagebox.showerror(
                "Fehler",
                f"Anzahl .mat ({len(self.mat_paths)}) ≠ CSV ({len(self.csv_paths)}).\n"
                "Bitte gleiche Anzahl auswählen. Paarung erfolgt alphabetisch.",
            )
            return

        plot_dir = self.plot_dir.get().strip()
        if not plot_dir:
            messagebox.showerror("Fehler", "Bitte Ausgabeordner angeben.")
            return

        use_mm = self.unit_var.get() == "mm"

        n_frames_samples_str = self.n_frames_samples_var.get().strip()

        if n_frames_samples_str:
            try:
                n_frames_samples = max(2, int(n_frames_samples_str))
            except ValueError:
                messagebox.showerror("Fehler", "Anzahl Frames muss eine ganze Zahl sein.")
                return

        self.run_btn.config(state="disabled")
        self.progress_var.set(0)
        self._set_status("Analyse läuft…")

        self._run_analysis(
            list(self.mat_paths), list(self.csv_paths), plot_dir, use_mm, n_frames_samples
        )

    # ------------------------------------------------------------------
    def _run_analysis(self, mat_paths, csv_paths, plot_dir, use_mm, n_frames_samples):
        os.makedirs(plot_dir, exist_ok=True)
        n_pairs = len(mat_paths)
        saved = []

        try:
            for i, (mat_path, csv_path) in enumerate(zip(mat_paths, csv_paths)):
                base = os.path.splitext(os.path.basename(mat_path))[0]
                self._set_status(f"[{i+1}/{n_pairs}] Lade: {base}…")

                mat_data = load_mat_file(mat_path)
                csv_df   = load_csv_file(csv_path)          # bereits nach frame_nr sortiert
                csv_by_frame_nr = csv_df.set_index('frame_nr')

                # CSV auf valide Holland-Frames beschränken (valid_frame_indices = 0-basierte
                # Positionen in der sortierten Sequenz, die NaN/Inf-frei sind).
                valid_idx     = mat_data.valid_frame_indices
                valid_in_csv  = valid_idx[valid_idx < len(csv_df)]
                csv_valid     = csv_df.iloc[valid_in_csv].reset_index(drop=True)

                n_common  = min(len(mat_data.cage_outer.x_center), len(csv_valid))
                frame_nrs = csv_valid['frame_nr'].values[:n_common]  # signed ints: x-Achse

                hu = mat_data.cage_outer.x_center[:n_common]
                hv = mat_data.cage_outer.y_center[:n_common]
                iu = csv_valid["x_center"].values[:n_common]
                iv = csv_valid["y_center"].values[:n_common]
                dist_px = euclidean_distance(hu, hv, iu, iv)

                scale = mat_data.pixel_to_mm if use_mm else 1.0
                unit  = "mm" if use_mm else "px"
                dist_plot = dist_px * scale

                self._set_status(f"[{i+1}/{n_pairs}] Plot 1/2: Mittelpunkt-Abstand…")
                p1 = plot_center_distance(frame_nrs, dist_plot, base, plot_dir, unit)
                saved.append(p1)
                self._set_progress((i + 0.5) / n_pairs * 100)

                if mat_data.outer_cage_edge is not None:
                    self._set_status(f"[{i+1}/{n_pairs}] RMSE berechnen ({n_frames_samples} Frames)…")
                    sample_frame_nrs, sample_h_pos, rmse_h_px, rmse_i_px = compute_rmse(
                        frame_nrs, mat_data, csv_by_frame_nr, n_frames_samples)
                    rmse_h_plot = rmse_h_px * scale
                    rmse_i_plot = rmse_i_px * scale

                    self._set_status(f"[{i+1}/{n_pairs}] Plot 2a: RMSE-Verlauf…")
                    p2a = plot_rmse(sample_frame_nrs, rmse_h_plot, rmse_i_plot,
                                    base, plot_dir, n_frames_samples, unit)
                    saved.append(p2a)

                    self._set_status(f"[{i+1}/{n_pairs}] Plot 2b: Overlay-Frames…")
                    p2b = plot_overlay(sample_frame_nrs, sample_h_pos,
                                       mat_data, csv_by_frame_nr, base, plot_dir)
                    saved.append(p2b)
                else:
                    self._set_status("⚠ outerCageInnerEdge nicht verfügbar – Plot 2 übersprungen.")

                self._set_progress((i + 1) / n_pairs * 100)

                mat_data.close()

            self._set_status(f"✓ Fertig. {len(saved)} Plot(s) gespeichert in:\n{plot_dir}")
            messagebox.showinfo(
                "Analyse abgeschlossen",
                f"{len(saved)} Plot(s) gespeichert in:\n{plot_dir}",
            )

        except KeyError as e:
            # Feldname nicht gefunden → Dateistruktur automatisch ausgeben
            try:
                current_mat = mat_paths[0]  # letzte bekannte Datei
                struct_info = explore_mat(current_mat)
                detail = f"{e}\n\nDateistruktur der .mat Datei:\n{struct_info}"
            except Exception:
                detail = str(e)
            self._set_status(f"✗ Strukturfehler – Feldnamen prüfen")
            messagebox.showerror("Strukturfehler", detail)

        except Exception as e:
            self._set_status(f"✗ Fehler: {e}")
            messagebox.showerror("Fehler", str(e))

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