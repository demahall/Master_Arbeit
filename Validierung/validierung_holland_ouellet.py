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
from mat_loader.frame_alignment import build_alignment_from_frame_nrs, get_valid_frames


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
# PLOT 2: Overlay-Einzelframes (2x2 Grid, 4 Frames)
# ===========================================================================

def plot_overlay(valid_frames, mat_data, csv_by_frame_nr, base_name, plot_dir):
    """
    Plot 2: Overlay 4 gleichmäßig verteilte Frames (2x2 Grid).
    Kantenpunkte (falls verfügbar) + Holland-Ellipse + Implementierte Ellipse.
    """
    N_OV = 4
    all_fnrs     = sorted(valid_frames.keys())
    ov_idx       = np.linspace(0, len(all_fnrs) - 1, N_OV, dtype=int)
    ov_frame_nrs = [all_fnrs[i] for i in ov_idx]

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    for plot_pos, frame_nr in enumerate(ov_frame_nrs):
        ax      = axes[plot_pos // 2][plot_pos % 2]
        entry   = valid_frames[frame_nr]
        raw_idx = entry["holland_raw_idx"]
        co      = entry["cage_outer"]

        # Kantenpunkte – LazyEdgeMasks ungefiltert → Holland-Roh-Index verwenden
        if mat_data.outer_cage_edge is not None:
            rows, cols_px = extract_edge_points(mat_data.outer_cage_edge, raw_idx)
            if rows is not None and len(rows) > 0:
                ax.scatter(cols_px, rows, s=0.5, color="black", alpha=0.35,
                           label="Außenkantenpunkte", zorder=1, rasterized=True)

        # Holland-Ellipse (Zhou)
        hx = co["cx"];   hy = co["cy"]
        ha = co["a"];    hb = co["b"]
        ht = co["alpha"]  # rad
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

        self.run_btn.config(state="disabled")
        self.progress_var.set(0)
        self._set_status("Analyse läuft…")

        self._run_analysis(
            list(self.mat_paths), list(self.csv_paths), plot_dir, use_mm
        )

    # ------------------------------------------------------------------
    def _run_analysis(self, mat_paths, csv_paths, plot_dir, use_mm):
        os.makedirs(plot_dir, exist_ok=True)
        n_pairs = len(mat_paths)
        saved = []

        try:
            for i, (mat_path, csv_path) in enumerate(zip(mat_paths, csv_paths)):
                base = os.path.splitext(os.path.basename(mat_path))[0]
                self._set_status(f"[{i+1}/{n_pairs}] Lade: {base}…")

                mat_data = load_mat_file(mat_path)
                csv_df   = load_csv_file(csv_path)
                csv_by_frame_nr = csv_df.set_index('frame_nr')

                alignment = build_alignment_from_frame_nrs(mat_data, csv_df['frame_nr'].values)
                valid     = get_valid_frames(alignment)

                frame_nrs_l, hu_l, hv_l, iu_l, iv_l = [], [], [], [], []
                for fnr, entry in valid.items():
                    co = entry["cage_outer"]
                    if co is None or fnr not in csv_by_frame_nr.index:
                        continue
                    row = csv_by_frame_nr.loc[fnr]
                    if isinstance(row, pd.DataFrame):
                        row = row.iloc[0]
                    frame_nrs_l.append(fnr)
                    hu_l.append(co["cx"]); hv_l.append(co["cy"])
                    iu_l.append(float(row["x_center"])); iv_l.append(float(row["y_center"]))

                frame_nrs = np.array(frame_nrs_l, dtype=int)
                hu = np.array(hu_l); hv = np.array(hv_l)
                iu = np.array(iu_l); iv = np.array(iv_l)
                dist_px = euclidean_distance(hu, hv, iu, iv)

                scale = mat_data.pixel_to_mm if use_mm else 1.0
                unit  = "mm" if use_mm else "px"
                dist_plot = dist_px * scale

                self._set_status(f"[{i+1}/{n_pairs}] Plot 1/2: Mittelpunkt-Abstand…")
                p1 = plot_center_distance(frame_nrs, dist_plot, base, plot_dir, unit)
                saved.append(p1)
                self._set_progress((i + 0.5) / n_pairs * 100)

                self._set_status(f"[{i+1}/{n_pairs}] Plot 2/2: Overlay-Frames…")
                p2 = plot_overlay(valid, mat_data, csv_by_frame_nr, base, plot_dir)
                saved.append(p2)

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