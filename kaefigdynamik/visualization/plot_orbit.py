"""
plot_orbit.py – Käfigorbit-Visualisierung (Teacher vs. Holland), eigenständig
================================================================================

Problem: Qualitative Visualisierung des Käfigverhaltens je Aufnahme benötigt
eine zeitaufgelöste Orbit-Darstellung (Vorhersage vs. Holland-Referenz).
Bewusst eigenständiges Skript (ein Aufruf pro Aufnahme), nicht Teil eines
Batch-Vergleichsplots über mehrere Aufnahmen.

Zwei Modi (--mode, Default "full"):

    full (Default) - unverändertes DD#74-Verhalten: EINE Methode
        (--yang-csv, i.d.R. der APMT-Teacher) vs. Holland, ALLE validen
        Frames (seit U5 aus scripts/apply/predict_centroids.py, davor
        eval_full_recording.py/DD#72 mit "_full.csv"-Namenskonvention -
        das Namensschema ist reine Konvention, load_teacher_points() liest
        jeden CSV-Pfad unabhängig vom Dateinamen). Farbverlauf über
        frame_nr (viridis) für die Vorhersage-Punkte.

    test - Supervised UND APMT vs. Holland, NUR Test-Split-Frames je
        Aufnahme (Mixed-Ansatz Split-Kontrakt, scripts/train/evaluate.py --method
        sup/apmt, T18/T19 - {kurz_id}_{method}_run{k}_perframe.csv, bereits
        auf rolle=='test' aus split_manifest.csv beschränkt + Bad-Frame-
        gefiltert). 2 Subplots nebeneinander statt einer überlagerten
        Punktwolke (links Supervised vs. Holland, rechts APMT vs. Holland,
        je feste Methodenfarbe - Supervised #1F4E79, APMT #B90F22). Holland
        bleibt wie im full-Modus ALLE validen Frames als räumlicher Kontext
        der Gesamtbahn (keine Beschränkung auf die Test-Frame-Schnittmenge).
        Keine Legende/Achsenbeschriftung/Titel (Beschriftung wird
        nachträglich in Inkscape ergänzt) - Ticks/Gitterlinien bleiben.

Koordinatenraum: Original-Bildkoordinaten [px] (0-1024) in beiden Modi -
sowohl predict_centroids.py (U5, vormals eval_full_recording.py/DD#72) als
auch scripts/train/evaluate.py (T18,
_centroid_512_to_1024()) skalieren Zentroide bereits von 512-Netzwerk-
auflösung auf Original-px zurück, identisch zum Koordinatenraum von Holland
cage_outer.x_center/y_center und x_bearing_center/y_bearing_center - alle
Größen sind dadurch direkt überlagerbar, ohne weitere Rückskalierung in
diesem Skript.

Holland-Frames: ALLE validen Frames aus EvalParams (cage_outer.x_center/
y_center sind bereits NaN/Inf-gefiltert, DD#16) - kein Split, in beiden
Modi identisch geladen. Kein frame_alignment/TIF-Verzeichnis nötig, da
Holland einheitlich grau dargestellt wird (keine Farbcodierung nach
frame_nr nötig).

Verwendung (aus Projektstamm):
    # full (Default) - wie DD#74; CSV aus scripts/apply/predict_centroids.py
    python -m kaefigdynamik.visualization.plot_orbit --recording B \\
        --yang-csv D:/Masterthesis/Ergebnisse/GMNS_.../GMNS..._centroids.csv \\
        --mat-file D:/Masterthesis/Ausgewertete_Bilder/GMNS_.../Evaluation/Data/....mat \\
        --output D:/Masterthesis/Output_Data/Ergebnisse/orbit_B.svg

    # full OHNE Holland-Referenz - neue Aufnahme ohne .mat (Anwenden-Pfad):
    # --mat-file einfach weglassen, kein Dialog, keine graue Referenz-
    # Punktwolke/kein Lagerzentrum-Marker, nur die Vorhersage-Punktwolke.
    python -m kaefigdynamik.visualization.plot_orbit --recording NeueAufnahme \\
        --yang-csv ergebnis.csv --output orbit_neu.svg

    # test - Supervised vs. APMT, nur Test-Split-Frames (T18/T19)
    python -m kaefigdynamik.visualization.plot_orbit --mode test --kurz-id C \\
        --sup-csv D:/Masterthesis/Output_Data/Yang_Algorithmus/Mixed_Ansatz/split_seed42/C_sup_run1_perframe.csv \\
        --apmt-csv D:/Masterthesis/Output_Data/Yang_Algorithmus/Mixed_Ansatz/split_seed42/C_apmt_run1_perframe.csv \\
        --mat-file D:/Masterthesis/Ausgewertete_Bilder/.../Evaluation/Data/....mat \\
        --output D:/Masterthesis/Output_Data/Ergebnisse/orbit_C_test.svg
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from tkinter import Tk, filedialog

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kaefigdynamik.io.eval_params import EvalParams

# Farbverlauf Teacher-Punkte: fixer Bereich (nicht datenabhängig), damit
# mehrere Orbit-Plots verschiedener Aufnahmen dieselbe Farbskala teilen.
_FRAME_NR_VMIN = -1500
_FRAME_NR_VMAX = 1500
_CMAP = "viridis"

_MS_TEACHER    = 6     # Käfigmittelpunkte Teacher (full-Modus) / Supervised+APMT (test-Modus)
_MS_HOLLAND    = 6     # Käfigmittelpunkte Holland
_MS_BEARING    = 120   # Lagerzentrum-Marker, deutlich größer als Scatter-Punkte
_ALPHA_HOLLAND = 0.3

# Feste Methodenfarben für --mode test (zwei überlagerte Punktwolken sind mit
# festen Farben eindeutiger lesbar als zwei Viridis-Farbverläufe übereinander).
_COLOR_SUP  = "#1F4E79"   # Supervised
_COLOR_APMT = "#B90F22"   # APMT


# ===========================================================================
# DATEN LADEN
# ===========================================================================

def load_teacher_points(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Liest frame_nr/x_center/y_center aus einer Vorhersage-CSV
    (scripts/apply/predict_centroids.py, U5; vormals eval_full_recording.py/
    DD#72 mit "_full.csv"-Namenskonvention - unerheblich, da hier jeder
    CSV-Pfad unabhängig vom Dateinamen gelesen wird). Zeilen ohne
    Mittelpunkt (leere Vorhersage-Maske -> x_center=='') werden übersprungen.

    Rückgabe: (frame_nr, x, y) - Original-Bildkoordinaten [px].
    """
    frame_nrs, xs, ys = [], [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            x_raw = row.get("x_center", "").strip()
            y_raw = row.get("y_center", "").strip()
            if not x_raw or not y_raw:
                continue
            frame_nrs.append(int(row["frame_nr"]))
            xs.append(float(x_raw))
            ys.append(float(y_raw))
    return np.array(frame_nrs, dtype=int), np.array(xs, dtype=float), np.array(ys, dtype=float)


def load_holland_points(mat_path: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """
    Liest ALLE validen Holland-Frames (kein Split) direkt aus EvalParams.

    cage_outer.x_center/y_center sind bereits NaN/Inf-gefiltert (DD#16) -
    kein frame_alignment/TIF-Verzeichnis nötig, da Holland hier einheitlich
    grau dargestellt wird (keine Farbcodierung nach frame_nr).

    Rückgabe: (x, y, bearing_center) - bearing_center = (x_bearing_center,
    y_bearing_center), der Koordinatenursprung/Außenring-Mittelpunkt.
    """
    params = EvalParams.from_mat(mat_path)
    try:
        x = np.asarray(params.cage_outer.x_center, dtype=float)
        y = np.asarray(params.cage_outer.y_center, dtype=float)
        bearing_center = params.bearing_center
    finally:
        params.close()
    return x, y, bearing_center


# ===========================================================================
# PLOT
# ===========================================================================

def plot_orbit(
    teacher_frame_nrs: np.ndarray,
    teacher_x:         np.ndarray,
    teacher_y:         np.ndarray,
    holland_x:         np.ndarray | None,
    holland_y:         np.ndarray | None,
    bearing_center:    tuple[float, float] | None,
    out_path:          Path,
    xlim:              tuple[float, float] | None = None,
    ylim:              tuple[float, float] | None = None,
) -> None:
    """
    Scatterplot: Teacher-Zentroide (Farbverlauf über frame_nr) vs.
    Holland-Referenz (einheitlich grau) + Lagerzentrum-Marker.
    Keine Verbindungslinien, kein Titel.

    holland_x/holland_y/bearing_center : None wenn keine Holland-Referenz
        vorhanden ist (--mat-file weggelassen, z.B. neue Aufnahme ohne
        .mat im Anwenden-Pfad) - dann entfallen die graue Referenz-
        Punktwolke und der Lagerzentrum-Marker, es wird ausschließlich die
        Teacher-Punktwolke (Farbverlauf über frame_nr) gezeichnet.

    xlim/ylim: optionaler manueller Zoom (--xlim/--ylim, main()) - wird VOR
    savefig() gesetzt, damit Ticks/Gitterlinien korrekt für den gezoomten
    Bereich neu berechnet werden (im Unterschied zu nachträglichem SVG-
    viewBox-Zuschneiden in Inkscape). Ohne Angabe: unverändertes
    datalim-Autoscale-Verhalten.
    """
    has_holland = holland_x is not None and holland_y is not None

    fig, ax = plt.subplots(figsize=(8, 8))

    # Holland zuerst (Hintergrund-Referenz), zorder niedriger als Teacher
    if has_holland:
        ax.scatter(holland_x, holland_y, s=_MS_HOLLAND, alpha=_ALPHA_HOLLAND,
                   color="gray", marker="o", zorder=2, rasterized=True)

    # Teacher-Punkte: Farbverlauf über frame_nr, fixer Bereich [-1500, 1500]
    sc = ax.scatter(teacher_x, teacher_y, c=teacher_frame_nrs, cmap=_CMAP,
                     vmin=_FRAME_NR_VMIN, vmax=_FRAME_NR_VMAX,
                     s=_MS_TEACHER, zorder=3, rasterized=True)

    # Lagerzentrum: großer schwarzer Marker, größer als Scatter-Punkte
    # (kommt aus Holland x_bearing_center/y_bearing_center - ohne .mat gibt
    # es keinen bekannten Koordinatenursprung, Marker entfällt).
    if bearing_center is not None:
        ax.scatter(*bearing_center, s=_MS_BEARING, color="black", marker="+",
                   linewidths=2.5, zorder=5)

    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("frame_nr")

    # Legende über Proxy-Handles: Teacher hat variable Farbe (Farbverlauf),
    # ein reales Scatter-Handle liefert dafür kein einheitliches Swatch.
    # Nur Handles für tatsächlich gezeichnete Elemente aufnehmen.
    legend_handles = []
    if has_holland:
        legend_handles.append(
            Line2D([], [], marker="o", linestyle="none", color="gray",
                   alpha=min(_ALPHA_HOLLAND + 0.3, 1.0), label="Referenz (Holland)")
        )
    legend_handles.append(
        Line2D([], [], marker="o", linestyle="none",
               color=plt.get_cmap(_CMAP)(0.5), label="Teacher (Mixed)")
    )
    if bearing_center is not None:
        legend_handles.append(
            Line2D([], [], marker="+", linestyle="none", color="black",
                   markeredgewidth=2.5, label="Lagerzentrum")
        )
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8)

    if xlim is not None and ylim is not None:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
    else:
        ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linewidth=0.4, alpha=0.5)
    ax.set_xlabel("x [px]")
    ax.set_ylabel("y [px]")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = out_path.suffix.lstrip(".").lower() or "svg"
    fig.savefig(out_path, format=fmt, bbox_inches="tight")
    plt.close(fig)


_ORBIT_PAD_FRAC = 0.05  # Puffer je Seite: 5% der Datenspannweite (max-min)


def _shared_orbit_limits(
    holland_x:      np.ndarray,
    holland_y:      np.ndarray,
    sup_x:          np.ndarray,
    sup_y:          np.ndarray,
    apmt_x:         np.ndarray,
    apmt_y:         np.ndarray,
    bearing_center: tuple[float, float],
    pad_frac:       float = _ORBIT_PAD_FRAC,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Gemeinsame quadratische Achsengrenzen für beide Subplots (Supervised/APMT),
    aus den kombinierten Daten (Holland + beide Methoden + Lagerzentrum)
    berechnet - identische Skalierung auf beiden Panels statt datalim-
    Autoscale pro Panel, damit die Amplitude zwischen Supervised und APMT
    optisch fair vergleichbar bleibt.

    Puffer: pad_frac * Datenspannweite (max-min) je Seite. Die x/y-Spannweiten
    werden danach auf ein Quadrat (max(range_x, range_y), zentriert) erweitert,
    um mit ax.set_aspect("equal") konsistent zu bleiben - ohne das würde
    matplotlibs eigene Aspect-Anpassung die hier berechneten Grenzen
    nachträglich wieder verzerren.
    """
    all_x = np.concatenate([holland_x, sup_x, apmt_x, [bearing_center[0]]])
    all_y = np.concatenate([holland_y, sup_y, apmt_y, [bearing_center[1]]])

    x_min, x_max = float(all_x.min()), float(all_x.max())
    y_min, y_max = float(all_y.min()), float(all_y.max())
    x_range = x_max - x_min
    y_range = y_max - y_min

    x_min -= pad_frac * x_range
    x_max += pad_frac * x_range
    y_min -= pad_frac * y_range
    y_max += pad_frac * y_range

    span = max(x_max - x_min, y_max - y_min) or 1.0
    cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
    return (cx - span / 2, cx + span / 2), (cy - span / 2, cy + span / 2)


def plot_orbit_test_mode(
    sup_x:          np.ndarray,
    sup_y:          np.ndarray,
    apmt_x:         np.ndarray,
    apmt_y:         np.ndarray,
    holland_x:      np.ndarray,
    holland_y:      np.ndarray,
    bearing_center: tuple[float, float],
    out_path:       Path,
    xlim:           tuple[float, float] | None = None,
    ylim:           tuple[float, float] | None = None,
) -> None:
    """
    2 Subplots nebeneinander (--mode test): links Supervised (fest #1F4E79)
    vs. Holland, rechts APMT (fest #B90F22) vs. Holland (grau, ALLE validen
    Frames als Kontext) - je + Lagerzentrum-Marker. sup_x/sup_y bzw.
    apmt_x/apmt_y sind bereits auf die Test-Split-Frames der jeweiligen
    Aufnahme beschränkt (T18/T19, scripts/train/evaluate.py-Per-Frame-CSVs) - Holland
    bleibt bewusst unbeschränkt (räumlicher Kontext der Gesamtbahn,
    User-Entscheidung).

    Keine Legende/Achsenbeschriftung/Titel (User-Entscheidung: Beschriftung
    wird nachträglich in Inkscape ergänzt) - Ticks und Gitterlinien bleiben
    als Referenz erhalten. Kein Farbverlauf über frame_nr (im Unterschied zu
    plot_orbit()) - eine feste Methodenfarbe pro Panel ist eindeutiger lesbar
    als ein Viridis-Farbverlauf. Keine Verbindungslinien.

    xlim/ylim: optionaler manueller Zoom (--xlim/--ylim, main()), identisch
    auf beiden Panels angewendet - übersteuert die automatisch berechneten
    _shared_orbit_limits(). Wird VOR savefig() gesetzt, damit Ticks/
    Gitterlinien korrekt für den gezoomten Bereich neu berechnet werden
    (im Unterschied zu nachträglichem SVG-viewBox-Zuschneiden in Inkscape).
    Ohne Angabe: automatische, gemeinsame Grenzen wie bisher.
    """
    if xlim is None or ylim is None:
        xlim, ylim = _shared_orbit_limits(
            holland_x, holland_y, sup_x, sup_y, apmt_x, apmt_y, bearing_center,
        )

    fig, (ax_sup, ax_apmt) = plt.subplots(1, 2, figsize=(16, 8))

    for ax, method_x, method_y, method_color in (
        (ax_sup, sup_x, sup_y, _COLOR_SUP),
        (ax_apmt, apmt_x, apmt_y, _COLOR_APMT),
    ):
        # Holland zuerst (Hintergrund-Referenz), zorder niedriger als die Methode
        ax.scatter(holland_x, holland_y, s=_MS_HOLLAND, alpha=_ALPHA_HOLLAND,
                   color="gray", marker="o", zorder=2, rasterized=True)

        ax.scatter(method_x, method_y, s=_MS_TEACHER, color=method_color,
                   marker="o", zorder=3, rasterized=True)

        # Lagerzentrum: großer schwarzer Marker, größer als Scatter-Punkte
        ax.scatter(*bearing_center, s=_MS_BEARING, color="black", marker="+",
                   linewidths=2.5, zorder=5)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linewidth=0.4, alpha=0.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = out_path.suffix.lstrip(".").lower() or "svg"
    fig.savefig(out_path, format=fmt, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# DATEIAUSWAHL (Fenster-Dialog)
# ===========================================================================

def _pick_file(title: str, filetypes: list[tuple[str, str]]) -> Path:
    """
    Öffnet einen Datei-Öffnen-Dialog (Tkinter), Muster identisch zu
    diagnostics/analyze_inference_ellipsefit.py::_pick_file().
    Bricht das Skript ab, wenn keine Datei ausgewählt wird.
    """
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    p = filedialog.askopenfilename(title=title, filetypes=filetypes)
    root.destroy()
    if not p:
        print("Kein Datei ausgewählt – Abbruch.")
        sys.exit(1)
    return Path(p)


_CSV_FILETYPES = [("CSV Dateien", "*.csv"), ("Alle Dateien", "*.*")]
_MAT_FILETYPES = [("MATLAB Dateien", "*.mat"), ("Alle Dateien", "*.*")]


# ===========================================================================
# EINSTIEGSPUNKT
# ===========================================================================

def main(args_list=None) -> None:
    parser = argparse.ArgumentParser(
        description="Käfigorbit-Visualisierung, eine Aufnahme pro Aufruf. "
                    "--mode full (Default): eine Methode vs. Holland, alle "
                    "validen Frames (DD#74). --mode test: Supervised + APMT "
                    "vs. Holland, nur Test-Split-Frames (T18/T19)."
    )
    parser.add_argument(
        "--mode", type=str, choices=["full", "test"], default="full",
        help="full (Default): --recording/--yang-csv, alle validen Frames. "
             "test: --kurz-id/--sup-csv/--apmt-csv, nur Test-Split-Frames.",
    )
    # ── --mode full ─────────────────────────────────────────────────────────
    parser.add_argument(
        "--recording", type=str, default=None,
        help="[--mode full] Aufnahme-Name/-Kürzel - nur für Konsolen-Logging, "
             "keine Pfadauflösung",
    )
    parser.add_argument(
        "--yang-csv", type=str, dest="yang_csv", default=None,
        help="[--mode full] Pfad zur Yang-CSV (perframe.csv, scripts/train/evaluate.py, "
             "T18/T19). Optional - ohne Flag öffnet sich ein Datei-Dialog.",
    )
    # ── --mode test ─────────────────────────────────────────────────────────
    parser.add_argument(
        "--kurz-id", type=str, dest="kurz_id", default=None,
        help="[--mode test] Mixed-Ansatz kurz_id (A-O, DD#61) - nur für "
             "Konsolen-Logging, keine Pfadauflösung",
    )
    parser.add_argument(
        "--sup-csv", type=str, dest="sup_csv", default=None,
        help="[--mode test] Pfad zur Supervised Per-Frame-Test-CSV "
             "({kurz_id}_sup_run{k}_perframe.csv, scripts/train/evaluate.py, T18)",
    )
    parser.add_argument(
        "--apmt-csv", type=str, dest="apmt_csv", default=None,
        help="[--mode test] Pfad zur APMT Per-Frame-Test-CSV "
             "({kurz_id}_apmt_run{k}_perframe.csv, scripts/train/evaluate.py, T18)",
    )
    # ── gemeinsam ────────────────────────────────────────────────────────────
    parser.add_argument(
        "--mat-file", type=str, default=None, dest="mat_file",
        help="Pfad zur evalParam.mat (Holland-Referenz). [--mode test] "
             "Pflicht - ohne Flag öffnet sich ein Datei-Dialog. [--mode full] "
             "Echt optional - ohne Flag entfällt die Holland-Referenz "
             "vollständig (kein Dialog), für neue Aufnahmen ohne .mat "
             "(Anwenden-Pfad, keine mm-Umrechnung möglich).",
    )
    parser.add_argument(
        "--output", type=str, required=True,
        help="Output-Pfad für SVG/PNG",
    )
    parser.add_argument(
        "--xlim", type=float, nargs=2, default=None, metavar=("XMIN", "XMAX"),
        help="Manueller Zoom, x-Achse [px] - übersteuert die automatische "
             "Skalierung. Nur zusammen mit --ylim wirksam.",
    )
    parser.add_argument(
        "--ylim", type=float, nargs=2, default=None, metavar=("YMIN", "YMAX"),
        help="Manueller Zoom, y-Achse [px] - übersteuert die automatische "
             "Skalierung. Nur zusammen mit --xlim wirksam.",
    )
    args = parser.parse_args(args_list)

    output = Path(args.output)
    xlim = tuple(args.xlim) if args.xlim else None
    ylim = tuple(args.ylim) if args.ylim else None

    if args.mode == "full":
        if args.recording is None:
            parser.error("--mode full benötigt --recording.")

        # --mat-file ist hier echt optional: ohne Flag KEIN Dialog, sondern
        # bewusst keine Holland-Referenz (neue Aufnahme ohne .mat).
        mat_file = None
        if args.mat_file:
            mat_file = Path(args.mat_file)
            if not mat_file.exists():
                raise FileNotFoundError(f"evalParam.mat nicht gefunden: {mat_file}")

        yang_csv = Path(args.yang_csv) if args.yang_csv else _pick_file(
            "Yang-CSV auswählen (perframe.csv, scripts/train/evaluate.py)", _CSV_FILETYPES,
        )
        if not yang_csv.exists():
            raise FileNotFoundError(f"Yang-CSV nicht gefunden: {yang_csv}")

        print(f"  Modus:        full (alle validen Frames)")
        print(f"  Aufnahme:     {args.recording}")
        print(f"  Teacher-CSV:  {yang_csv}")
        print(f"  Holland .mat: {mat_file if mat_file else '(keine - reine Vorhersage)'}")

        t_fnr, t_x, t_y = load_teacher_points(yang_csv)
        print(f"  Teacher: {len(t_fnr)} Frames mit Mittelpunkt")

        if mat_file is not None:
            h_x, h_y, bearing_center = load_holland_points(mat_file)
            print(f"  Holland: {len(h_x)} valide Frames (kein Split)")
        else:
            h_x, h_y, bearing_center = None, None, None

        plot_orbit(t_fnr, t_x, t_y, h_x, h_y, bearing_center, output, xlim=xlim, ylim=ylim)

    else:  # args.mode == "test"
        if args.kurz_id is None:
            parser.error("--mode test benötigt --kurz-id.")

        # --mat-file bleibt hier Pflicht (Holland ist der ganze Zweck von
        # --mode test) - Dialog-Fallback unverändert.
        mat_file = Path(args.mat_file) if args.mat_file else _pick_file(
            "Holland .mat auswählen", _MAT_FILETYPES,
        )
        if not mat_file.exists():
            raise FileNotFoundError(f"evalParam.mat nicht gefunden: {mat_file}")

        sup_csv = Path(args.sup_csv) if args.sup_csv else _pick_file(
            "Supervised Per-Frame-CSV auswählen ({kurz_id}_sup_run{k}_perframe.csv)",
            _CSV_FILETYPES,
        )
        apmt_csv = Path(args.apmt_csv) if args.apmt_csv else _pick_file(
            "APMT Per-Frame-CSV auswählen ({kurz_id}_apmt_run{k}_perframe.csv)",
            _CSV_FILETYPES,
        )
        if not sup_csv.exists():
            raise FileNotFoundError(f"Supervised Per-Frame-CSV nicht gefunden: {sup_csv}")
        if not apmt_csv.exists():
            raise FileNotFoundError(f"APMT Per-Frame-CSV nicht gefunden: {apmt_csv}")

        print(f"  Modus:          test (nur Test-Split-Frames)")
        print(f"  kurz_id:        {args.kurz_id}")
        print(f"  Supervised-CSV: {sup_csv}")
        print(f"  APMT-CSV:       {apmt_csv}")
        print(f"  Holland .mat:   {mat_file}")

        # load_teacher_points() ist formatgenerisch (frame_nr/x_center/y_center) -
        # identisches Schema in scripts/train/evaluate.py's Per-Frame-CSVs (T18/T19).
        _, sup_x, sup_y = load_teacher_points(sup_csv)
        print(f"  Supervised: {len(sup_x)} Test-Frames mit Mittelpunkt")

        _, apmt_x, apmt_y = load_teacher_points(apmt_csv)
        print(f"  APMT: {len(apmt_x)} Test-Frames mit Mittelpunkt")

        h_x, h_y, bearing_center = load_holland_points(mat_file)
        print(f"  Holland: {len(h_x)} valide Frames (Kontext, kein Split)")

        plot_orbit_test_mode(sup_x, sup_y, apmt_x, apmt_y, h_x, h_y, bearing_center, output,
                              xlim=xlim, ylim=ylim)

    print(f"  Orbit-Plot gespeichert: {output}")


if __name__ == "__main__":
    main()
