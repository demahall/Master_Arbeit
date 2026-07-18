"""
plot_results.py – Ergebnisvisualisierung: Yang vs. Ouellet vs. Holland
=======================================================================
Eingabe:
    yang_bewertungsmatrix.csv   (aggregate_yang.py )
    ouellet_bewertungsmatrix.csv (aggregate_ouellet.py)
    yang_eval_run{k}_perframe.csv  (run_yang_eval.py  )
    {aufnahme}_ergebnisse.csv   (Ouellet batch_pipeline.py)
    evalParam.mat               (Holland Ground-Truth, je Aufnahme)

Ausgabe:
    merged_results.csv
    plot1_centroid_boxplot.svg
    plot2_yang_repeatability.tex
    plot3_cage_orbit.svg

Verwendung (aus Projektstamm):
    # Standard: Mittel über Run 1–3 (bisheriges Verhalten)
    python -m Validierung.plot_results

    # Nur Run 2 für den Orbit
    python -m Validierung.plot_results --orbit_run 2

    # Run 1, explizite Aufnahmen
    python -m Validierung.plot_results --orbit_run 1 --orbit_recordings GMNL_127N_6-5k_noAir_001_OK GMNL_127N_6-5k_Air_001_OK


Frame-Matching (Plot 1 + Plot 3):
    Yang per-Frame-CSV frame_nrs = Anker (für Source: nur Test-Split-Frames,
    für Target: alle validen Frames). Ouellet wird auf dieselben Frames gefiltert
    (status=ok). Holland über build_frame_alignment. Intersection aller drei
    Quellen + alle 3 Yang-Läufe = gemeinsame Basis für Boxplot-Vergleich.
"""

from __future__ import annotations

import sys
import csv
import math
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import (BASE_DIR, BASE_TIF_DIR, MASK_DIR,
                   SOURCE_RECORDING, TARGET_RECORDINGS,
                   get_output_dir, load_mat_from_data_subfolder)
from mat_loader.frame_alignment import build_frame_alignment

# ── Pfade ─────────────────────────────────────────────────────────────────────
_ERGEBNISSE_DIR   = BASE_DIR / "Output_Data" / "Ergebnisse"
_YANG_AGG_CSV     = MASK_DIR / "yang_bewertungsmatrix.csv"
_OUELLET_AGG_CSV  = _ERGEBNISSE_DIR / "ouellet_bewertungsmatrix.csv"

# ── Aufnahmereihenfolge & Labels ───────────────────────────────────────────────
_ALL_RECORDINGS = [SOURCE_RECORDING] + list(TARGET_RECORDINGS)
_L2S_TRANSFER   = "GMNS_6_5k_127N_noAir_norattle_001_OK"

_SHORT = {
    "GMNL_127N_6-5k_noAir_001_OK":          "L 127N\n6.5k,no Air (Source)",
    "GMNS_6_5k_127N_noAir_norattle_001_OK":  "S 127N\n6.5k,no Air",
    "GMNL_127N_6-5k_Air_001_OK":             "L 127N\n6.5k+Air",
    "GMNS_6_5k_127N_withAir_tickle_001_OK":  "S 127N\n6.5k+Air+Rasseln",
    "GMNS_6_5k_221_noAir_001_OK":            "S 221N\n6.5k,no Air",
    "GMNS_6_5k_221_withAir_001_OK":          "S 221N\n6.5k+Air",
    "GMNL_127N_7-5k_Air_001_OK":             "L 127N\n7.5k+Air",
}

# ── Farben ────────────────────────────────────────────────────────────────────
_C_YANG    = "#0396ff"
_C_OUELLET = "#ff7b07"
_C_HOLLAND = "#9B0909"

# ── Matplotlib-Stil ───────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":    "serif",
    "font.size":      10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi":     150,
})


# ===========================================================================
# ABSCHNITT 1 – Aggregierte CSVs laden
# ===========================================================================

def _sf(s, default: float = float("nan")) -> float:
    """safe float: '' und NaN → default."""
    try:
        v = float(s)
        return default if (v != v) else v
    except (ValueError, TypeError):
        return default


def load_yang_agg(path: Path) -> dict[str, dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Yang-Bewertungsmatrix nicht gefunden: {path}\n"
            "Zuerst: python -m Validierung.aggregate_yang"
        )
    out = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rec = row.get("recording", "").strip()
            if rec:
                out[rec] = row
    print(f"  Yang-Aggregat: {len(out)} Aufnahmen aus {path.name}")
    return out


def load_ouellet_agg(path: Path) -> dict[str, dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Ouellet-Bewertungsmatrix nicht gefunden: {path}\n"
            "Zuerst: python -m Validierung.aggregate_ouellet"
        )
    out = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rec = row.get("recording", "").strip()
            if rec:
                out[rec] = row
    print(f"  Ouellet-Aggregat: {len(out)} Aufnahmen aus {path.name}")
    return out


# ===========================================================================
# ABSCHNITT 2 – Merge + Ranking → merged_results.csv
# ===========================================================================

def build_merged(
    yang: dict[str, dict],
    ouellet: dict[str, dict],
) -> list[dict]:
    """
    Joinent Yang + Ouellet auf recording.
    rank_score = avg(centroid_dev_mm_avg_yang, centroid_dev_mm_avg_ouellet).
    best_worst_rank: 1 = bester (niedrigster Fehler), 7 = schlechtester.
    """
    rows = []
    for rec in _ALL_RECORDINGS:
        y = yang.get(rec)
        o = ouellet.get(rec)
        if y is None or o is None:
            src = "Yang" if y is None else "Ouellet"
            print(f"  [WARN] {rec}: fehlt in {src}-CSV -> nicht in merged_results")
            continue
        y_mm = _sf(y.get("centroid_dev_mm_avg", ""))
        o_mm = _sf(o.get("centroid_dev_mm_avg", ""))
        vals = [v for v in (y_mm, o_mm) if not math.isnan(v)]
        rank_score = float(np.mean(vals)) if vals else float("nan")
        rows.append({
            "recording":                    rec,
            "n_frames_yang":                y.get("n_frames", ""),
            "n_frames_ouellet":             o.get("n_frames", ""),
            "centroid_dev_mm_avg_yang":     y.get("centroid_dev_mm_avg", ""),
            "centroid_dev_mm_global_min_yang": y.get("centroid_dev_mm_global_min", ""),
            "centroid_dev_mm_global_max_yang": y.get("centroid_dev_mm_global_max", ""),
            "centroid_dev_mm_avg_ouellet":  o.get("centroid_dev_mm_avg", ""),
            "centroid_dev_mm_min_ouellet":  o.get("centroid_dev_mm_min", ""),
            "centroid_dev_mm_max_ouellet":  o.get("centroid_dev_mm_max", ""),
            "rank_score":    f"{rank_score:.6f}" if not math.isnan(rank_score) else "",
            "best_worst_rank": 0,
        })

    # Ränge vergeben (1 = bester)
    scored = [(i, _sf(r["rank_score"])) for i, r in enumerate(rows)]
    for rank, (i, _) in enumerate(sorted(scored, key=lambda t: (math.isnan(t[1]), t[1])), start=1):
        rows[i]["best_worst_rank"] = rank

    return rows


def save_merged(merged: list[dict], path: Path) -> None:
    cols = [
        "recording", "n_frames_yang", "n_frames_ouellet",
        "centroid_dev_mm_avg_yang",
        "centroid_dev_mm_global_min_yang", "centroid_dev_mm_global_max_yang",
        "centroid_dev_mm_avg_ouellet",
        "centroid_dev_mm_min_ouellet", "centroid_dev_mm_max_ouellet",
        "rank_score", "best_worst_rank",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(merged)
    print(f"  merged_results.csv -> {path}")


# ===========================================================================
# ABSCHNITT 3 – Per-Frame-Daten laden (Plot 3)
# ===========================================================================

def _read_yang_perframe(path: Path) -> dict[int, tuple[float, float]]:
    """
    Liest yang_eval_run{k}_perframe.csv.
    Unterstützt Altformat (x_center_1024) und V2-Format (x_center).
    Gibt dict[frame_nr -> (cx_px, cy_px)] zurück.
    """
    out: dict[int, tuple[float, float]] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        hdrs   = reader.fieldnames or []
        x_col  = "x_center"      if "x_center"      in hdrs else "x_center_1024"
        y_col  = "y_center"      if "y_center"       in hdrs else "y_center_1024"
        for row in reader:
            try:
                fnr = int(row["frame_nr"])
                cx  = float(row[x_col])
                cy  = float(row[y_col])
                if cx == cx and cy == cy:
                    out[fnr] = (cx, cy)
            except (ValueError, TypeError, KeyError):
                continue
    return out


def _read_ouellet_perframe(path: Path) -> dict[int, tuple[float, float]]:
    """
    Liest {rec}_ergebnisse.csv; nur status='ok'-Zeilen.
    Gibt dict[frame_nr -> (cx_px, cy_px)] zurück.
    """
    out: dict[int, tuple[float, float]] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status", "").strip() != "ok":
                continue
            try:
                fnr = int(row["frame_nr"])
                cx  = float(row["x_center"])
                cy  = float(row["y_center"])
                if cx == cx and cy == cy:
                    out[fnr] = (cx, cy)
            except (ValueError, TypeError, KeyError):
                continue
    return out


def load_perframe_data(recording: str, orbit_run: int | None = None) -> dict | None:
    """
    Lädt per-Frame-Daten für Plot 3 mit Frame-Matching.

    Frame-Matching-Logik:
      1. Yang per-Frame-CSVs → Anker-frame_nrs
         orbit_run=None: Mittel über alle verfügbaren Läufe (1–3)
         orbit_run=k:    nur yang_eval_run{k}_perframe.csv
         (für Source bereits auf Test-Split gefiltert durch run_yang_eval.py)
      2. Holland via build_frame_alignment → valide Frames
      3. Ouellet auf Anker-frame_nrs gefiltert (status=ok)
      4. Intersection aller drei = gemeinsame Basis für Plot

    Gibt None zurück wenn Yang-CSVs fehlen oder Holland .mat nicht gefunden.
    """
    recording_dir = BASE_TIF_DIR / recording
    ouellet_dir   = get_output_dir("ouellet", recording_dir)
    ouellet_csv   = ouellet_dir / f"{recording}_ergebnisse.csv"

    # ── Yang: einzelner Lauf oder Mittel über verfügbare Läufe ───────────────
    yang_cx: dict[int, list[float]] = defaultdict(list)
    yang_cy: dict[int, list[float]] = defaultdict(list)
    n_runs = 0
    runs_to_check = (orbit_run,) if orbit_run is not None else (1, 2, 3)
    for k in runs_to_check:
        p = MASK_DIR / recording / f"yang_eval_run{k}_perframe.csv"
        if p.exists():
            for fnr, (cx, cy) in _read_yang_perframe(p).items():
                yang_cx[fnr].append(cx)
                yang_cy[fnr].append(cy)
            n_runs += 1
        elif orbit_run is not None:
            print(f"  [WARN] {recording}: yang_eval_run{k}_perframe.csv nicht gefunden")

    if n_runs == 0:
        print(f"  [WARN] {recording}: keine Yang per-Frame-CSVs -> Plot 3 ueberspringt Aufnahme")
        return None

    run_label = f"Run {orbit_run}" if orbit_run is not None else f"Mittel {n_runs} Läufe"
    yang_frames: dict[int, tuple[float, float]] = {
        fnr: (float(np.mean(yang_cx[fnr])), float(np.mean(yang_cy[fnr])))
        for fnr in yang_cx
    }
    yang_fnrs = set(yang_frames)

    # ── Holland: TIF-Alignment ─────────────────────────────────────────────
    try:
        params = load_mat_from_data_subfolder(recording_dir)
    except FileNotFoundError as e:
        print(f"  [WARN] {e} -> Plot 3 ueberspringt {recording}")
        return None

    x_bc      = params.x_bearing_center
    y_bc      = params.y_bearing_center
    alignment = build_frame_alignment(params, recording_dir)
    params.close()

    holland_frames: dict[int, tuple[float, float]] = {
        fnr: (entry["cage_outer"]["cx"], entry["cage_outer"]["cy"])
        for fnr, entry in alignment.items()
        if entry["is_valid"] and entry["cage_outer"] and fnr in yang_fnrs
    }

    # ── Ouellet: auf Yang-frame_nrs filtern ──────────────────────────────────
    ouellet_frames: dict[int, tuple[float, float]] = {}
    if ouellet_csv.exists():
        all_oul = _read_ouellet_perframe(ouellet_csv)
        ouellet_frames = {fnr: xy for fnr, xy in all_oul.items() if fnr in yang_fnrs}

    # ── Intersection: Frames vorhanden in allen drei Quellen ─────────────────
    common_fnrs = sorted(yang_fnrs & set(holland_frames) & set(ouellet_frames))
    n_yang_h    = len(yang_fnrs & set(holland_frames))
    n_common    = len(common_fnrs)

    yang_only = n_yang_h - n_common
    print(f"  {recording:<50}  Yang+Holland={n_yang_h:>5}  Intersection={n_common:>5}"
          + (f"  ({yang_only} Frames ohne Ouellet-Match)" if yang_only else ""))

    if n_yang_h > 0 and n_common < n_yang_h * 0.5:
        raise ValueError(
            f"{recording}: Ouellet-Match-Rate {n_common}/{n_yang_h} < 50 % – "
            "Ouellet-Ergebnisse prüfen (status, frame_nr-Überlappung)"
        )

    if n_common == 0:
        print(f"  [WARN] {recording}: kein gemeinsamer Frame -> Plot 3 ueberspringt Aufnahme")
        return None

    def _px_arr(frames: dict, fnrs: list, axis: int) -> np.ndarray:
        return np.array([frames[f][axis] for f in fnrs])

    return {
        "recording":        recording,
        "n_frames":         n_common,
        "yang_x_px":        _px_arr(yang_frames,    common_fnrs, 0),
        "yang_y_px":        _px_arr(yang_frames,    common_fnrs, 1),
        "ouellet_x_px":     _px_arr(ouellet_frames, common_fnrs, 0),
        "ouellet_y_px":     _px_arr(ouellet_frames, common_fnrs, 1),
        "holland_x_px":     _px_arr(holland_frames, common_fnrs, 0),
        "holland_y_px":     _px_arr(holland_frames, common_fnrs, 1),
        "x_bearing_center": x_bc,
        "y_bearing_center": y_bc,
        "yang_run_label":   f"Yang (SAM-UNet, {run_label})",
    }


# ===========================================================================
# ABSCHNITT 4 – Plot 1: Boxplot Methodenvergleich
# ===========================================================================

def load_boxplot_data(recording: str) -> dict | None:
    """
    Lädt per-Frame-Abweichungsdaten für Plot 1.

    Frame-Matching:
      - Yang: 3 Läufe separat aus yang_eval_run{k}_perframe.csv
      - Holland: cage_outer cx/cy aus build_frame_alignment
      - Ouellet: status='ok', gefiltert auf Yang-valide Frames
      - Gemeinsame Basis = Intersection aller 3 Yang-Läufe ∩ Holland-valid ∩ Ouellet-ok

    Gibt dict mit yang_devs (dict run→np.ndarray [mm]) und oul_devs (np.ndarray [mm]) zurück.
    """
    recording_dir = BASE_TIF_DIR / recording
    ouellet_dir   = get_output_dir("ouellet", recording_dir)
    ouellet_csv   = ouellet_dir / f"{recording}_ergebnisse.csv"

    try:
        params = load_mat_from_data_subfolder(recording_dir)
    except FileNotFoundError as e:
        print(f"  [WARN] {e} -> Boxplot überspringt {recording}")
        return None

    px2mm     = params.pixel_to_mm
    alignment = build_frame_alignment(params, recording_dir)
    params.close()

    holland_cx: dict[int, float] = {}
    holland_cy: dict[int, float] = {}
    for fnr, entry in alignment.items():
        if entry["is_valid"] and entry["cage_outer"]:
            holland_cx[fnr] = entry["cage_outer"]["cx"]
            holland_cy[fnr] = entry["cage_outer"]["cy"]
    holland_fnrs = set(holland_cx)

    yang_runs: dict[int, dict[int, tuple[float, float]]] = {}
    for k in (1, 2, 3):
        p = MASK_DIR / recording / f"yang_eval_run{k}_perframe.csv"
        if p.exists():
            yang_runs[k] = _read_yang_perframe(p)

    if not yang_runs:
        print(f"  [WARN] {recording}: keine Yang per-Frame-CSVs -> Boxplot überspringt Aufnahme")
        return None

    yang_union: set[int] = set()
    for frames in yang_runs.values():
        yang_union.update(frames)

    ouellet_all = _read_ouellet_perframe(ouellet_csv) if ouellet_csv.exists() else {}
    oul_filtered = {fnr: xy for fnr, xy in ouellet_all.items() if fnr in yang_union}

    # Intersection aller 3 Yang-Läufe ∩ Holland ∩ Ouellet
    common: set[int] = holland_fnrs.copy()
    for frames in yang_runs.values():
        common &= set(frames)
    common &= set(oul_filtered)
    common_fnrs = sorted(common)

    if not common_fnrs:
        print(f"  [WARN] {recording}: kein gemeinsamer Frame -> Boxplot überspringt Aufnahme")
        return None

    def _dev_mm(frames: dict, fnrs: list) -> np.ndarray:
        devs = []
        for fnr in fnrs:
            if fnr not in frames:
                continue
            mx, my = frames[fnr]
            devs.append(math.sqrt((mx - holland_cx[fnr])**2 + (my - holland_cy[fnr])**2) * px2mm)
        return np.array(devs, dtype=float)

    yang_devs = {k: _dev_mm(frames, common_fnrs) for k, frames in yang_runs.items()}
    oul_devs  = _dev_mm(oul_filtered, common_fnrs)

    print(f"  {recording:<50}  n={len(common_fnrs)}"
          f"  Yang-Läufe={list(yang_devs)}  Ouellet-n={len(oul_devs)}")

    return {
        "recording": recording,
        "yang_devs": yang_devs,
        "oul_devs":  oul_devs,
        "px2mm":     px2mm,
    }


def plot1_centroid_boxplot(
    boxplot_data: dict[str, dict | None],
    out_path: Path,
) -> None:
    """
    Plot 1 – Boxplot: 3 Yang-Boxen (je Lauf) + 1 Ouellet-Box pro Aufnahme.
    28 Boxen gesamt (7 Aufnahmen × 4). Holland = Referenz = 0, keine Box.
    """
    _YANG_COLORS = ["#0b3d6e", "#1f77b4", "#7ab8e8"]  # dunkel → hell
    _OUL_COLOR   = "#ff7f0e"

    recs = [r for r in _ALL_RECORDINGS if boxplot_data.get(r) is not None]
    if not recs:
        print("  [WARN] Plot 1 Boxplot: keine Daten -> übersprungen")
        return

    # Layout: 4 Boxen pro Gruppe (Positionen 0,1,2,3), Abstand 1.5 zwischen Gruppen
    _BOX_SPACING = 1.0
    _GROUP_W     = 4 * _BOX_SPACING   # = 4.0
    _GAP         = 1.5
    _STRIDE      = _GROUP_W + _GAP    # = 5.5

    def _group_pos(i: int) -> list[float]:
        base = i * _STRIDE
        return [base + j * _BOX_SPACING for j in range(4)]

    flierprops = dict(marker=".", markersize=1.5, alpha=0.35,
                      markeredgewidth=0, linestyle="none", color="#888888")
    medianprops  = dict(color="#1a1a1a", linewidth=1.5)
    whiskerprops = dict(color="#333333", linewidth=0.8)
    capprops     = dict(color="#333333", linewidth=0.8)

    fig, ax = plt.subplots(figsize=(16, 6))

    for i, rec in enumerate(recs):
        d   = boxplot_data[rec]
        pos = _group_pos(i)

        for j, k in enumerate((1, 2, 3)):
            arr = d["yang_devs"].get(k, np.array([]))
            if len(arr) == 0:
                continue
            ax.boxplot(
                arr,
                positions=[pos[j]],
                widths=0.72,
                patch_artist=True,
                showfliers=True,
                flierprops=flierprops,
                medianprops=medianprops,
                whiskerprops=whiskerprops,
                capprops=capprops,
                boxprops=dict(facecolor=_YANG_COLORS[j], linewidth=0.5, edgecolor="#333333"),
                manage_ticks=False,
            )

        arr_oul = d.get("oul_devs", np.array([]))
        if len(arr_oul) > 0:
            ax.boxplot(
                arr_oul,
                positions=[pos[3]],
                widths=0.72,
                patch_artist=True,
                showfliers=True,
                flierprops=flierprops,
                medianprops=medianprops,
                whiskerprops=whiskerprops,
                capprops=capprops,
                boxprops=dict(facecolor=_OUL_COLOR, linewidth=0.5, edgecolor="#333333"),
                manage_ticks=False,
            )

    # Trennlinien zwischen Aufnahme-Gruppen
    for i in range(len(recs) - 1):
        sep = i * _STRIDE + _GROUP_W + _GAP / 2
        ax.axvline(sep, color="#cccccc", linewidth=0.8, linestyle="-", zorder=0)


    # X-Achse: Label unter Mitte jeder 4er-Gruppe
    centers = [i * _STRIDE + (_GROUP_W - _BOX_SPACING) / 2 for i in range(len(recs))]
    ax.set_xticks(centers)
    ax.set_xticklabels([_SHORT.get(r, r) for r in recs], ha="center", fontsize=9)

    ax.set_xlim(-1.0, (len(recs) - 1) * _STRIDE + _GROUP_W)
    ax.set_ylabel("Käfigmmitelpunkt-Abweichung vs. Holland [mm]")
    ax.set_xlabel("Aufnahme")
    ax.set_ylim(0, 0.5)
    ax.set_yticks(np.arange(0, 0.51, 0.10))
    ax.set_yticks(np.arange(0, 0.51, 0.01), minor=True)
    ax.grid(axis="y", which="major", linewidth=0.7, alpha=0.7)
    ax.grid(axis="y", which="minor", linewidth=0.3, alpha=0.4)
    ax.set_axisbelow(True)

    legend_handles = [
        mpatches.Patch(facecolor=_YANG_COLORS[0], label="Yang Lauf 1"),
        mpatches.Patch(facecolor=_YANG_COLORS[1], label="Yang Lauf 2"),
        mpatches.Patch(facecolor=_YANG_COLORS[2], label="Yang Lauf 3"),
        mpatches.Patch(facecolor=_OUL_COLOR,       label="Ouellet"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", ncol=2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot 1 (Boxplot) -> {out_path.name}")


# ===========================================================================
# ABSCHNITT 5 – Plot 2: Zwei LaTeX-Tabellen (Segmentierung + Inferenzzeit)
# ===========================================================================

def _tex_metric(row: dict, metric: str) -> str:
    a  = _sf(row.get(f"{metric}_avg", ""))
    lo = _sf(row.get(f"{metric}_min", ""))
    hi = _sf(row.get(f"{metric}_max", ""))
    if math.isnan(a):
        return "---"
    lo_s = f"{lo:.3f}" if not math.isnan(lo) else "---"
    hi_s = f"{hi:.3f}" if not math.isnan(hi) else "---"
    return f"{a:.3f} ({lo_s}--{hi_s})"


def _rec_name(rec: str, is_src: bool, is_l2s: bool) -> str:
    name = _SHORT.get(rec, rec).replace("\n", " ").replace("†", "").rstrip()
    if is_l2s:
        name = name + r"\textsuperscript{\dag}"
    if is_src:
        name = r"\textbf{" + name + r"}"
    return name


def plot2a_yang_segmentierung(yang: dict[str, dict], out_path: Path) -> None:
    """
    Tabelle 1: 7 Aufnahmen × 5 Segmentierungsmetriken.
    Zellformat: avg (min–max) über 3 Runs.
    Source-Zeile via midrule abgetrennt; L→S-Transfer markiert.
    """
    recs = [r for r in _ALL_RECORDINGS if r in yang]
    lines = [
        r"% Requires package: booktabs",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Aufnahme & Accuracy & Precision & Recall & F1-Score & IoU \\",
        r"\midrule",
    ]

    for rec in recs:
        row  = yang[rec]
        name = _rec_name(rec, rec == SOURCE_RECORDING, rec == _L2S_TRANSFER)
        cells = " & ".join([
            name,
            _tex_metric(row, "accuracy"),
            _tex_metric(row, "precision"),
            _tex_metric(row, "recall"),
            _tex_metric(row, "f1"),
            _tex_metric(row, "iou"),
        ])
        lines.append(f"  {cells} \\\\")
        if rec == SOURCE_RECORDING:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        (r"\caption{Yang SAM-UNet: Segmentierungsmetriken über 3~Läufe "
         r"(Mittel (Min--Max)). "
         r"\textbf{Source}: In-Domain, 10\,\% Testset (\texttt{split\_seed=42}). "
         r"\textsuperscript{\dag}Kontrollierter L$\to$S-Transfer.}"),
        r"\label{tab:yang_segmentierung}",
        r"\end{table}",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  Plot 2a (Segmentierung) -> {out_path.name}")


def plot2b_inferenzzeit(
    yang: dict[str, dict],
    ouellet: dict[str, dict],
    out_path: Path,
) -> None:
    """
    Tabelle 2: 7 Aufnahmen × 3 Spalten (Aufnahme | Ouellet | Yang).
    Je ein gemittelter Wert — Yang über 3 Runs, Ouellet gesamt.
    Keine Run-Statistik (keine min–max).
    """
    recs = [r for r in _ALL_RECORDINGS if r in yang or r in ouellet]
    lines = [
        r"% Requires package: booktabs",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Aufnahme & Ouellet [ms] & Yang [ms] \\",
        r"\midrule",
    ]

    for rec in recs:
        name  = _rec_name(rec, rec == SOURCE_RECORDING, rec == _L2S_TRANSFER)
        o_ms  = _sf(ouellet.get(rec, {}).get("inference_ms_avg", ""))
        y_ms  = _sf(yang.get(rec, {}).get("inference_ms_avg", ""))
        o_s   = f"{o_ms:.1f}" if not math.isnan(o_ms) else "---"
        y_s   = f"{y_ms:.1f}" if not math.isnan(y_ms) else "---"
        lines.append(f"  {name} & {o_s} & {y_s} \\\\")
        if rec == SOURCE_RECORDING:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        (r"\caption{Inferenzzeit K2 pro Aufnahme: Ouellet (gesamt) und Yang SAM-UNet "
         r"(Mittel über 3~Läufe). "
         r"\textsuperscript{\dag}Kontrollierter L$\to$S-Transfer.}"),
        r"\label{tab:inferenzzeit}",
        r"\end{table}",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  Plot 2b (Inferenzzeit) -> {out_path.name}")


# ===========================================================================
# ABSCHNITT 6 – Plot 3: Käfigorbit (Scatter 2×2)
# ===========================================================================

def plot3_cage_orbit(
    perframe:       dict[str, dict | None],
    merged:         list[dict],
    out_path:       Path,
    orbit_override: tuple[str, str] | None = None,
    max_frames:     int | None = None,
) -> None:
    def _label(rec: str, qualifier: str) -> str:
        name = _SHORT.get(rec, rec).replace("\n", " ") if rec else "?"
        return f"{qualifier}: {name}"

    if orbit_override is not None:
        best_rec, worst_rec = orbit_override
        row_labels = [
            _label(best_rec,  "Aufnahme 1"),
            _label(worst_rec, "Aufnahme 2"),
        ]
    else:
        # Best (rank=1) und Worst (höchster Rang) bestimmen
        ranked = {m["best_worst_rank"]: m["recording"]
                  for m in merged if isinstance(m.get("best_worst_rank"), int)}
        if not ranked:
            print("  [WARN] Plot 3: kein best_worst_rank -> uebersprungen")
            return
        max_rank  = max(ranked)
        best_rec  = ranked.get(1)
        worst_rec = ranked.get(max_rank)
        row_labels = [
            _label(best_rec,  "Beste Aufnahme"),
            _label(worst_rec, "Schlechteste Aufnahme"),
        ]

    best_d  = perframe.get(best_rec)  if best_rec  else None
    worst_d = perframe.get(worst_rec) if worst_rec else None

    if best_d is None and worst_d is None:
        print("  [WARN] Plot 3: keine per-Frame-Daten fuer best/worst -> uebersprungen")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    col_titles = ["Yang vs. Holland (SAM-UNet)", "Ouellet vs. Holland"]

    # Markergrößen und Alpha
    _MS_CAGE    = 4     # Käfigmittelpunkte
    _MS_BEARING = 30  # Lagerzentrum-Marker (Kreuz, deutlich größer)
    _ALPHA      = 0.40

    def _draw(ax, d: dict | None, method: str, row_lbl: str, col_lbl: str) -> None:
        if d is None:
            ax.text(0.5, 0.5, "Keine Daten", transform=ax.transAxes,
                    ha="center", va="center", fontsize=11, color="gray")
            ax.set_title(f"{col_lbl}\n{row_lbl}", fontsize=10)
            return

        n  = max_frames if max_frames and max_frames < d["n_frames"] else d["n_frames"]
        hx = d["holland_x_px"][:n]
        hy = d["holland_y_px"][:n]
        if method == "yang":
            mx, my, color, mlabel = (
                d["yang_x_px"][:n], d["yang_y_px"][:n], _C_YANG,
                d.get("yang_run_label", "Yang (SAM-UNet)"),
            )
        else:
            mx, my, color, mlabel = (
                d["ouellet_x_px"][:n], d["ouellet_y_px"][:n], _C_OUELLET, "Ouellet"
            )

        # Holland cage centroids – Kreise
        ax.scatter(hx, hy, s=_MS_CAGE, alpha=_ALPHA, color=_C_HOLLAND,
                   marker="o", label="Referenz (Holland)", rasterized=True, zorder=2)
        # Methoden-Centroids – Dreiecke
        ax.scatter(mx, my, s=_MS_CAGE, alpha=_ALPHA, color=color,
                   marker="^", label=mlabel, rasterized=True, zorder=3)

        # Lagerzentrum – großer schwarzer Kreuz-Marker
        ax.scatter(
            d["x_bearing_center"], d["y_bearing_center"],
            s=_MS_BEARING, color="black", marker="+",
            linewidths=2.0, label="Lagerzentrum", zorder=5,
        )

        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linewidth=0.4, alpha=0.5)
        ax.set_xlabel("x [px]")
        ax.set_ylabel("y [px]")
        ax.set_title(f"{col_lbl}\n{row_lbl}", fontsize=10)

        leg = ax.legend(loc="upper right", markerscale=3, fontsize=8)
        leg.get_frame().set_alpha(0.85)
        ax.text(0.02, 0.02, f"n = {n}", transform=ax.transAxes,
                fontsize=8, color="gray", va="bottom")

    for col, method in enumerate(["yang", "ouellet"]):
        _draw(axes[0, col], best_d,  method, row_labels[0], col_titles[col])
        _draw(axes[1, col], worst_d, method, row_labels[1], col_titles[col])

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot 3 -> {out_path.name}")


# ===========================================================================
# HAUPTPROGRAMM
# ===========================================================================

def main(args_list=None) -> None:
    parser = argparse.ArgumentParser(
        description="Ergebnisvisualisierung Yang + Ouellet vs. Holland"
    )
    parser.add_argument("--out_dir", type=str, default=None,
                        help=f"Ausgabeverzeichnis (Standard: {_ERGEBNISSE_DIR})")
    parser.add_argument("--skip_plot3", action="store_true",
                        help="Plot 3 (Käfigorbit) überspringen – spart ~30s TIF-Scanning")
    parser.add_argument("--orbit_recordings", nargs=2, metavar="REC",
                        help="Zwei Aufnahme-Namen für Plot 3 (überschreibt best/worst aus Ranking)")
    parser.add_argument("--orbit_run", type=int, default=None, choices=[1, 2, 3],
                        help="Yang-Lauf für Plot 3: 1/2/3 (Standard: Mittel über alle Läufe)")
    parser.add_argument("--plot3_max_frames", type=int, default=None, metavar="N",
                        help="Plot 3: maximale Anzahl Frames pro Subplot (Standard: alle)")
    args = parser.parse_args(args_list)

    out_dir = Path(args.out_dir) if args.out_dir else _ERGEBNISSE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n  {'='*65}")
    print(f"  plot_results.py  ->  {out_dir}")
    print(f"  {'='*65}")

    print("\n  [1/5] Lade aggregierte CSVs ...")
    yang    = load_yang_agg(_YANG_AGG_CSV)
    ouellet = load_ouellet_agg(_OUELLET_AGG_CSV)

    print("\n  [2/5] Merge + Ranking ...")
    merged = build_merged(yang, ouellet)
    save_merged(merged, out_dir / "merged_results.csv")

    for m in merged:
        score = m.get("rank_score", "")
        print(f"    Rang {m['best_worst_rank']:>2}  {m['recording']:<50}  score={score}")

    print(f"\n  [3/5] Plot 1: Boxplot Methodenvergleich (lädt per-Frame-Daten, {len(_ALL_RECORDINGS)} Aufnahmen) ...")
    boxplot_data: dict[str, dict | None] = {rec: load_boxplot_data(rec) for rec in _ALL_RECORDINGS}
    plot1_centroid_boxplot(boxplot_data, out_dir / "plot1_centroid_boxplot.svg")

    print("\n  [4/5] Plot 2: Zwei LaTeX-Tabellen (Segmentierung + Inferenzzeit) ...")
    plot2a_yang_segmentierung(yang, out_dir / "plot2a_yang_segmentierung.tex")
    plot2b_inferenzzeit(yang, ouellet, out_dir / "plot2b_inferenzzeit.tex")

    if args.skip_plot3:
        print("\n  [5/5] Plot 3: uebersprungen (--skip_plot3)")
    else:
        orbit_override = tuple(args.orbit_recordings) if args.orbit_recordings else None
        recs_to_load = list(orbit_override) if orbit_override else _ALL_RECORDINGS
        n = len(recs_to_load)
        print(f"\n  [5/5] Plot 3: Käfigorbit (lädt per-Frame-Daten, {n} Aufnahmen) ...")
        perframe: dict[str, dict | None] = {}
        for rec in recs_to_load:
            perframe[rec] = load_perframe_data(rec, orbit_run=args.orbit_run)
        plot3_cage_orbit(perframe, merged, out_dir / "plot3_cage_orbit.svg",
                         orbit_override, max_frames=args.plot3_max_frames)

    print(f"\n  {'='*65}")
    print(f"  Ausgaben: {out_dir}")
    print(f"  {'='*65}\n")


if __name__ == "__main__":
    main()
