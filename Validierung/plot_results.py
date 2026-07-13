"""
plot_results.py – Ergebnisvisualisierung: Yang vs. Ouellet vs. Holland
=======================================================================
Eingabe:
    yang_bewertungsmatrix.csv   (aggregate_yang.py  – V1-Format oder Altformat)
    ouellet_bewertungsmatrix.csv (aggregate_ouellet.py)
    yang_eval_run{k}_perframe.csv  (run_yang_eval.py  – Alt- oder V2-Format)
    {aufnahme}_ergebnisse.csv   (Ouellet batch_pipeline.py)
    evalParam.mat               (Holland Ground-Truth, je Aufnahme)

Ausgabe:
    merged_results.csv
    plot1_centroid_comparison.svg
    plot2_yang_repeatability.tex
    plot3_cage_orbit.svg

Verwendung (aus Projektstamm):
    python -m Validierung.plot_results
    python -m Validierung.plot_results --skip_plot3

Frame-Matching (Plot 3):
    Yang per-Frame-CSV frame_nrs = Anker (für Source: nur Test-Split-Frames,
    für Target: alle validen Frames). Ouellet wird auf dieselben Frames gefiltert
    (status=ok). Holland über build_frame_alignment. Intersection = gemeinsame Basis.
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
    "GMNL_127N_6-5k_noAir_001_OK":          "L 127N\n6.5k (Source)",
    "GMNS_6_5k_127N_noAir_norattle_001_OK":  "S 127N\n6.5k (L→S)†",
    "GMNL_127N_6-5k_Air_001_OK":             "L 127N\n6.5k+Air",
    "GMNS_6_5k_127N_withAir_tickle_001_OK":  "S 127N\n+Air",
    "GMNS_6_5k_221_noAir_001_OK":            "S 221N\n6.5k",
    "GMNS_6_5k_221_withAir_001_OK":          "S 221N\n+Air",
    "GMNL_127N_7-5k_Air_001_OK":             "L 127N\n7.5k+Air",
}

# ── Farben ────────────────────────────────────────────────────────────────────
_C_YANG    = "#1f77b4"
_C_OUELLET = "#ff7f0e"
_C_HOLLAND = "#444444"
_C_YANG_SRC    = "#0a4f8a"
_C_OUELLET_SRC = "#c85000"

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


def _normalize_yang_row(row: dict) -> dict:
    """
    Normalisiert das Altformat (pre-V1) der yang_bewertungsmatrix auf V1-Spaltennamen.
    V1-Format hat centroid_dev_px_avg, _global_min, _global_max, _std_avg.
    Altformat hat centroid_dev_mean_px_avg, _min, _max und centroid_dev_std_px_avg.
    """
    m = dict(row)
    for u in ("px", "mm"):
        if not m.get(f"centroid_dev_{u}_avg"):
            m[f"centroid_dev_{u}_avg"]        = m.get(f"centroid_dev_mean_{u}_avg", "")
            m[f"centroid_dev_{u}_global_min"] = m.get(f"centroid_dev_mean_{u}_min", "")
            m[f"centroid_dev_{u}_global_max"] = m.get(f"centroid_dev_mean_{u}_max", "")
            m[f"centroid_dev_{u}_std_avg"]    = m.get(f"centroid_dev_std_{u}_avg", "")
    if not m.get("n_frames"):
        m["n_frames"] = m.get("n_frames_avg", "")
    if not m.get("inference_ms_avg"):
        m["inference_ms_avg"] = m.get("inference_ms_mean_avg", "")
        m["inference_ms_min"] = m.get("inference_ms_mean_min", "")
        m["inference_ms_max"] = m.get("inference_ms_mean_max", "")
    return m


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
                out[rec] = _normalize_yang_row(row)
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


def load_perframe_data(recording: str) -> dict | None:
    """
    Lädt per-Frame-Daten für Plot 3 mit Frame-Matching.

    Frame-Matching-Logik:
      1. Yang per-Frame-CSVs (runs 1-3, avg) → Anker-frame_nrs
         (für Source bereits auf Test-Split gefiltert durch run_yang_eval.py)
      2. Holland via build_frame_alignment → valide Frames
      3. Ouellet auf Anker-frame_nrs gefiltert (status=ok)
      4. Intersection aller drei = gemeinsame Basis für Plot

    Gibt None zurück wenn Yang-CSVs fehlen oder Holland .mat nicht gefunden.
    """
    recording_dir = BASE_TIF_DIR / recording
    ouellet_dir   = get_output_dir("ouellet", recording_dir)
    ouellet_csv   = ouellet_dir / f"{recording}_ergebnisse.csv"

    # ── Yang: Mittel über verfügbare Läufe ───────────────────────────────────
    yang_cx: dict[int, list[float]] = defaultdict(list)
    yang_cy: dict[int, list[float]] = defaultdict(list)
    n_runs = 0
    for k in (1, 2, 3):
        p = MASK_DIR / recording / f"yang_eval_run{k}_perframe.csv"
        if p.exists():
            for fnr, (cx, cy) in _read_yang_perframe(p).items():
                yang_cx[fnr].append(cx)
                yang_cy[fnr].append(cy)
            n_runs += 1

    if n_runs == 0:
        print(f"  [WARN] {recording}: keine Yang per-Frame-CSVs -> Plot 3 ueberspringt Aufnahme")
        return None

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

    px2mm = params.pixel_to_mm
    x_bc  = params.x_bearing_center
    y_bc  = params.y_bearing_center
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

    yang_only   = n_yang_h - n_common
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

    def _to_mm(frames: dict, fnrs: list) -> tuple[np.ndarray, np.ndarray]:
        xs = np.array([(frames[f][0] - x_bc) * px2mm for f in fnrs])
        ys = np.array([(frames[f][1] - y_bc) * px2mm for f in fnrs])
        return xs, ys

    return {
        "recording":    recording,
        "n_frames":     n_common,
        "yang_x_mm":    _to_mm(yang_frames,    common_fnrs)[0],
        "yang_y_mm":    _to_mm(yang_frames,    common_fnrs)[1],
        "ouellet_x_mm": _to_mm(ouellet_frames, common_fnrs)[0],
        "ouellet_y_mm": _to_mm(ouellet_frames, common_fnrs)[1],
        "holland_x_mm": _to_mm(holland_frames, common_fnrs)[0],
        "holland_y_mm": _to_mm(holland_frames, common_fnrs)[1],
    }


# ===========================================================================
# ABSCHNITT 4 – Plot 1: Methodenvergleich (Balkendiagramm)
# ===========================================================================

def plot1_centroid_comparison(
    yang: dict[str, dict],
    ouellet: dict[str, dict],
    out_path: Path,
) -> None:
    recs = [r for r in _ALL_RECORDINGS if r in yang and r in ouellet]
    n    = len(recs)
    x    = np.arange(n)
    w    = 0.35

    fig, ax = plt.subplots(figsize=(14, 5))

    def _vals(data: dict[str, dict], col_avg: str, col_lo: str, col_hi: str):
        avg = [_sf(data[r].get(col_avg, "")) for r in recs]
        lo  = [_sf(data[r].get(col_lo,  "")) for r in recs]
        hi  = [_sf(data[r].get(col_hi,  "")) for r in recs]
        err_lo = [max(0.0, a - l) if not (math.isnan(a) or math.isnan(l)) else 0.0
                  for a, l in zip(avg, lo)]
        err_hi = [max(0.0, h - a) if not (math.isnan(a) or math.isnan(h)) else 0.0
                  for a, h in zip(avg, hi)]
        return avg, [err_lo, err_hi]

    y_avg,  y_err  = _vals(yang,    "centroid_dev_mm_avg", "centroid_dev_mm_global_min", "centroid_dev_mm_global_max")
    ou_avg, ou_err = _vals(ouellet, "centroid_dev_mm_avg", "centroid_dev_mm_min",        "centroid_dev_mm_max")

    yang_col   = [_C_YANG_SRC    if r == SOURCE_RECORDING else _C_YANG    for r in recs]
    oul_col    = [_C_OUELLET_SRC if r == SOURCE_RECORDING else _C_OUELLET for r in recs]

    ax.bar(x - w / 2, y_avg,  w, color=yang_col, zorder=2, label="_nolegend_")
    ax.errorbar(x - w / 2, y_avg,  yerr=y_err,  fmt="none", ecolor="black",
                capsize=4, elinewidth=0.8, zorder=3)

    ax.bar(x + w / 2, ou_avg, w, color=oul_col,  zorder=2, label="_nolegend_")
    ax.errorbar(x + w / 2, ou_avg, yerr=ou_err, fmt="none", ecolor="black",
                capsize=4, elinewidth=0.8, zorder=3)

    # Source-Trennlinie
    if SOURCE_RECORDING in recs:
        ax.axvline(recs.index(SOURCE_RECORDING) + 0.5,
                   color="gray", linewidth=1.0, linestyle="--", alpha=0.6)

    # L→S-Annotation
    if _L2S_TRANSFER in recs:
        idx  = recs.index(_L2S_TRANSFER)
        vals = [v for v in (y_avg[idx], ou_avg[idx]) if not math.isnan(v)]
        y_top = max(vals) + 0.01 if vals else ax.get_ylim()[1] * 0.6
        ax.text(idx, y_top, "†", ha="center", va="bottom", fontsize=12)

    ax.set_xticks(x)
    ax.set_xticklabels([_SHORT.get(r, r) for r in recs], rotation=0, ha="center")
    ax.set_ylabel("Centroid-Abweichung vs. Holland [mm]")
    ax.set_xlabel("Aufnahme")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)

    legend_handles = [
        mpatches.Patch(color=_C_YANG,        label="Yang SAM-UNet (Target)"),
        mpatches.Patch(color=_C_OUELLET,     label="Ouellet (Target)"),
        mpatches.Patch(color=_C_YANG_SRC,    label="Yang SAM-UNet (Source)"),
        mpatches.Patch(color=_C_OUELLET_SRC, label="Ouellet (Source)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", ncol=2)
    ax.set_title("Methodenvergleich: Centroid-Abweichung vs. Holland | "
                 "Whiskers = run-spread Yang / frame-range Ouellet | † = L→S-Transfer")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot 1 -> {out_path.name}")


# ===========================================================================
# ABSCHNITT 5 – Plot 2: Yang Wiederholbarkeit (LaTeX-Tabelle)
# ===========================================================================

def _tex_metric(row: dict, metric: str) -> str:
    a  = _sf(row.get(f"{metric}_avg",  ""))
    lo = _sf(row.get(f"{metric}_min",  ""))
    hi = _sf(row.get(f"{metric}_max",  ""))
    if math.isnan(a):
        return "---"
    lo_s = f"{lo:.3f}" if not math.isnan(lo) else "---"
    hi_s = f"{hi:.3f}" if not math.isnan(hi) else "---"
    return f"{a:.3f} ({lo_s}--{hi_s})"


def _tex_infer(row: dict) -> str:
    a  = _sf(row.get("inference_ms_avg", ""))
    lo = _sf(row.get("inference_ms_min", ""))
    hi = _sf(row.get("inference_ms_max", ""))
    if math.isnan(a):
        return "---"
    lo_s = f"{lo:.1f}" if not math.isnan(lo) else "---"
    hi_s = f"{hi:.1f}" if not math.isnan(hi) else "---"
    return f"{a:.1f} ({lo_s}--{hi_s})"


def plot2_yang_repeatability(yang: dict[str, dict], out_path: Path) -> None:
    recs  = [r for r in _ALL_RECORDINGS if r in yang]
    lines = [
        r"% Requires packages: booktabs, siunitx (optional)",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        (r"Aufnahme & Accuracy & Precision & Recall & F1-Score & IoU"
         r" & Inferenz [ms] \\"),
        r"\midrule",
    ]

    for rec in recs:
        row    = yang[rec]
        name   = _SHORT.get(rec, rec).replace("\n", " ")
        is_src = rec == SOURCE_RECORDING
        is_l2s = rec == _L2S_TRANSFER

        if is_l2s:
            name = name + r"\textsuperscript{\dag}"
        if is_src:
            name = r"\textbf{" + name + r"}"

        cells = " & ".join([
            name,
            _tex_metric(row, "accuracy"),
            _tex_metric(row, "precision"),
            _tex_metric(row, "recall"),
            _tex_metric(row, "f1"),
            _tex_metric(row, "iou"),
            _tex_infer(row),
        ])
        lines.append(f"  {cells} \\\\")

        if is_src:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        (r"\caption{Yang SAM-UNet: Segmentierungsmetriken und Inferenzzeit über 3~Läufe "
         r"(Mittel (Min--Max)). "
         r"\textbf{Source}: In-Domain, 10\,\% Testset (\texttt{split\_seed=42}). "
         r"\textsuperscript{\dag}Kontrollierter L$\to$S-Transfer.}"),
        r"\label{tab:yang_repeatability}",
        r"\end{table}",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  Plot 2 (LaTeX) -> {out_path.name}")


# ===========================================================================
# ABSCHNITT 6 – Plot 3: Käfigorbit (Scatter 2×2)
# ===========================================================================

def plot3_cage_orbit(
    perframe: dict[str, dict | None],
    merged:   list[dict],
    out_path: Path,
) -> None:
    # Best (rank=1) und Worst (höchster Rang) bestimmen
    ranked = {m["best_worst_rank"]: m["recording"]
              for m in merged if isinstance(m.get("best_worst_rank"), int)}
    if not ranked:
        print("  [WARN] Plot 3: kein best_worst_rank -> uebersprungen")
        return
    max_rank  = max(ranked)
    best_rec  = ranked.get(1)
    worst_rec = ranked.get(max_rank)

    best_d  = perframe.get(best_rec)  if best_rec  else None
    worst_d = perframe.get(worst_rec) if worst_rec else None

    if best_d is None and worst_d is None:
        print("  [WARN] Plot 3: keine per-Frame-Daten fuer best/worst -> uebersprungen")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    col_titles = ["Yang vs. Holland (SAM-UNet)", "Ouellet vs. Holland"]

    def _label(rec: str, qualifier: str) -> str:
        name = _SHORT.get(rec, rec).replace("\n", " ") if rec else "?"
        return f"{qualifier}: {name}"

    row_labels = [
        _label(best_rec,  "Beste Aufnahme"),
        _label(worst_rec, "Schlechteste Aufnahme"),
    ]

    ms = 2
    al = 0.35

    def _draw(ax, d: dict | None, method: str, row_lbl: str, col_lbl: str) -> None:
        if d is None:
            ax.text(0.5, 0.5, "Keine Daten", transform=ax.transAxes,
                    ha="center", va="center", fontsize=11, color="gray")
            ax.set_title(f"{col_lbl}\n{row_lbl}", fontsize=10)
            return

        hx = d["holland_x_mm"]
        hy = d["holland_y_mm"]
        if method == "yang":
            mx, my, color, mlabel = d["yang_x_mm"], d["yang_y_mm"], _C_YANG, "Yang (SAM-UNet)"
        else:
            mx, my, color, mlabel = d["ouellet_x_mm"], d["ouellet_y_mm"], _C_OUELLET, "Ouellet"

        ax.scatter(hx, hy, s=ms, alpha=al, color=_C_HOLLAND,
                   label="Referenz (Holland)", rasterized=True, zorder=1)
        ax.scatter(mx, my, s=ms, alpha=al, color=color,
                   label=mlabel, rasterized=True, zorder=2)

        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linewidth=0.4, alpha=0.5)
        ax.set_xlabel("x − Außenring-Mittelpunkt [mm]")
        ax.set_ylabel("y − Außenring-Mittelpunkt [mm]")
        ax.set_title(f"{col_lbl}\n{row_lbl}", fontsize=10)

        leg = ax.legend(loc="upper right", markerscale=4, fontsize=8)
        leg.get_frame().set_alpha(0.85)
        ax.text(0.02, 0.02, f"n = {d['n_frames']}", transform=ax.transAxes,
                fontsize=8, color="gray", va="bottom")

    for col, method in enumerate(["yang", "ouellet"]):
        _draw(axes[0, col], best_d,  method, row_labels[0], col_titles[col])
        _draw(axes[1, col], worst_d, method, row_labels[1], col_titles[col])

    fig.suptitle(
        "Käfigorbit: Centroid-Positionen relativ zum Außenring-Mittelpunkt",
        fontsize=12, y=1.005,
    )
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

    print("\n  [3/5] Plot 1: Balkendiagramm Methodenvergleich ...")
    plot1_centroid_comparison(yang, ouellet, out_dir / "plot1_centroid_comparison.svg")

    print("\n  [4/5] Plot 2: Yang Wiederholbarkeit (LaTeX-Tabelle) ...")
    plot2_yang_repeatability(yang, out_dir / "plot2_yang_repeatability.tex")

    if args.skip_plot3:
        print("\n  [5/5] Plot 3: uebersprungen (--skip_plot3)")
    else:
        print("\n  [5/5] Plot 3: Käfigorbit (lädt per-Frame-Daten, 7 Aufnahmen) ...")
        perframe: dict[str, dict | None] = {}
        for rec in _ALL_RECORDINGS:
            perframe[rec] = load_perframe_data(rec)
        plot3_cage_orbit(perframe, merged, out_dir / "plot3_cage_orbit.svg")

    print(f"\n  {'='*65}")
    print(f"  Ausgaben: {out_dir}")
    print(f"  {'='*65}\n")


if __name__ == "__main__":
    main()
