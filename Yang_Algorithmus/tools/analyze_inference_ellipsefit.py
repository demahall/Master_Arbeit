"""
analyze_inference_ellipsefit.py – Wie erstellt das APMT-Teacher-Modell die Segmentierungsmaske?
===========================================================================
Wählt Checkpoint + Aufnahme per Dialog, ermittelt automatisch die Rolle der
Aufnahme (Source/Target, via paths.RECORDINGS_BY_NAME) und wertet zwei
zufällige Frames aus dem passenden Test-Split aus:
    Source  -> @test_split         (DD#3: Rest nach train_count=900 + 15% Val)
    Target  -> @target_test_split  (T5/T9: Rest nach train_count=1000 + 30 Val)
Ist die Aufnahme nicht in RECORDINGS (paths.py) hinterlegt, wird auf den
Source-Split zurückgefallen (mit Warnung). Ohne metadata.csv: alle TIFs.

Reine Analyse/Diagnostik – kein Unit-Test, keine Assertions. centroid.py
bleibt unverändert (eigener Ellipsenfit hier nur für die Visualisierung,
identisches Verfahren cv2.fitEllipseDirect). Nicht Teil von
`python -m pytest Yang_Algorithmus/tests/`.

Plot (1×2, ein Panel pro Frame):
    Je Panel: Predicted Maske als TP (grün) / FP+FN (orange) gegen GT-Maske
    (falls vorhanden, sonst reine Predicted Maske) + Ellipsenfit-Kurve der
    Prädiktion (blau) + Mittelpunkt + Holland-Referenzellipse (rot,
    durchgezogen, aus metadata.csv, transformiert Originalraum →
    512-Netzwerkraum per direktem Resize, kein Crop).
    Achsen mit px-Ticks, weißer Hintergrund. Wird als SVG gespeichert unter
    Output_Data/Yang_Algorithmus/Zwischen_Ergebnisse/.

Konsole: Tabelle mit frame_nr, n_points, cx_px, cy_px, a_px, b_px, theta_deg,
residual_rms, residual_max, fit_ms, Abweichung (cx,cy) zu Holland
[px, 512-Netzwerkraum] sowie TP/FP+FN-Pixelzahlen je Frame.

Aufruf:
    python -m Yang_Algorithmus.tools.analyze_inference_ellipsefit
"""

import sys
import csv
import time
import random
import re
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from dataclasses import dataclass
from pathlib import Path
from tkinter import Tk, filedialog

from Yang_Algorithmus.tools.mittelpunkt_csv import (
    _load_model_from_checkpoint,
    _get_test_split_frames,
    _get_target_test_split_frames,
)
from Yang_Algorithmus.pipeline.centroid import extract_ring_contour
from paths import BASE_TIF_DIR, MASK_DIR, RECORDINGS_BY_NAME

PRED_FIT_COLOR = "#1100FF"   # Blau  – Prädiktions-Ellipse + Mittelpunkt
HOLLAND_COLOR  = "#00FF0D"   # Rot   – Holland-Referenzellipse
IMAGE_SIZE     = 512

# Farben für TP/FP+FN-Panel (RGB, 0–255)
COLOR_TP    = np.array([30, 180, 70],  dtype=np.uint8)   # Grün  – True Positive
COLOR_ERROR = np.array([220, 80, 30],  dtype=np.uint8)   # Orange – FP + FN


# ===========================================================================
# DIALOG-HELFER
# ===========================================================================

def _pick_file(title: str, filetypes: list) -> Path:
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    p = filedialog.askopenfilename(title=title, filetypes=filetypes)
    root.destroy()
    if not p:
        print("Kein Datei ausgewählt – Abbruch.")
        sys.exit(0)
    return Path(p)


def _pick_directory(title: str, initial_dir: Path) -> Path:
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    p = filedialog.askdirectory(title=title, initialdir=str(initial_dir))
    root.destroy()
    if not p:
        print("Kein Ordner ausgewählt – Abbruch.")
        sys.exit(0)
    return Path(p)


# ===========================================================================
# PREPROCESSING (TIF → 512-Tensor, identisch zu InferenceDataset)
# ===========================================================================

def _load_and_preprocess(tif_path: Path) -> tuple:
    """Gibt (tensor [1,3,512,512], img_512 [512,512,3] RGB, orig_w, orig_h) zurück.

    Kein Crop – direktes Resize des Originalbilds auf 512×512."""
    img = cv2.imread(str(tif_path), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Bild nicht lesbar: {tif_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    oh, ow = img.shape[:2]

    img_512 = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    t = torch.from_numpy(img_512.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return t, img_512, ow, oh


def _load_gt_mask(tif_path: Path, recording_dir: Path) -> np.ndarray | None:
    """
    GT-Maske aus MASK_DIR laden, direktes Resize auf 512×512 (kein Crop).
    Gibt None zurück wenn Maske nicht vorhanden.
    """
    mask_path = MASK_DIR / recording_dir.name / "masks" / (tif_path.stem + "_mask.png")
    if not mask_path.exists():
        return None
    gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        return None

    gt = cv2.resize(gt, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
    return (gt > 127).astype(np.uint8)


def _load_holland_reference(out_dir: Path, frame_nr: int) -> dict | None:
    """
    Liest cx_outer, cy_outer, a_outer, b_outer, alpha_outer für frame_nr
    aus metadata.csv (1024-Originalraum, alpha in rad). None wenn nicht
    gefunden oder metadata.csv fehlt.
    """
    meta_csv = out_dir / "metadata.csv"
    if not meta_csv.exists():
        return None
    with open(meta_csv, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [n.strip() for n in reader.fieldnames]
        for row in reader:
            row = {k.strip(): v.strip() for k, v in row.items()}
            try:
                if int(row['frame_nr']) != frame_nr:
                    continue
                return {
                    'cx':    float(row['cx_outer']),
                    'cy':    float(row['cy_outer']),
                    'a':     float(row['a_outer']),
                    'b':     float(row['b_outer']),
                    'alpha': float(row['alpha_outer']),
                }
            except (KeyError, ValueError):
                continue
    return None


def _transform_holland_to_512(holland: dict, orig_w: int, orig_h: int) -> dict:
    """
    Transformiert Holland-Ellipse (Originalraum) → 512-Netzwerkraum per
    direktem Resize (kein Crop). Isotrope Skalierung (Scale + Offset=0 für
    cx, cy, a, b; alpha invariant).
    """
    cx, cy, a, b, alpha = holland['cx'], holland['cy'], holland['a'], holland['b'], holland['alpha']

    scale_x = IMAGE_SIZE / orig_w
    scale_y = IMAGE_SIZE / orig_h
    cx512 = cx * scale_x
    cy512 = cy * scale_y

    scale = (scale_x + scale_y) / 2.0
    if abs(scale_x - scale_y) > 1e-3 * scale:
        print(f"[WARN] Original nicht quadratisch (scale_x={scale_x:.4f}  scale_y={scale_y:.4f}) "
              f"– verwende Mittelwert für a,b")

    return {
        'cx': cx512, 'cy': cy512,
        'a': a * scale, 'b': b * scale,
        'alpha': alpha,
    }


# ===========================================================================
# TP / FP+FN FARBBILD
# ===========================================================================

def _build_error_image(pred_mask: np.ndarray,
                       gt_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Erstellt ein RGB-Bild mit:
        Grün  (COLOR_TP)    – True Positives  (pred=1, gt=1)
        Orange(COLOR_ERROR) – FP + FN         (pred≠gt)
        Weiß                – True Negatives  (pred=0, gt=0)

    Rückgabe: (rgb_image [H,W,3], stats_dict)
    """
    tp = (pred_mask == 1) & (gt_mask == 1)
    fp = (pred_mask == 1) & (gt_mask == 0)
    fn = (pred_mask == 0) & (gt_mask == 1)

    img = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 255, dtype=np.uint8)
    img[tp]       = COLOR_TP
    img[fp | fn]  = COLOR_ERROR

    stats = {
        'tp': int(tp.sum()),
        'fp': int(fp.sum()),
        'fn': int(fn.sum()),
        'tn': int(((pred_mask == 0) & (gt_mask == 0)).sum()),
    }
    return img, stats


# ===========================================================================
# FitResult + Ellipsenfit (cv2.fitEllipseDirect) + Residuen
# ===========================================================================

@dataclass
class FitResult:
    cx: float
    cy: float
    a: float                # große Halbachse
    b: float                # kleine Halbachse
    theta: float             # rad
    n_points: int
    residual_rms: float
    residual_max: float
    fit_ms: float
    ok: bool
    problem: str | None


def _failed(n_points: int, fit_ms: float, problem: str) -> FitResult:
    return FitResult(0.0, 0.0, 0.0, 0.0, 0.0, n_points,
                     float('nan'), float('nan'), fit_ms, False, problem)


def _ellipse_to_conic(cx: float, cy: float, a: float, b: float, theta: float):
    """(cx, cy, a, b, theta) → Kegelschnitt-Koeffizienten (A, B, C, D, E, F)."""
    ct, st = np.cos(theta), np.sin(theta)
    Q00 = (ct ** 2) / a ** 2 + (st ** 2) / b ** 2
    Q01 = ct * st * (1 / a ** 2 - 1 / b ** 2)
    Q11 = (st ** 2) / a ** 2 + (ct ** 2) / b ** 2

    A = Q00
    B = 2 * Q01
    C = Q11
    D = -2 * Q00 * cx - 2 * Q01 * cy
    E = -2 * Q01 * cx - 2 * Q11 * cy
    F = Q00 * cx ** 2 + 2 * Q01 * cx * cy + Q11 * cy ** 2 - 1
    return A, B, C, D, E, F


def _conic_residuals(pts: np.ndarray, A: float, B: float, C: float,
                     D: float, E: float, F: float) -> np.ndarray:
    """Residuen |f(p)| / ||grad f(p)|| je Punkt. Punkte mit ||grad f|| < eps ausgeschlossen."""
    x = pts[:, 0]
    y = pts[:, 1]
    f  = A * x ** 2 + B * x * y + C * y ** 2 + D * x + E * y + F
    gx = 2 * A * x + B * y + D
    gy = B * x + 2 * C * y + E
    grad_norm = np.sqrt(gx ** 2 + gy ** 2)
    valid = grad_norm > 1e-9
    if not np.any(valid):
        return np.empty(0)
    return np.abs(f[valid]) / grad_norm[valid]


def fit_ellipse_cv2(pts: np.ndarray) -> FitResult:
    """Ellipsenfit via cv2.fitEllipseDirect (Fitzgibbon-Pilu-Fisher 1999)."""
    t0 = time.perf_counter()
    n = len(pts)
    if n < 5:
        return _failed(n, (time.perf_counter() - t0) * 1000, 'too_few_points')

    pts32 = pts.astype(np.float32).reshape(-1, 1, 2)
    try:
        (cx, cy), (w, h), angle_deg = cv2.fitEllipseDirect(pts32)
    except cv2.error:
        return _failed(n, (time.perf_counter() - t0) * 1000, 'cv2_error')

    if w >= h:
        a_full, b_full, theta_deg = w, h, angle_deg
    else:
        a_full, b_full, theta_deg = h, w, angle_deg + 90.0
    a, b = a_full / 2.0, b_full / 2.0
    theta = np.radians(theta_deg) % np.pi
    if theta >= np.pi / 2:
        theta -= np.pi

    fit_ms = (time.perf_counter() - t0) * 1000
    if a <= 0 or b <= 0:
        return _failed(n, fit_ms, 'degenerate')

    A, B, C, D, E, F = _ellipse_to_conic(cx, cy, a, b, theta)
    res = _conic_residuals(pts, A, B, C, D, E, F)
    if len(res) == 0:
        return FitResult(cx, cy, a, b, theta, n,
                         float('nan'), float('nan'), fit_ms, False, 'degenerate_gradient')

    rms = float(np.sqrt(np.mean(res ** 2)))
    rmax = float(np.max(res))
    return FitResult(cx, cy, a, b, theta, n, rms, rmax, fit_ms, True, None)


# ===========================================================================
# ZEICHNEN
# ===========================================================================

def _draw_ellipse(ax, cx: float, cy: float, a: float, b: float, theta: float,
                  color: str, label: str, linestyle: str = "-", zorder: int = 3) -> None:
    """Ellipsenkurve + Mittelpunkt in bestehende Axes zeichnen."""
    t = np.linspace(0, 2 * np.pi, 720)
    ct, st = np.cos(theta), np.sin(theta)
    ex, ey = a * np.cos(t), b * np.sin(t)
    x = cx + ex * ct - ey * st
    y = cy + ex * st + ey * ct
    ax.plot(x, y, color=color, lw=1.8, linestyle=linestyle, label=label, zorder=zorder)
    ax.plot(cx, cy, "o", color=color, ms=8, mew=0, zorder=zorder + 1)


def _panel_base_image(pred_mask: np.ndarray, gt_mask: np.ndarray | None):
    """TP/FP+FN-Bild falls GT vorhanden, sonst Predicted Maske auf weißem Hintergrund."""
    if gt_mask is not None:
        return _build_error_image(pred_mask, gt_mask)
    img = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 255, dtype=np.uint8)
    img[pred_mask == 1] = np.array([120, 120, 120], dtype=np.uint8)
    return img, None


# ===========================================================================
# MAIN
# ===========================================================================

def main() -> None:
    # ── 1. Checkpoint auswählen ──────────────────────────────────────────────
    ckpt_path = _pick_file(
        title="Checkpoint auswählen (.pt) – z.B. APMT-Teacher aus experiments/sam_unet_apmt/",
        filetypes=[("PyTorch Checkpoint", "*.pt"), ("Alle Dateien", "*.*")],
    )
    print(f"Checkpoint: {ckpt_path}")

    # ── 2. Aufnahme auswählen ────────────────────────────────────────────────
    recording_dir = _pick_directory(
        title="Aufnahme-Ordner auswählen (TIF-Verzeichnis, Source oder Target)",
        initial_dir=BASE_TIF_DIR,
    )
    print(f"Aufnahme:   {recording_dir.name}")

    out_dir = MASK_DIR / recording_dir.name
    print("Crop:       keiner – direktes Resize auf 512×512")

    # ── 3. Rolle (Source/Target) bestimmen → passenden Test-Split wählen ────
    # DD#38: Source = @test_split (900/10%, split_seed).
    # Target = @target_test_split (1000 Train + 30 Val, frame_selection_seed, T5/T9 —
    # vormals train_count=1000/test_fraction=0.0 via split_dataset()/split_seed, das
    # seit T1/T2/T5 NICHT mehr denselben Split wie das Training liefert, siehe
    # mittelpunkt_csv._get_target_test_split_frames()-Docstring).
    info = RECORDINGS_BY_NAME.get(recording_dir.name)
    role = info['role'] if info is not None else None
    is_target = (role == 'target')
    split_label = '@target_test_split' if is_target else '@test_split'
    if role is None:
        print(f"[WARN] '{recording_dir.name}' nicht in RECORDINGS (paths.py) – "
              f"verwende Source-Default-Split.")
    print(f"Rolle:      {role or 'unbekannt (Source-Default)'}")

    # ── 4. Frame-Pool bestimmen ───────────────────────────────────────────────
    meta_csv = out_dir / "metadata.csv"
    frame_nrs = None
    if meta_csv.exists():
        try:
            if is_target:
                frame_nrs = _get_target_test_split_frames(recording_dir, out_dir)
            else:
                frame_nrs = _get_test_split_frames(recording_dir, out_dir, split_seed=42)
            print(f"Frame-Pool: {split_label}  {len(frame_nrs)} Frames (seed=42)")
        except Exception as e:
            print(f"Test-Split nicht berechnet ({e}) – alle TIFs")

    all_tifs = sorted(
        recording_dir.glob("*.tif"),
        key=lambda p: int(re.search(r'(-?\d+)\.tif$', p.name).group(1)),
    )
    if frame_nrs is not None:
        candidates = [
            p for p in all_tifs
            if int(re.search(r'(-?\d+)\.tif$', p.name).group(1)) in frame_nrs
        ]
    else:
        candidates = all_tifs
        print(f"Frame-Pool: alle TIFs  {len(candidates)} Bilder")

    if not candidates:
        sys.exit("Keine Frames gefunden.")

    n_frames = min(2, len(candidates))
    if n_frames < 2:
        print(f"[WARN] Nur {n_frames} Frame verfügbar – Plot zeigt weniger als 2 Panels.")
    chosen_tifs = random.sample(candidates, k=n_frames)

    # ── 5. Modell laden ───────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt_info = _load_model_from_checkpoint(ckpt_path, device)
    print(f"Modell:     {ckpt_info}")

    # ── 6. Pro Frame: Inferenz + Ellipsenfit + TP/FP+FN ──────────────────────
    frame_results = []
    for tif_path in chosen_tifs:
        frame_nr = int(re.search(r'(-?\d+)\.tif$', tif_path.name).group(1))

        gt_mask = _load_gt_mask(tif_path, recording_dir)
        holland_raw = _load_holland_reference(out_dir, frame_nr)

        tensor, _, orig_w, orig_h = _load_and_preprocess(tif_path)
        holland_512 = None
        if holland_raw is not None:
            holland_512 = _transform_holland_to_512(holland_raw, orig_w, orig_h)

        with torch.no_grad():
            pred = model(tensor.to(device))          # [1, 2, 512, 512] Sigmoid je Kanal
        # Arg-max über die 2 Kanäle (Hintergrund/Käfig) statt festem 0.5-Threshold
        # auf nur einem Kanal – sigmoid ist streng monoton, daher äquivalent zu
        # argmax auf den rohen Logits bzw. auf softmax-normierten Werten
        # (Algorithm 1, training_apmt.py:656).
        pred_class = pred[0].argmax(dim=0).cpu().numpy()   # [512, 512]  0=Hintergrund, 1=Käfig
        pred_mask  = (pred_class == 1).astype(np.uint8)

        points = extract_ring_contour(pred_mask)
        fit = fit_ellipse_cv2(points)

        base_img, stats = _panel_base_image(pred_mask, gt_mask)

        frame_results.append(dict(
            frame_nr=frame_nr, gt_mask=gt_mask, holland_512=holland_512,
            pred_mask=pred_mask, fit=fit, base_img=base_img, stats=stats,
        ))

    # ── 7. Konsolen-Report ────────────────────────────────────────────────────
    print(f"\n=== Teacher-Masken-Debug  |  Aufnahme: {recording_dir.name} ({role or '?'})  |  "
          f"Checkpoint: {ckpt_path.name} ===")
    header = (f"{'frame_nr':>10}{'n':>6}{'cx_px':>9}{'cy_px':>9}{'a_px':>8}{'b_px':>8}"
              f"{'theta°':>9}{'res_rms':>10}{'res_max':>10}{'fit_ms':>9}{'dev_holland_px':>16}"
              f"{'TP_px':>9}{'FP+FN_px':>10}")
    print(header)
    print("-" * len(header))
    for r in frame_results:
        fr = r['fit']
        if r['holland_512'] is not None and fr.ok:
            dev = np.sqrt((fr.cx - r['holland_512']['cx']) ** 2 + (fr.cy - r['holland_512']['cy']) ** 2)
            dev_str = f"{dev:>16.2f}"
        else:
            dev_str = f"{'--':>16}"
        tp_str    = f"{r['stats']['tp']:>9}"              if r['stats'] else f"{'--':>9}"
        fpfn_str  = f"{r['stats']['fp'] + r['stats']['fn']:>10}" if r['stats'] else f"{'--':>10}"

        if fr.ok:
            print(f"{r['frame_nr']:>10}{fr.n_points:>6}{fr.cx:>9.2f}{fr.cy:>9.2f}"
                  f"{fr.a:>8.2f}{fr.b:>8.2f}{np.degrees(fr.theta):>9.2f}"
                  f"{fr.residual_rms:>10.4f}{fr.residual_max:>10.4f}{fr.fit_ms:>9.3f}"
                  f"{dev_str}{tp_str}{fpfn_str}")
        else:
            print(f"{r['frame_nr']:>10}{fr.n_points:>6}"
                  f"{'FAILED: ' + str(fr.problem):>50}{fr.fit_ms:>9.3f}{dev_str}{tp_str}{fpfn_str}")

    # ── 8. Plot (1×N, N = Anzahl gewählter Frames) ────────────────────────────
    fig, axes = plt.subplots(1, n_frames, figsize=(7 * n_frames, 6.5), facecolor="white")
    if n_frames == 1:
        axes = [axes]

    for ax, r in zip(axes, frame_results):
        ax.set_facecolor("white")
        ax.imshow(r['base_img'])

        fr = r['fit']
        if fr.ok:
            _draw_ellipse(ax, fr.cx, fr.cy, fr.a, fr.b, fr.theta,
                         color=PRED_FIT_COLOR,
                         label=f"Prädiktion  a={fr.a:.1f}  b={fr.b:.1f} px")
        if r['holland_512'] is not None:
            h = r['holland_512']
            _draw_ellipse(ax, h['cx'], h['cy'], h['a'], h['b'], h['alpha'],
                         color=HOLLAND_COLOR, label="Holland-Referenz (GT)",
                         linestyle="-", zorder=2)

        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
        title = f"frame_nr={r['frame_nr']}"
        if not fr.ok:
            title += f"  –  {fr.problem}"
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("x [px]", fontsize=9)
        ax.set_ylabel("y [px]", fontsize=9)

    plt.suptitle(
        f"Aufnahme: {recording_dir.name} ({role or 'Rolle unbekannt'})   |   {ckpt_path.name}   |   "
        f"Prädiktion vs. GT: grün=TP, orange=FP+FN",
        fontsize=10,
    )
    plt.tight_layout()

    out_plot_dir = MASK_DIR / "Zwischen_Ergebnisse"
    out_plot_dir.mkdir(parents=True, exist_ok=True)
    frame_tag = "_".join(str(r['frame_nr']) for r in frame_results)
    out_plot_path = out_plot_dir / f"{recording_dir.name}_teacher_maskdebug_frames{frame_tag}.svg"
    fig.savefig(out_plot_path, format="svg", facecolor="white")
    print(f"\nPlot gespeichert: {out_plot_path}")

    plt.show()


if __name__ == "__main__":
    main()
