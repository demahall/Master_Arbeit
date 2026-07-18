"""
debug_inference_circlefit.py – End-to-End Debug: Modell → Maske → Fit-Vergleich
===========================================================================
Wählt Checkpoint + Aufnahme per Dialog, zieht einen zufälligen Frame aus
dem Test-Split (DD#3: Rest nach train_count=900 + 15% Val, oder allen TIFs
falls keine metadata.csv vorhanden),
führt Inferenz durch und vergleicht drei Fit-Verfahren auf der Predicted
Maske: Kreis (LSM), Ellipse (LSM, Fitzgibbon), Ellipse (cv2.fitEllipseDirect).

Reine Diagnostik – centroid.py bleibt unverändert.

Plot (1×3):
    Kreis (LSM) | Ellipse (LSM) | Ellipse (cv2.fitEllipseDirect)
    Je Panel: Predicted Maske als TP (grün) / FP+FN (orange) (falls GT-Maske
    vorhanden, sonst reine Predicted Maske) + Fit-Kurve + Mittelpunkt +
    Holland-Referenzellipse (rot, durchgezogen, aus metadata.csv, transformiert
    Originalraum → 512-Netzwerkraum per direktem Resize, kein Crop).
    Achsen mit px-Ticks, weißer Hintergrund. Wird als SVG gespeichert unter
    Output_Data/Yang_Algorithmus/Zwischen_Ergebnisse/.

Konsole: Tabelle mit n_points, cx_px, cy_px, a_px, b_px, theta_deg, residual_rms,
residual_max, fit_ms und Abweichung (cx,cy) zu Holland [px, 512-Netzwerkraum]
je Verfahren.

Aufruf:
    python -m Yang_Algorithmus.tests.debug_inference_circlefit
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
)
from Yang_Algorithmus.pipeline.centroid import extract_ring_contour, fit_circle_least_squares
from paths import BASE_TIF_DIR, MASK_DIR

CIRCLE_COLOR   = "#1100FF"   # Blau   – Fit-Kurve + Mittelpunkt in allen Panels
HOLLAND_COLOR  = "#FF0000"   # Rot    – Holland-Referenzellipse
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
# E1 – FitResult + Kreis-/Ellipsenfit + Residuen
# ===========================================================================

@dataclass
class FitResult:
    cx: float
    cy: float
    a: float                # Halbachse, a >= b; Kreis: a = b = r
    b: float
    theta: float             # rad; Kreis: 0.0
    method: str               # 'circle_lsm' | 'ellipse_lsm' | 'ellipse_cv2'
    n_points: int
    residual_rms: float
    residual_max: float
    fit_ms: float
    ok: bool
    problem: str | None


def _failed(method: str, n_points: int, fit_ms: float, problem: str) -> FitResult:
    return FitResult(0.0, 0.0, 0.0, 0.0, 0.0, method, n_points,
                     float('nan'), float('nan'), fit_ms, False, problem)


def _hartley_normalize(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Zentrierung + Skalierung auf mittleren Abstand sqrt(2) zum Ursprung.
    Rückgabe: (pts_norm [N,2], T [3,3] homogene Transformationsmatrix)
    """
    mean = pts.mean(axis=0)
    centered = pts - mean
    mean_dist = np.sqrt((centered ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / mean_dist if mean_dist > 1e-9 else 1.0
    T = np.array([
        [s, 0.0, -s * mean[0]],
        [0.0, s, -s * mean[1]],
        [0.0, 0.0, 1.0],
    ])
    pts_h = np.column_stack([pts, np.ones(len(pts))])
    pts_norm = (T @ pts_h.T).T[:, :2]
    return pts_norm, T


def _conic_to_ellipse(A: float, B: float, C: float, D: float, E: float, F: float):
    """
    Kegelschnitt-Koeffizienten Ax²+Bxy+Cy²+Dx+Ey+F=0 → (cx, cy, a, b, theta)
    per Standardformeln (Eigenzerlegung der quadratischen Form). None wenn
    kein reeller Ellipsen-Kegelschnitt (Diskriminante >= 0 oder degeneriert).
    """
    disc = B ** 2 - 4 * A * C
    if disc >= 0:
        return None

    M0 = np.array([[A, B / 2, D / 2], [B / 2, C, E / 2], [D / 2, E / 2, F]])
    M  = np.array([[A, B / 2], [B / 2, C]])
    eigvals, eigvecs = np.linalg.eigh(M)   # aufsteigend sortiert

    det_M0 = np.linalg.det(M0)
    det_M  = eigvals[0] * eigvals[1]
    if abs(det_M) < 1e-12 or abs(det_M0) < 1e-18:
        return None

    axes_sq = -det_M0 / (det_M * eigvals)
    if np.any(axes_sq <= 0):
        return None
    axes = np.sqrt(axes_sq)
    a, b = axes[0], axes[1]           # eigvals[0] (kleinster) -> größte Achse

    det2 = 4 * A * C - B ** 2
    cx = (B * E - 2 * C * D) / det2
    cy = (B * D - 2 * A * E) / det2

    v = eigvecs[:, 0]
    theta = np.arctan2(v[1], v[0])
    if theta < -np.pi / 2:
        theta += np.pi
    elif theta >= np.pi / 2:
        theta -= np.pi

    return cx, cy, a, b, theta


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


def fit_circle_as_fitresult(pts: np.ndarray) -> FitResult:
    """Bestehenden Kreisfit (centroid.py) auf FitResult mappen (a = b = r, theta = 0)."""
    t0 = time.perf_counter()
    n = len(pts)
    if n < 5:
        return _failed('circle_lsm', n, (time.perf_counter() - t0) * 1000, 'too_few_points')

    result = fit_circle_least_squares(pts)
    fit_ms = (time.perf_counter() - t0) * 1000
    if result is None:
        return _failed('circle_lsm', n, fit_ms, 'fit_failed')

    cx, cy, r = result
    dist = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
    res = np.abs(dist - r)
    rms = float(np.sqrt(np.mean(res ** 2)))
    rmax = float(np.max(res))
    return FitResult(cx, cy, r, r, 0.0, 'circle_lsm', n, rms, rmax, fit_ms, True, None)


def fit_ellipse_lsm(pts: np.ndarray) -> FitResult:
    """
    Direkter Ellipsenfit nach Fitzgibbon et al. (1999), Constraint 4AC-B²=1,
    als generalisiertes Eigenwertproblem S c = λ C c (numerisch stabile
    Zerlegung in quadratischen/linearen Teil). Hartley-Normalisierung vor
    dem Fit, Rücktransformation der Kegelschnittmatrix danach.
    """
    t0 = time.perf_counter()
    n = len(pts)
    if n < 6:
        return _failed('ellipse_lsm', n, (time.perf_counter() - t0) * 1000, 'too_few_points')

    pts_norm, T = _hartley_normalize(pts)
    x, y = pts_norm[:, 0], pts_norm[:, 1]

    D1 = np.column_stack([x ** 2, x * y, y ** 2])
    D2 = np.column_stack([x, y, np.ones_like(x)])
    S1 = D1.T @ D1
    S2 = D1.T @ D2
    S3 = D2.T @ D2

    try:
        S3_inv = np.linalg.inv(S3)
    except np.linalg.LinAlgError:
        return _failed('ellipse_lsm', n, (time.perf_counter() - t0) * 1000, 'singular_S3')

    T_mat = -S3_inv @ S2.T
    M = S1 + S2 @ T_mat
    C1 = np.array([[0.0, 0.0, 2.0], [0.0, -1.0, 0.0], [2.0, 0.0, 0.0]])
    M = np.linalg.inv(C1) @ M

    _, eigvec = np.linalg.eig(M)
    eigvec = eigvec.real
    cond = 4 * eigvec[0, :] * eigvec[2, :] - eigvec[1, :] ** 2
    valid = np.where(cond > 0)[0]
    if len(valid) == 0:
        return _failed('ellipse_lsm', n, (time.perf_counter() - t0) * 1000, 'not_an_ellipse')

    a1 = eigvec[:, valid[0]]
    a2 = T_mat @ a1
    An, Bn, Cn, Dn, En, Fn = np.concatenate([a1, a2])

    Qn = np.array([[An, Bn / 2, Dn / 2], [Bn / 2, Cn, En / 2], [Dn / 2, En / 2, Fn]])
    Q = T.T @ Qn @ T
    A, B, C, D, E, F = Q[0, 0], 2 * Q[0, 1], Q[1, 1], 2 * Q[0, 2], 2 * Q[1, 2], Q[2, 2]

    params = _conic_to_ellipse(A, B, C, D, E, F)
    fit_ms = (time.perf_counter() - t0) * 1000
    if params is None:
        return _failed('ellipse_lsm', n, fit_ms, 'not_an_ellipse')
    cx, cy, a, b, theta = params

    res = _conic_residuals(pts, A, B, C, D, E, F)
    if len(res) == 0:
        return FitResult(cx, cy, a, b, theta, 'ellipse_lsm', n,
                         float('nan'), float('nan'), fit_ms, False, 'degenerate_gradient')

    rms = float(np.sqrt(np.mean(res ** 2)))
    rmax = float(np.max(res))
    return FitResult(cx, cy, a, b, theta, 'ellipse_lsm', n, rms, rmax, fit_ms, True, None)


def fit_ellipse_cv2(pts: np.ndarray) -> FitResult:
    """Ellipsenfit via cv2.fitEllipseDirect (Fitzgibbon-Pilu-Fisher 1999)."""
    t0 = time.perf_counter()
    n = len(pts)
    if n < 5:
        return _failed('ellipse_cv2', n, (time.perf_counter() - t0) * 1000, 'too_few_points')

    pts32 = pts.astype(np.float32).reshape(-1, 1, 2)
    try:
        (cx, cy), (w, h), angle_deg = cv2.fitEllipseDirect(pts32)
    except cv2.error:
        return _failed('ellipse_cv2', n, (time.perf_counter() - t0) * 1000, 'cv2_error')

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
        return _failed('ellipse_cv2', n, fit_ms, 'degenerate')

    A, B, C, D, E, F = _ellipse_to_conic(cx, cy, a, b, theta)
    res = _conic_residuals(pts, A, B, C, D, E, F)
    if len(res) == 0:
        return FitResult(cx, cy, a, b, theta, 'ellipse_cv2', n,
                         float('nan'), float('nan'), fit_ms, False, 'degenerate_gradient')

    rms = float(np.sqrt(np.mean(res ** 2)))
    rmax = float(np.max(res))
    return FitResult(cx, cy, a, b, theta, 'ellipse_cv2', n, rms, rmax, fit_ms, True, None)


# ===========================================================================
# ZEICHNEN
# ===========================================================================

def _draw_ellipse(ax, cx: float, cy: float, a: float, b: float, theta: float,
                  color: str, label: str, linestyle: str = "-", zorder: int = 3) -> None:
    """Fit-Kurve (Kreis: a=b) + Mittelpunkt in bestehende Axes zeichnen."""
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
        title="Checkpoint auswählen (.pt)",
        filetypes=[("PyTorch Checkpoint", "*.pt"), ("Alle Dateien", "*.*")],
    )
    print(f"Checkpoint: {ckpt_path}")

    # ── 2. Aufnahme auswählen ────────────────────────────────────────────────
    recording_dir = _pick_directory(
        title="Aufnahme-Ordner auswählen (TIF-Verzeichnis)",
        initial_dir=BASE_TIF_DIR,
    )
    print(f"Aufnahme:   {recording_dir.name}")

    out_dir = MASK_DIR / recording_dir.name
    print("Crop:       keiner – direktes Resize auf 512×512")

    # ── 4. Frame-Pool bestimmen ───────────────────────────────────────────────
    meta_csv = out_dir / "metadata.csv"
    frame_nrs = None
    if meta_csv.exists():
        try:
            frame_nrs = _get_test_split_frames(recording_dir, out_dir, split_seed=42)
            print(f"Frame-Pool: Test-Split  {len(frame_nrs)} Frames (seed=42)")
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

    tif_path = random.choice(candidates)
    frame_nr = int(re.search(r'(-?\d+)\.tif$', tif_path.name).group(1))
    print(f"Frame:      {tif_path.name}  (frame_nr={frame_nr})")

    # ── 5. GT-Maske + Holland-Referenz laden ─────────────────────────────────
    gt_mask = _load_gt_mask(tif_path, recording_dir)
    if gt_mask is not None:
        print(f"GT-Maske:   geladen  (weiß: {gt_mask.sum()} px)")
    else:
        print("GT-Maske:   nicht vorhanden")

    holland_raw = _load_holland_reference(out_dir, frame_nr)

    # ── 6. Modell + Inferenz ─────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt_info = _load_model_from_checkpoint(ckpt_path, device)
    print(f"Modell:     {ckpt_info}")

    tensor, _ , orig_w, orig_h = _load_and_preprocess(tif_path)

    holland_512 = None
    if holland_raw is not None:
        holland_512 = _transform_holland_to_512(holland_raw, orig_w, orig_h)
        print(f"Holland:    cx={holland_512['cx']:.1f}  cy={holland_512['cy']:.1f}  "
              f"a={holland_512['a']:.1f}  b={holland_512['b']:.1f}  "
              f"theta={np.degrees(holland_512['alpha']):.1f}°  (512-Raum)")
    else:
        print("Holland:    kein Eintrag in metadata.csv für frame_nr={frame_nr}")

    with torch.no_grad():
        pred = model(tensor.to(device))         # [1, 2, 512, 512] Sigmoid

    cage_prob = pred[0, 1].cpu().numpy()        # [512, 512]
    pred_mask = (cage_prob > 0.5).astype(np.uint8)
    print(f"Pred-Maske: weiß={pred_mask.sum()} px  ({pred_mask.mean()*100:.1f}%)")

    # ── 7. Konturpunkte + drei Fits ──────────────────────────────────────────
    points = extract_ring_contour(pred_mask)
    print(f"Kontur:     {len(points)} Punkte")

    fits = [
        fit_circle_as_fitresult(points),
        fit_ellipse_lsm(points),
        fit_ellipse_cv2(points),
    ]
    panel_titles = {
        'circle_lsm':  'Kreis (LSM)',
        'ellipse_lsm': 'Ellipse (LSM, Fitzgibbon)',
        'ellipse_cv2': 'Ellipse (cv2.fitEllipseDirect)',
    }

    # ── 8. Konsolen-Report ────────────────────────────────────────────────────
    print(f"\n=== Fit-Vergleich  |  Aufnahme: {recording_dir.name}  |  "
          f"Frame: {frame_nr}  |  Checkpoint: {ckpt_path.name} ===")
    header = (f"{'Verfahren':<28}{'n':>6}{'cx_px':>9}{'cy_px':>9}{'a_px':>8}{'b_px':>8}"
              f"{'theta°':>9}{'res_rms':>10}{'res_max':>10}{'fit_ms':>9}{'dev_holland_px':>16}")
    print(header)
    print("-" * len(header))
    for fr in fits:
        if holland_512 is not None and fr.ok:
            dev = np.sqrt((fr.cx - holland_512['cx']) ** 2 + (fr.cy - holland_512['cy']) ** 2)
            dev_str = f"{dev:>16.2f}"
        else:
            dev_str = f"{'--':>16}"
        if fr.ok:
            print(f"{panel_titles[fr.method]:<28}{fr.n_points:>6}{fr.cx:>9.2f}{fr.cy:>9.2f}"
                  f"{fr.a:>8.2f}{fr.b:>8.2f}{np.degrees(fr.theta):>9.2f}"
                  f"{fr.residual_rms:>10.4f}{fr.residual_max:>10.4f}{fr.fit_ms:>9.3f}{dev_str}")
        else:
            print(f"{panel_titles[fr.method]:<28}{fr.n_points:>6}"
                  f"{'FAILED: ' + str(fr.problem):>50}{fr.fit_ms:>9.3f}{dev_str}")

    # ── 9. TP/FP+FN berechnen ────────────────────────────────────────────────
    if gt_mask is not None:
        _, stats = _build_error_image(pred_mask, gt_mask)
        total = IMAGE_SIZE * IMAGE_SIZE
        print(f"\nPixel-Vergleich (512×512 = {total} px):")
        print(f"  TP = {stats['tp']:>6}  ({stats['tp']/total*100:.2f}%)")
        print(f"  FP = {stats['fp']:>6}  ({stats['fp']/total*100:.2f}%)")
        print(f"  FN = {stats['fn']:>6}  ({stats['fn']/total*100:.2f}%)")
        print(f"  TN = {stats['tn']:>6}  ({stats['tn']/total*100:.2f}%)")

    # ── 10. Plot (1×3) ────────────────────────────────────────────────────────
    base_img, _ = _panel_base_image(pred_mask, gt_mask)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5), facecolor="white")

    for ax, fr in zip(axes, fits):
        ax.set_facecolor("white")
        ax.imshow(base_img)

        if fr.ok:
            _draw_circle_or_ellipse_label = (
                f"Fit  a={fr.a:.1f}  b={fr.b:.1f} px" if fr.method != 'circle_lsm'
                else f"Kreisfit  r={fr.a:.1f} px"
            )
            _draw_ellipse(ax, fr.cx, fr.cy, fr.a, fr.b, fr.theta,
                         color=CIRCLE_COLOR, label=_draw_circle_or_ellipse_label)
            title = panel_titles[fr.method]
        else:
            title = f"{panel_titles[fr.method]}  –  {fr.problem}"

        if holland_512 is not None:
            _draw_ellipse(ax, holland_512['cx'], holland_512['cy'],
                         holland_512['a'], holland_512['b'], holland_512['alpha'],
                         color=HOLLAND_COLOR, label="Holland-Referenz",
                         linestyle="-", zorder=2)

        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("x [px]", fontsize=9)
        ax.set_ylabel("y [px]", fontsize=9)

    plt.suptitle(
        f"Aufnahme: {recording_dir.name}   |   {ckpt_path.name}   |   frame_nr={frame_nr}",
        fontsize=10,
    )
    plt.tight_layout()

    out_plot_dir = MASK_DIR / "Zwischen_Ergebnisse"
    out_plot_dir.mkdir(parents=True, exist_ok=True)
    out_plot_path = out_plot_dir / f"{recording_dir.name}_frame{frame_nr}_fitvergleich.svg"
    fig.savefig(out_plot_path, format="svg", facecolor="white")
    print(f"\nPlot gespeichert: {out_plot_path}")

    plt.show()


if __name__ == "__main__":
    main()
