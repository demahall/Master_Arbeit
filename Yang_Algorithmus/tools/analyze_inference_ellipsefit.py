"""
analyze_inference_ellipsefit.py – Wie erstellt das APMT-Teacher-Modell die Segmentierungsmaske?
===========================================================================
Wählt Checkpoint + Aufnahme per Dialog, ermittelt automatisch die Rolle der
Aufnahme (Source/Target, via paths.RECORDINGS_BY_NAME) und lässt den Frame
in einem DRITTEN Dialog manuell aus allen TIFs des Aufnahme-Ordners wählen
(kein Zufalls-Pick mehr). Zur Einordnung wird geprüft und ausgegeben, ob der
gewählte Frame Teil des jeweiligen Test-Splits ist:
    Source  -> @test_split         (DD#3: Rest nach train_count=900 + 15% Val)
    Target  -> @target_test_split  (T5/T9: Rest nach train_count=1000 + 30 Val)
Ist die Aufnahme nicht in RECORDINGS (paths.py) hinterlegt, wird auf den
Source-Split zurückgefallen (mit Warnung). Fehlt eine GT-Maske
(MASK_DIR/.../masks/) oder eine Holland-Referenz (metadata.csv) für den
gewählten Frame, fällt das Skript graceful zurück (TP/FP/FN- bzw.
Referenzellipsen-Darstellung entfällt dann, mit Konsolen-Warnung) statt
abzubrechen.

Reine Analyse/Diagnostik – kein Unit-Test, keine Assertions. Ellipsenfit
läuft über centroid.fit_ellipse_direct() (keine eigene Reimplementierung
mehr, 23.08.2026 entduplifiziert) – dieses Skript ergänzt nur die
Residuen-Diagnostik (RMS/Max) obendrauf. Nicht Teil von
`python -m pytest Yang_Algorithmus/tests/`.

Plot (1×2, EIN Frame, zwei Pipeline-Schritte nebeneinander, TEXTLOS für
Inkscape-Weiterverarbeitung in der Ausarbeitung – kein Titel, keine
Schritt-Beschreibung, keine Achsenbeschriftung; NUR die Legenden (oben
rechts, Farbschlüssel) bleiben, da sie inhaltlich nötig sind):
    Links  – Segmentierung + erkannte Außenkontur: Predicted Maske als
             TP (grün) / FP (orange, Übersegmentierung) / FN (lila,
             Untersegmentierung) gegen GT-Maske + ausgedünnte Konturpunkte
             (extract_ring_contour(), blaue "x"-Marker) – zeigt, WELCHE
             Pixel als Außenkontur in den Ellipsenfit eingehen. FP/FN
             bewusst nicht blau/grün/rot (Kollision mit den Ellipsenfarben
             rechts). Legende: TP/FP/FN + Außenkontur.
    Rechts – Ellipsenfit: dieselbe TP/FP/FN-Maske (keine Konturpunkte mehr)
             + Ellipsenfit-Kurve der Prädiktion (blau) + Mittelpunkt +
             Holland-Referenzellipse (rot, aus metadata.csv, transformiert
             Originalraum → 512-Netzwerkraum per direktem Resize, kein Crop).
             Legende: TP/FP/FN + Prädiktion + Holland-Referenz.
    Achsen mit px-Ticks (Zahlen bleiben, nur die Achsbeschriftung "x/y [px]"
    entfällt), weißer Hintergrund. Wird als SVG gespeichert unter
    Output_Data/Yang_Algorithmus/Zwischen_Ergebnisse/.

Konsole: eine Zeile mit frame_nr, n_points, cx_px, cy_px, a_px, b_px,
theta_deg, residual_rms, residual_max, fit_ms, Abweichung (cx,cy) zu
Holland [px, 512-Netzwerkraum] sowie TP/FP/FN-Pixelzahlen. Zusätzlich:
Anzahl Konturpunkte n (Größenordnung Hunderte/Tausende) + 1/sqrt(n) –
Kennzahl für ein 1/√N-Genauigkeitsargument des Ellipsenfits.

Aufruf:
    python -m Yang_Algorithmus.tools.analyze_inference_ellipsefit
    python -m Yang_Algorithmus.tools.analyze_inference_ellipsefit --polar

T-PLOT-10 (--polar, Kap. 5.3, additiv, 25.08.2026): main_polar() vergleicht
Supervised- vs. APMT-Checkpoint (2 Checkpoint-Dialoge statt einem) für
DENSELBEN Frame in Polarkoordinaten um das Holland-Ellipsenzentrum als
Ursprung. Klassifiziert TP/FP/FN in einem ±10px-Band um den analytischen
Holland-Radius r_Holland(θ) (Referenzmaske aus den Holland-Ellipsenparametern
gerendert, NICHT aus der vorhandenen PNG-GT-Maske). Zeigt zusätzlich
r_Holland(θ), ±5px-Bänder, die Ellipsenfit-Kurve r_fit(θ) der Prädiktion
(Strahl-Konik-Schnitt vom Holland-Ursprung, da Fit-Zentrum != Holland-
Zentrum) und die extrahierte Außenkontur als Polarkurve. Zwei Subplots
(Supervised | APMT), MIT Achsenbeschriftung (θ [°] / r [px]) – anders als
die textlose main()-Ansicht oben, da dieser Plot direkt (ohne Inkscape-
Nachbearbeitung) für Kap. 5.3 verwendet wird. main() bleibt unverändert.
"""

import sys
import csv
import time
import re
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as mpatheffects
from matplotlib.colors import ListedColormap, BoundaryNorm
from dataclasses import dataclass
from pathlib import Path
from tkinter import Tk, filedialog

from Yang_Algorithmus.tools.mittelpunkt_csv import (
    _load_model_from_checkpoint,
    _get_test_split_frames,
    _get_target_test_split_frames,
)
from Yang_Algorithmus.pipeline.centroid import extract_ring_contour, fit_ellipse_direct
from Yang_Algorithmus.pipeline.evaluate import fill_outer_contour
from paths import BASE_TIF_DIR, MASK_DIR, RECORDINGS_BY_NAME

PRED_FIT_COLOR    = "#1100FF"   # Blau  – Prädiktions-Ellipse + Mittelpunkt
HOLLAND_COLOR     = "#FF0000"   # Rot   – Holland-Referenzellipse
CONTOUR_COLOR     = "#0033FF"   # Blau  – erkannte Außenkontur-Punkte (links)
IMAGE_SIZE        = 512
CONTOUR_STRIDE    = 8           # jeder n-te Konturpunkt wird als Marker gezeigt

# Farben für TP/FP/FN-Panel (RGB, 0–255) – FP/FN bewusst NICHT blau/grün
# (kollidiert sonst mit PRED_FIT_COLOR/HOLLAND_COLOR im rechten Panel).
COLOR_TP = np.array([30, 180, 70],   dtype=np.uint8)   # Grün   – True Positive
COLOR_FP = np.array([255, 140, 0],   dtype=np.uint8)   # Orange – False Positive (pred=1, gt=0)
COLOR_FN = np.array([155, 30, 200],  dtype=np.uint8)   # Lila   – False Negative (pred=0, gt=1)

# ===========================================================================
# T-PLOT-10: Farben/Konstanten für den Polarplot (--polar) – eigene Palette,
# da die Task-Vorgabe für das Band (grün/rot/blau) mit PRED_FIT_COLOR/
# HOLLAND_COLOR oben kollidieren würde. Referenz-/Fit-Kurven bewusst
# schwarz/weiß/gold statt der COLOR_TP/FP/FN-Palette oben.
# ===========================================================================
POLAR_TP = np.array([40, 170, 60],   dtype=np.uint8)   # Grün  – True Positive (Task-Vorgabe)
POLAR_FP = np.array([220, 30, 30],   dtype=np.uint8)   # Rot   – False Positive (Task-Vorgabe)
POLAR_FN = np.array([30, 60, 220],   dtype=np.uint8)   # Blau  – False Negative (Task-Vorgabe)
POLAR_TN = np.array([255, 255, 255], dtype=np.uint8)   # Weiß  – True Negative (Band-Hintergrund)
POLAR_HOLLAND_COLOR = "#000000"   # Schwarz – r_Holland(theta) Referenzkurve
POLAR_BAND5_COLOR   = "#000000"   # Schwarz gestrichelt – ±5px-Bänder
POLAR_FIT_COLOR     = "#FFFFFF"   # Weiß + schwarze Kontur (patheffects) – r_fit(theta)
POLAR_CONTOUR_COLOR = "#FFD700"   # Gold – extrahierte Außenkontur (Scatter)

POLAR_THETA_STEP_DEG = 0.25   # ≈ 1 px Bogenlänge bei r≈226px (512-Netzwerkraum, typischer Käfig-Außenradius)
POLAR_RADIUS_BAND_PX = 10

_POLAR_CMAP = ListedColormap([POLAR_TN / 255.0, POLAR_TP / 255.0,
                              POLAR_FP / 255.0, POLAR_FN / 255.0])
_POLAR_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], _POLAR_CMAP.N)


# ===========================================================================
# DIALOG-HELFER
# ===========================================================================

def _pick_file(title: str, filetypes: list, initial_dir: Path | None = None) -> Path:
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    kwargs = {"title": title, "filetypes": filetypes}
    if initial_dir is not None:
        kwargs["initialdir"] = str(initial_dir)
    p = filedialog.askopenfilename(**kwargs)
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


def _load_all_holland_reference(out_dir: Path) -> dict[int, dict]:
    """
    Liest cx_outer, cy_outer, a_outer, b_outer, alpha_outer für ALLE Frames
    aus metadata.csv (1024-Originalraum, alpha in rad) in ein Dict
    {frame_nr: {...}}. Leeres Dict wenn metadata.csv fehlt.
    """
    meta_csv = out_dir / "metadata.csv"
    result: dict[int, dict] = {}
    if not meta_csv.exists():
        return result
    with open(meta_csv, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [n.strip() for n in reader.fieldnames]
        for row in reader:
            row = {k.strip(): v.strip() for k, v in row.items()}
            try:
                frame_nr = int(row['frame_nr'])
                result[frame_nr] = {
                    'cx':    float(row['cx_outer']),
                    'cy':    float(row['cy_outer']),
                    'a':     float(row['a_outer']),
                    'b':     float(row['b_outer']),
                    'alpha': float(row['alpha_outer']),
                }
            except (KeyError, ValueError):
                continue
    return result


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
# TP / FP / FN FARBBILD
# ===========================================================================

def _build_error_image(pred_mask: np.ndarray,
                       gt_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Erstellt ein RGB-Bild mit:
        Grün (COLOR_TP)  – True Positives   (pred=1, gt=1)
        Orange(COLOR_FP) – False Positives  (pred=1, gt=0, Übersegmentierung)
        Lila (COLOR_FN)  – False Negatives  (pred=0, gt=1, Untersegmentierung)
        Weiß             – True Negatives   (pred=0, gt=0)

    Rückgabe: (rgb_image [H,W,3], stats_dict)
    """
    tp = (pred_mask == 1) & (gt_mask == 1)
    fp = (pred_mask == 1) & (gt_mask == 0)
    fn = (pred_mask == 0) & (gt_mask == 1)

    img = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 255, dtype=np.uint8)
    img[tp] = COLOR_TP
    img[fp] = COLOR_FP
    img[fn] = COLOR_FN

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
    """Ellipsenfit via centroid.fit_ellipse_direct() (cv2.fitEllipseDirect,
    Fitzgibbon-Pilu-Fisher 1999) + Residuen-Diagnostik (RMS/Max) obendrauf."""
    t0 = time.perf_counter()
    n = len(pts)

    result = fit_ellipse_direct(pts)
    fit_ms = (time.perf_counter() - t0) * 1000
    if result is None:
        problem = 'too_few_points' if n < 5 else 'fit_failed'
        return _failed(n, fit_ms, problem)

    cx, cy, a, b, angle_deg = result
    theta = np.radians(angle_deg) % np.pi
    if theta >= np.pi / 2:
        theta -= np.pi

    A, B, C, D, E, F = _ellipse_to_conic(cx, cy, a, b, theta)
    res = _conic_residuals(pts, A, B, C, D, E, F)
    if len(res) == 0:
        return FitResult(cx, cy, a, b, theta, n,
                         float('nan'), float('nan'), fit_ms, False, 'degenerate_gradient')

    rms = float(np.sqrt(np.mean(res ** 2)))
    rmax = float(np.max(res))
    return FitResult(cx, cy, a, b, theta, n, rms, rmax, fit_ms, True, None)


# ===========================================================================
# T-PLOT-10: POLARKOORDINATEN-HILFSFUNKTIONEN (--polar)
# ===========================================================================

def _ellipse_radius_at_angle(a: float, b: float, alpha: float,
                             theta: np.ndarray) -> np.ndarray:
    """
    Analytischer Ellipsenradius r(theta) für einen Strahl vom EIGENEN
    Ellipsenzentrum aus (geschlossene Form, kein Sampling nötig):
        r(theta) = 1 / sqrt( cos^2(theta-alpha)/a^2 + sin^2(theta-alpha)/b^2 )
    theta, alpha in rad.
    """
    dt = theta - alpha
    return 1.0 / np.sqrt((np.cos(dt) ** 2) / a ** 2 + (np.sin(dt) ** 2) / b ** 2)


def _ray_ellipse_radius(ox: float, oy: float, cx: float, cy: float,
                        a: float, b: float, alpha: float,
                        theta: np.ndarray) -> np.ndarray:
    """
    Radius r(theta) einer Ellipse (cx,cy,a,b,alpha) entlang von Strahlen, die
    NICHT vom Ellipsenzentrum, sondern von einem externen Ursprung (ox,oy)
    ausgehen (z.B. Holland-Zentrum für die Prädiktions-Ellipse, deren
    eigenes Zentrum meist leicht abweicht). Löst den Strahl-Konik-Schnitt
    über die vorhandene _ellipse_to_conic()-Normalform (Zentrum erfüllt
    Q=-1, siehe dortige Herleitung) – bei einem Ursprung innerhalb der
    Ellipse liefert das Vorzeichen von a0=Q(ox,oy) genau eine positive
    Wurzel; bei zwei positiven Wurzeln (Ursprung außerhalb) wird die
    kleinere (nähere) genommen.

    Rückgabe: r je theta, NaN wenn der Strahl die Ellipse in Vorwärts-
    richtung nicht schneidet.
    """
    A, B, C, D, E, F = _ellipse_to_conic(cx, cy, a, b, alpha)
    dx = np.cos(theta)
    dy = np.sin(theta)

    a2 = A * dx ** 2 + B * dx * dy + C * dy ** 2
    a1 = (2 * A * ox * dx + B * (ox * dy + oy * dx) + 2 * C * oy * dy
          + D * dx + E * dy)
    a0 = A * ox ** 2 + B * ox * oy + C * oy ** 2 + D * ox + E * oy + F

    disc = a1 ** 2 - 4 * a2 * a0
    r = np.full_like(theta, np.nan, dtype=np.float64)
    valid = disc >= 0
    sqrt_disc = np.sqrt(np.where(valid, disc, 0.0))
    r1 = (-a1 - sqrt_disc) / (2 * a2)
    r2 = (-a1 + sqrt_disc) / (2 * a2)

    pos1 = valid & (r1 > 0)
    pos2 = valid & (r2 > 0)
    both  = pos1 & pos2
    only1 = pos1 & ~pos2
    only2 = pos2 & ~pos1

    r[both]  = np.minimum(r1[both], r2[both])
    r[only1] = r1[only1]
    r[only2] = r2[only2]
    return r


def _render_holland_filled_disc(holland_512: dict) -> np.ndarray:
    """
    Rendert die Holland-Außenellipse (512-Netzwerkraum) analytisch als
    gefüllte Scheibe (Referenzmaske direkt aus den Holland-Ellipsenparametern,
    NICHT aus der vorhandenen PNG-GT-Maske – robuster, funktioniert auch ohne
    generierte Maskendatei).
    """
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    cv2.ellipse(
        canvas,
        (int(round(holland_512['cx'])), int(round(holland_512['cy']))),
        (int(round(holland_512['a'])), int(round(holland_512['b']))),
        float(np.degrees(holland_512['alpha'])),
        0, 360, color=1, thickness=-1,
    )
    return canvas


def _build_polar_band(pred_filled: np.ndarray, gt_filled: np.ndarray,
                      ox: float, oy: float, r_center: np.ndarray,
                      theta_rad: np.ndarray,
                      band_px: int = POLAR_RADIUS_BAND_PX) -> tuple:
    """
    Baut das TP/FP/FN-Klassifikationsband um r_center(theta) +/- band_px,
    vollständig numpy-vektorisiert (Meshgrid statt Python-Doppelschleife).

    Rückgabe: (cat [n_offsets, n_theta] uint8 {0=TN,1=TP,2=FP,3=FN},
               R_grid, THETA_grid_deg, stats-dict)
    """
    offsets = np.arange(-band_px, band_px + 1, 1, dtype=np.float64)   # [n_off]
    R     = r_center[None, :] + offsets[:, None]                     # [n_off, n_theta]
    THETA = np.tile(theta_rad[None, :], (offsets.size, 1))           # [n_off, n_theta]

    xs = ox + R * np.cos(THETA)
    ys = oy + R * np.sin(THETA)
    xi = np.clip(np.round(xs).astype(int), 0, IMAGE_SIZE - 1)
    yi = np.clip(np.round(ys).astype(int), 0, IMAGE_SIZE - 1)

    pred_v = pred_filled[yi, xi]
    gt_v   = gt_filled[yi, xi]

    tp = (pred_v == 1) & (gt_v == 1)
    fp = (pred_v == 1) & (gt_v == 0)
    fn = (pred_v == 0) & (gt_v == 1)

    cat = np.zeros(R.shape, dtype=np.uint8)
    cat[tp] = 1
    cat[fp] = 2
    cat[fn] = 3

    stats = {'tp': int(tp.sum()), 'fp': int(fp.sum()), 'fn': int(fn.sum())}
    return cat, R, np.degrees(THETA), stats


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
    """TP/FP/FN-Bild falls GT vorhanden, sonst Predicted Maske auf weißem Hintergrund."""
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
    # Target = @target_test_split (1000 Train + 30 Val, frame_selection_seed) —
    # liest seit T15 aus target_test_manifest.csv (DD#58-strukturelle Migration,
    # siehe mittelpunkt_csv._get_target_test_split_frames()-Docstring) statt
    # den Split live neu zu berechnen.
    info = RECORDINGS_BY_NAME.get(recording_dir.name)
    role = info['role'] if info is not None else None
    is_target = (role == 'target')
    split_label = '@target_test_split' if is_target else '@test_split'
    if role is None:
        print(f"[WARN] '{recording_dir.name}' nicht in RECORDINGS (paths.py) – "
              f"verwende Source-Default-Split.")
    print(f"Rolle:      {role or 'unbekannt (Source-Default)'}")

    # ── 4. Frame manuell auswählen (dritter Dialog, alle TIFs im Ordner) ─────
    tif_path = _pick_file(
        title=f"Frame auswählen – Aufnahme: {recording_dir.name}",
        filetypes=[("TIF Bilder", "*.tif"), ("Alle Dateien", "*.*")],
        initial_dir=recording_dir,
    )
    frame_nr = int(re.search(r'(-?\d+)\.tif$', tif_path.name).group(1))
    print(f"Frame:      {frame_nr}  ({tif_path.name})")

    # Informativ: gehört der gewählte Frame zum Test-Split? (keine Filterung,
    # nur Einordnung – DD#38: Source=@test_split, Target=@target_test_split.)
    meta_csv = out_dir / "metadata.csv"
    if meta_csv.exists():
        try:
            if is_target:
                split_frames = _get_target_test_split_frames(recording_dir, out_dir)
            else:
                split_frames = _get_test_split_frames(recording_dir, out_dir, split_seed=42)
            in_split = frame_nr in split_frames
            print(f"Test-Split: {split_label}  –  Frame {'IST' if in_split else 'ist NICHT'} Teil davon "
                  f"({len(split_frames)} Frames, seed=42)")
        except Exception as e:
            print(f"Test-Split nicht prüfbar ({e})")

    # ── 5. Modell laden ───────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt_info = _load_model_from_checkpoint(ckpt_path, device)
    print(f"Modell:     {ckpt_info}")

    # ── 6. Inferenz + Ellipsenfit + TP/FP/FN für den gewählten Frame ─────────
    gt_mask = _load_gt_mask(tif_path, recording_dir)
    if gt_mask is None:
        print(f"[WARN] Keine GT-Maske für frame_nr={frame_nr} gefunden – "
              f"TP/FP/FN-Einfärbung entfällt, nur Predicted Maske (grau).")

    holland_by_frame = _load_all_holland_reference(out_dir)
    holland_raw = holland_by_frame.get(frame_nr)
    if holland_raw is None:
        print(f"[WARN] Keine Holland-Referenz für frame_nr={frame_nr} in metadata.csv – "
              f"rechtes Panel zeigt nur die Prädiktions-Ellipse, keine Abweichung berechenbar.")

    tensor, _, orig_w, orig_h = _load_and_preprocess(tif_path)
    holland_512 = _transform_holland_to_512(holland_raw, orig_w, orig_h) if holland_raw is not None else None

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

    # ── 7. Konsolen-Report ────────────────────────────────────────────────────
    print(f"\n=== Teacher-Masken-Debug  |  Aufnahme: {recording_dir.name} ({role or '?'})  |  "
          f"Checkpoint: {ckpt_path.name} ===")
    header = (f"{'frame_nr':>10}{'n':>6}{'cx_px':>9}{'cy_px':>9}{'a_px':>8}{'b_px':>8}"
              f"{'theta°':>9}{'res_rms':>10}{'res_max':>10}{'fit_ms':>9}{'dev_holland_px':>16}"
              f"{'TP_px':>9}{'FP_px':>9}{'FN_px':>9}")
    print(header)
    print("-" * len(header))
    if fit.ok and holland_512 is not None:
        dev = np.sqrt((fit.cx - holland_512['cx']) ** 2 + (fit.cy - holland_512['cy']) ** 2)
        dev_str = f"{dev:>16.2f}"
    else:
        dev_str = f"{'--':>16}"
    tp_str = f"{stats['tp']:>9}" if stats else f"{'--':>9}"
    fp_str = f"{stats['fp']:>9}" if stats else f"{'--':>9}"
    fn_str = f"{stats['fn']:>9}" if stats else f"{'--':>9}"

    if fit.ok:
        print(f"{frame_nr:>10}{fit.n_points:>6}{fit.cx:>9.2f}{fit.cy:>9.2f}"
              f"{fit.a:>8.2f}{fit.b:>8.2f}{np.degrees(fit.theta):>9.2f}"
              f"{fit.residual_rms:>10.4f}{fit.residual_max:>10.4f}{fit.fit_ms:>9.3f}"
              f"{dev_str}{tp_str}{fp_str}{fn_str}")
    else:
        print(f"{frame_nr:>10}{fit.n_points:>6}"
              f"{'FAILED: ' + str(fit.problem):>50}{fit.fit_ms:>9.3f}{dev_str}{tp_str}{fp_str}{fn_str}")

    # ── 7b. Konturpunkt-Anzahl für 1/√N-Argument (nur Konsole) ───────────────
    n_points = fit.n_points
    if n_points >= 1000:
        magnitude = "Tausende"
    elif n_points >= 100:
        magnitude = "Hunderte"
    else:
        magnitude = "< 100"
    inv_sqrt_n = 1.0 / np.sqrt(n_points) if n_points > 0 else float('nan')
    print(f"\nKonturpunkte (Ellipsenfit-Input): n = {n_points}  (Größenordnung: {magnitude})")
    print(f"1/sqrt(n) = {inv_sqrt_n:.4f}")

    # ── 8. Plot: 2 Panels für DENSELBEN Frame, textlos (Inkscape-Weiterverarbeitung) ──
    # Nur Legenden (Farbschlüssel) bleiben – kein Titel, keine Schritt-Beschreibung,
    # keine Achsenbeschriftung.
    tp_patch = mpatches.Patch(facecolor=COLOR_TP / 255.0, edgecolor="none", label="TP (True Positive)")
    fp_patch = mpatches.Patch(facecolor=COLOR_FP / 255.0, edgecolor="none", label="FP (False Positive)")
    fn_patch = mpatches.Patch(facecolor=COLOR_FN / 255.0, edgecolor="none", label="FN (False Negative)")

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 6.5), facecolor="white")

    # Links: Segmentierung + erkannte Außenkontur (ausgedünnt)
    ax_left.set_facecolor("white")
    ax_left.imshow(base_img)
    if len(points) > 0:
        thinned = points[::CONTOUR_STRIDE]
        ax_left.scatter(thinned[:, 0], thinned[:, 1], marker="x", s=22,
                        c=CONTOUR_COLOR, linewidths=1.2, zorder=3,
                        label="Außenkontur (erkannt)")
    left_handles, _ = ax_left.get_legend_handles_labels()
    ax_left.legend(handles=[tp_patch, fp_patch, fn_patch] + left_handles,
                   loc="upper right", bbox_to_anchor=(-0.02, 1.0),
                   fontsize=8, framealpha=0.85)

    # Rechts: dieselbe Maske + beide Ellipsenfits, keine Konturpunkte
    ax_right.set_facecolor("white")
    ax_right.imshow(base_img)
    if fit.ok:
        _draw_ellipse(ax_right, fit.cx, fit.cy, fit.a, fit.b, fit.theta,
                     color=PRED_FIT_COLOR, label="Prädiktion (Ellipsenfit)")
    if holland_512 is not None:
        h = holland_512
        _draw_ellipse(ax_right, h['cx'], h['cy'], h['a'], h['b'], h['alpha'],
                     color=HOLLAND_COLOR, label="Holland-Referenz",
                     linestyle="-", zorder=2)
    right_handles, _ = ax_right.get_legend_handles_labels()
    ax_right.legend(handles=[tp_patch, fp_patch, fn_patch] + right_handles,
                    loc="upper left", bbox_to_anchor=(1.02, 1.0),
                    fontsize=8, framealpha=0.85)

    out_plot_dir = MASK_DIR / "Zwischen_Ergebnisse"
    out_plot_dir.mkdir(parents=True, exist_ok=True)
    out_plot_path = out_plot_dir / f"{recording_dir.name}_teacher_maskdebug_frame{frame_nr}.svg"
    fig.savefig(out_plot_path, format="svg", facecolor="white", bbox_inches="tight")
    print(f"\nPlot gespeichert: {out_plot_path}")

    plt.show()


# ===========================================================================
# T-PLOT-10: MAIN (--polar) – Polarkoordinaten-Vergleich Supervised vs. APMT
# ===========================================================================

def main_polar() -> None:
    """T-PLOT-10 (Kap. 5.3): Polarkoordinaten-Vergleich Supervised vs. APMT
    um das Holland-Ellipsenzentrum als Ursprung. Siehe Modul-Docstring."""
    # ── 1. Aufnahme auswählen ────────────────────────────────────────────────
    recording_dir = _pick_directory(
        title="Aufnahme-Ordner auswählen (TIF-Verzeichnis, Source oder Target)",
        initial_dir=BASE_TIF_DIR,
    )
    print(f"Aufnahme:     {recording_dir.name}")
    out_dir = MASK_DIR / recording_dir.name

    info = RECORDINGS_BY_NAME.get(recording_dir.name)
    role = info['role'] if info is not None else None
    is_target = (role == 'target')
    split_label = '@target_test_split' if is_target else '@test_split'
    if role is None:
        print(f"[WARN] '{recording_dir.name}' nicht in RECORDINGS (paths.py) – "
              f"verwende Source-Default-Split.")
    print(f"Rolle:        {role or 'unbekannt (Source-Default)'}")

    # ── 2./3. Supervised- + APMT-Checkpoint auswählen ────────────────────────
    ckpt_sup = _pick_file(
        title="Supervised-Checkpoint auswählen (.pt) – z.B. experiments/sam_unet_supervised/",
        filetypes=[("PyTorch Checkpoint", "*.pt"), ("Alle Dateien", "*.*")],
    )
    print(f"Supervised:   {ckpt_sup}")

    ckpt_apmt = _pick_file(
        title="APMT-Checkpoint auswählen (.pt) – z.B. experiments/sam_unet_apmt_yang_repro/",
        filetypes=[("PyTorch Checkpoint", "*.pt"), ("Alle Dateien", "*.*")],
    )
    print(f"APMT:         {ckpt_apmt}")

    # ── 4. Frame auswählen ────────────────────────────────────────────────────
    tif_path = _pick_file(
        title=f"Frame auswählen – Aufnahme: {recording_dir.name}",
        filetypes=[("TIF Bilder", "*.tif"), ("Alle Dateien", "*.*")],
        initial_dir=recording_dir,
    )
    frame_nr = int(re.search(r'(-?\d+)\.tif$', tif_path.name).group(1))
    print(f"Frame:        {frame_nr}  ({tif_path.name})")

    meta_csv = out_dir / "metadata.csv"
    if meta_csv.exists():
        try:
            if is_target:
                split_frames = _get_target_test_split_frames(recording_dir, out_dir)
            else:
                split_frames = _get_test_split_frames(recording_dir, out_dir, split_seed=42)
            in_split = frame_nr in split_frames
            print(f"Test-Split:   {split_label}  –  Frame {'IST' if in_split else 'ist NICHT'} Teil davon "
                  f"({len(split_frames)} Frames, seed=42)")
        except Exception as e:
            print(f"Test-Split nicht prüfbar ({e})")

    # ── 5. Holland-Referenz + Ursprung (Task 3) ──────────────────────────────
    holland_by_frame = _load_all_holland_reference(out_dir)
    holland_raw = holland_by_frame.get(frame_nr)
    if holland_raw is None:
        sys.exit(f"[FEHLER] Keine Holland-Referenz für frame_nr={frame_nr} in metadata.csv – "
                 f"der Polarvergleich benötigt sie zwingend als Koordinatenursprung. "
                 f"Bitte anderen Frame wählen.")

    _, _, orig_w, orig_h = _load_and_preprocess(tif_path)
    holland_512 = _transform_holland_to_512(holland_raw, orig_w, orig_h)
    ox, oy = holland_512['cx'], holland_512['cy']

    gt_filled = _render_holland_filled_disc(holland_512)

    theta_deg = np.arange(0, 360, POLAR_THETA_STEP_DEG, dtype=np.float64)
    theta_rad = np.radians(theta_deg)
    r_holland = _ellipse_radius_at_angle(holland_512['a'], holland_512['b'],
                                         holland_512['alpha'], theta_rad)

    # ── 6. Inferenz + Ellipsenfit + Polarband, je Checkpoint ─────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = {}
    for label, ckpt_path in (("Supervised", ckpt_sup), ("APMT", ckpt_apmt)):
        model, ckpt_info = _load_model_from_checkpoint(ckpt_path, device)
        tensor, _, _, _ = _load_and_preprocess(tif_path)
        with torch.no_grad():
            pred = model(tensor.to(device))
        pred_class = pred[0].argmax(dim=0).cpu().numpy()
        pred_mask  = (pred_class == 1).astype(np.uint8)

        points = extract_ring_contour(pred_mask)
        fit = fit_ellipse_cv2(points)
        pred_filled, n_contours = fill_outer_contour(pred_mask)

        cat, R_grid, THETA_grid_deg, band_stats = _build_polar_band(
            pred_filled, gt_filled, ox, oy, r_holland, theta_rad)

        r_fit = None
        if fit.ok:
            r_fit = _ray_ellipse_radius(ox, oy, fit.cx, fit.cy, fit.a, fit.b,
                                        fit.theta, theta_rad)

        contour_theta_deg = contour_r = np.empty(0)
        if len(points) > 0:
            dxp = points[:, 0] - ox
            dyp = points[:, 1] - oy
            contour_r = np.hypot(dxp, dyp)
            contour_theta_deg = np.degrees(np.arctan2(dyp, dxp)) % 360

        results[label] = dict(
            ckpt_info=ckpt_info, ckpt_path=ckpt_path, fit=fit,
            cat=cat, R_grid=R_grid, THETA_grid_deg=THETA_grid_deg,
            band_stats=band_stats, r_fit=r_fit, n_contours=n_contours,
            contour_theta_deg=contour_theta_deg, contour_r=contour_r,
        )

    # ── 7. Konsolen-Report ────────────────────────────────────────────────────
    print(f"\n=== Polarvergleich Supervised vs. APMT  |  Aufnahme: {recording_dir.name} "
          f"({role or '?'})  |  Frame {frame_nr} ===")
    for label in ("Supervised", "APMT"):
        print(f"  {label}: {results[label]['ckpt_info']}")
    header = (f"{'Modell':>12}{'n':>6}{'cx_px':>9}{'cy_px':>9}{'a_px':>8}{'b_px':>8}"
              f"{'theta°':>9}{'dev_holland_px':>16}{'TP_band':>9}{'FP_band':>9}{'FN_band':>9}")
    print(header)
    print("-" * len(header))
    for label in ("Supervised", "APMT"):
        r = results[label]
        fit = r['fit']
        bs = r['band_stats']
        if fit.ok:
            dev = float(np.hypot(fit.cx - ox, fit.cy - oy))
            print(f"{label:>12}{fit.n_points:>6}{fit.cx:>9.2f}{fit.cy:>9.2f}"
                  f"{fit.a:>8.2f}{fit.b:>8.2f}{np.degrees(fit.theta):>9.2f}"
                  f"{dev:>16.2f}{bs['tp']:>9}{bs['fp']:>9}{bs['fn']:>9}")
        else:
            print(f"{label:>12}{fit.n_points:>6}"
                  f"{'FAILED: ' + str(fit.problem):>50}{'--':>16}"
                  f"{bs['tp']:>9}{bs['fp']:>9}{bs['fn']:>9}")

    # ── 8. Plot: 2 Panels (Supervised | APMT), gleicher Frame, mit Achsen ────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="white", sharey=True)
    y_lo = float(np.min(r_holland)) - POLAR_RADIUS_BAND_PX
    y_hi = float(np.max(r_holland)) + POLAR_RADIUS_BAND_PX
    stroke = [mpatheffects.withStroke(linewidth=2.5, foreground="black")]

    for ax, label in zip(axes, ("Supervised", "APMT")):
        r = results[label]
        ax.set_facecolor("white")
        ax.pcolormesh(r['THETA_grid_deg'], r['R_grid'], r['cat'],
                     cmap=_POLAR_CMAP, norm=_POLAR_NORM, shading="nearest")
        ax.plot(theta_deg, r_holland, color=POLAR_HOLLAND_COLOR, lw=1.5,
               linestyle="-", zorder=5, label=r"Holland-Referenz $r_{Holland}(\theta)$")
        ax.plot(theta_deg, r_holland - 5, color=POLAR_BAND5_COLOR, lw=0.8,
               linestyle="--", zorder=4, label="±5 px Band")
        ax.plot(theta_deg, r_holland + 5, color=POLAR_BAND5_COLOR, lw=0.8,
               linestyle="--", zorder=4)
        if r['r_fit'] is not None:
            ax.plot(theta_deg, r['r_fit'], color=POLAR_FIT_COLOR, lw=1.6,
                   zorder=6, path_effects=stroke,
                   label=r"Prädiktion (Ellipsenfit) $r_{fit}(\theta)$")
        if r['contour_r'].size > 0:
            ax.scatter(r['contour_theta_deg'], r['contour_r'], s=4,
                      c=POLAR_CONTOUR_COLOR, zorder=6,
                      label="Extrahierte Außenkontur")
        ax.set_title(label)
        ax.set_xlabel("θ [°]")
        ax.set_xlim(0, 360)
        ax.set_xticks(np.arange(0, 361, 45))
        ax.set_ylim(y_lo, y_hi)

    axes[0].set_ylabel("r [px]")

    tp_patch = mpatches.Patch(facecolor=POLAR_TP / 255.0, edgecolor="none", label="TP (True Positive)")
    fp_patch = mpatches.Patch(facecolor=POLAR_FP / 255.0, edgecolor="none", label="FP (False Positive)")
    fn_patch = mpatches.Patch(facecolor=POLAR_FN / 255.0, edgecolor="none", label="FN (False Negative)")
    line_handles, _ = axes[0].get_legend_handles_labels()
    fig.legend(handles=[tp_patch, fp_patch, fn_patch] + line_handles,
              loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08),
              fontsize=9, framealpha=0.9)

    out_plot_dir = MASK_DIR / "Zwischen_Ergebnisse"
    out_plot_dir.mkdir(parents=True, exist_ok=True)
    out_plot_path = out_plot_dir / f"{recording_dir.name}_polar_sup_apmt_frame{frame_nr}.svg"
    fig.savefig(out_plot_path, format="svg", facecolor="white", bbox_inches="tight")
    print(f"\nPlot gespeichert: {out_plot_path}")

    plt.show()


if __name__ == "__main__":
    if "--polar" in sys.argv:
        main_polar()
    else:
        main()
