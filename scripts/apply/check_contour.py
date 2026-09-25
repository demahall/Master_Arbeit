"""check_contour.py – Visuelle Qualitätsprüfung einer Modell-Vorhersage OHNE Ground-Truth.

Führt eine Inferenz für EINEN Frame durch und erzeugt die binäre Käfigmaske
in 512er Netzwerkauflösung (DD#50: Arg-Max über die 2 Ausgabekanäle). KEIN
Ground-Truth-Vergleich (keine TP/FP/FN-Einfärbung, keine Holland-
Referenzellipse) – reine Diagnostik des Modell-Outputs, geeignet für neue
Aufnahmen ohne .mat/metadata.csv (Anwenden-Pfad).

Außenkontur via centroid.extract_ring_contour() (DD#6, größte
RETR_EXTERNAL-Kontur ohne ConvexHull), Ellipsenfit via
centroid.fit_ellipse_direct() (cv2.fitEllipseDirect, Fitzgibbon-Pilu-Fisher
1999) – beide unverändert aus dem bestehenden Modul übernommen, keine
Reimplementierung.

Ausgabe (--out_dir):
    {aufnahme}_mask_frame{n}.png              – rohe Binärmaske, 512×512, 0/255
    {aufnahme}_mask_contour_frame{n}.svg      – Maske (grau) + erkannte Außenkontur
                                                 (blaue "x"-Marker, ausgedünnt)
    {aufnahme}_mask_ellipsefit_frame{n}.svg   – Maske (grau) + Ellipsenfit-Kurve + Mittelpunkt
    {aufnahme}_contour_angle_frame{n}.svg     – Winkelprofil: r(θ) der extrahierten
                                                 Konturpunkte (blaue Marker) vs. r_fit(θ)
                                                 der gefitteten Ellipse (schwarze Kurve),
                                                 Ursprung = Ellipsenfit-Zentrum (cx, cy).
                                                 Zeigt, wo die rohe Kontur vom glatten
                                                 Fit abweicht (Rauschen/Einbuchtungen).

Konsole: frame_nr, n_points, cx_px, cy_px, a_px, b_px, theta_deg,
residual_rms, residual_max, fit_ms.

Verwendung
----------
    python -m scripts.apply.check_contour \\
        --tif_dir <Ordner> --checkpoint <checkpoint.pt> --frame <frame_nr> \\
        --out_dir <Ordner>

    # Ohne --frame: Dateiauswahl-Dialog für den zu prüfenden Frame.
    python -m scripts.apply.check_contour \\
        --tif_dir <Ordner> --checkpoint <checkpoint.pt> --out_dir <Ordner>

Reine Analyse/Diagnostik – kein Unit-Test, keine Assertions. Nicht Teil von
`python -m pytest tests/`.

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from kaefigdynamik.inference.model_loading import _load_model_from_checkpoint
from diagnostics.analyze_inference_ellipsefit import (
    _pick_file,
    _load_and_preprocess,
    _panel_base_image,
    _draw_ellipse,
    _ellipse_radius_at_angle,
    fit_ellipse_cv2,
    CONTOUR_STRIDE,
    CONTOUR_COLOR,
    PRED_FIT_COLOR,
)
from kaefigdynamik.inference.centroid import extract_ring_contour

ANGLE_CURVE_COLOR = "#000000"   # Schwarz – r_fit(theta), glatte Referenzkurve
ANGLE_STEP_DEG = 0.5

_FRAME_NR_RE = re.compile(r"(-?\d+)\.tif$")


def _resolve_frame_path(tif_dir: Path, frame_nr: int | None) -> Path:
    """Löst den zu prüfenden Frame auf: per --frame (exakte frame_nr) oder
    per Dateiauswahl-Dialog, wenn --frame fehlt.

    Parameters
    ----------
    tif_dir : Path
        Ordner mit .tif-Dateien.
    frame_nr : int or None
        Gesuchte frame_nr, oder None für den interaktiven Dialog.

    Returns
    -------
    tif_path : Path

    Raises
    ------
    FileNotFoundError
        Wenn frame_nr angegeben ist, aber kein passendes TIF gefunden wird.
    """
    if frame_nr is None:
        return _pick_file(
            title=f"Frame auswählen – Aufnahme: {tif_dir.name}",
            filetypes=[("TIF Bilder", "*.tif"), ("Alle Dateien", "*.*")],
            initial_dir=tif_dir,
        )

    for p in sorted(tif_dir.glob("*.tif")):
        m = _FRAME_NR_RE.search(p.name)
        if m is not None and int(m.group(1)) == frame_nr:
            return p
    raise FileNotFoundError(f"Kein TIF mit frame_nr={frame_nr} in {tif_dir} gefunden.")


def main(args_list: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Visuelle Qualitätsprüfung einer Modell-Vorhersage "
                    "(Maske, Außenkontur, Ellipsenfit, Winkelprofil) ohne "
                    "Ground-Truth."
    )
    parser.add_argument(
        "--tif_dir", required=True, type=Path,
        help="Ordner mit den .tif-Dateien der Aufnahme",
    )
    parser.add_argument(
        "--checkpoint", required=True, type=Path,
        help="Pfad zum Modell-Checkpoint (.pt)",
    )
    parser.add_argument(
        "--frame", type=int, default=None,
        help="frame_nr des zu prüfenden Bildes (ohne Angabe: Dateiauswahl-Dialog)",
    )
    parser.add_argument(
        "--out_dir", required=True, type=Path,
        help="Zielordner für PNG/SVG-Ausgaben",
    )
    args = parser.parse_args(args_list)

    if not args.tif_dir.exists():
        raise FileNotFoundError(f"Aufnahme-Ordner nicht gefunden: {args.tif_dir}")
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint nicht gefunden: {args.checkpoint}")

    tif_path = _resolve_frame_path(args.tif_dir, args.frame)
    m = _FRAME_NR_RE.search(tif_path.name)
    if m is None:
        raise ValueError(
            f"Dateiname entspricht nicht der Frame-Nummer-Konvention "
            f"('<...><ggf. Minus><Ziffern>.tif'): {tif_path.name}"
        )
    frame_nr = int(m.group(1))
    print(f"Aufnahme:   {args.tif_dir.name}")
    print(f"Frame:      {frame_nr}  ({tif_path.name})")

    # ── Modell laden + Inferenz ───────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt_info = _load_model_from_checkpoint(args.checkpoint, device)
    print(f"Modell:     {ckpt_info}")

    tensor, _, _, _ = _load_and_preprocess(tif_path)
    with torch.no_grad():
        pred = model(tensor.to(device))          # [1, 2, 512, 512] Sigmoid je Kanal
    # Arg-max über die 2 Kanäle (Hintergrund/Käfig) statt festem 0.5-Threshold
    # auf nur einem Kanal (DD#50).
    pred_class = pred[0].argmax(dim=0).cpu().numpy()   # [512, 512]  0=Hintergrund, 1=Käfig
    pred_mask = (pred_class == 1).astype(np.uint8)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ── Rohe Binärmaske als PNG (512×512, 0/255) ─────────────────────────────
    mask_png_path = args.out_dir / f"{args.tif_dir.name}_mask_frame{frame_nr}.png"
    cv2.imwrite(str(mask_png_path), (pred_mask * 255).astype(np.uint8))
    print(f"Maske gespeichert: {mask_png_path}")

    # ── Außenkontur + Ellipsenfit ─────────────────────────────────────────────
    points = extract_ring_contour(pred_mask)
    fit = fit_ellipse_cv2(points)

    base_img, _ = _panel_base_image(pred_mask, None)

    # ── Konsolen-Report ────────────────────────────────────────────────────────
    print(f"\n=== Konturprofil  |  Aufnahme: {args.tif_dir.name}  |  "
          f"Checkpoint: {args.checkpoint.name} ===")
    header = (f"{'frame_nr':>10}{'n':>6}{'cx_px':>9}{'cy_px':>9}{'a_px':>8}{'b_px':>8}"
              f"{'theta°':>9}{'res_rms':>10}{'res_max':>10}{'fit_ms':>9}")
    print(header)
    print("-" * len(header))
    if fit.ok:
        print(f"{frame_nr:>10}{fit.n_points:>6}{fit.cx:>9.2f}{fit.cy:>9.2f}"
              f"{fit.a:>8.2f}{fit.b:>8.2f}{np.degrees(fit.theta):>9.2f}"
              f"{fit.residual_rms:>10.4f}{fit.residual_max:>10.4f}{fit.fit_ms:>9.3f}")
    else:
        print(f"{frame_nr:>10}{fit.n_points:>6}"
              f"{'FAILED: ' + str(fit.problem):>50}{fit.fit_ms:>9.3f}")

    # ── SVG 1: Maske + Außenkontur (blaue x-Marker) ──────────────────────────
    fig1, ax1 = plt.subplots(figsize=(7, 6.5), facecolor="white")
    ax1.set_facecolor("white")
    ax1.imshow(base_img)
    if len(points) > 0:
        thinned = points[::CONTOUR_STRIDE]
        ax1.scatter(thinned[:, 0], thinned[:, 1], marker="x", s=22,
                    c=CONTOUR_COLOR, linewidths=1.2, zorder=3,
                    label="Außenkontur (erkannt)")
        ax1.legend(loc="upper right", fontsize=8, framealpha=0.85)
    out1_path = args.out_dir / f"{args.tif_dir.name}_mask_contour_frame{frame_nr}.svg"
    fig1.savefig(out1_path, format="svg", facecolor="white", bbox_inches="tight")
    print(f"Plot gespeichert: {out1_path}")

    # ── SVG 2: Maske + Ellipsenfit ────────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(7, 6.5), facecolor="white")
    ax2.set_facecolor("white")
    ax2.imshow(base_img)
    if fit.ok:
        _draw_ellipse(ax2, fit.cx, fit.cy, fit.a, fit.b, fit.theta,
                      color=PRED_FIT_COLOR, label="Prädiktion (Ellipsenfit)")
        ax2.legend(loc="upper right", fontsize=8, framealpha=0.85)
    out2_path = args.out_dir / f"{args.tif_dir.name}_mask_ellipsefit_frame{frame_nr}.svg"
    fig2.savefig(out2_path, format="svg", facecolor="white", bbox_inches="tight")
    print(f"Plot gespeichert: {out2_path}")

    # ── SVG 3: Winkelprofil r(theta) – Kontur vs. Ellipsenfit ────────────────
    if fit.ok and len(points) > 0:
        dx = points[:, 0] - fit.cx
        dy = points[:, 1] - fit.cy
        contour_r = np.hypot(dx, dy)
        contour_theta_deg = np.degrees(np.arctan2(dy, dx)) % 360

        theta_deg = np.arange(0, 360, ANGLE_STEP_DEG, dtype=np.float64)
        theta_rad = np.radians(theta_deg)
        r_fit = _ellipse_radius_at_angle(fit.a, fit.b, fit.theta, theta_rad)

        fig3, ax3 = plt.subplots(figsize=(9, 5), facecolor="white")
        ax3.set_facecolor("white")
        ax3.scatter(contour_theta_deg, contour_r, s=6, c=CONTOUR_COLOR,
                    zorder=3, label="Außenkontur (erkannt)")
        ax3.plot(theta_deg, r_fit, color=ANGLE_CURVE_COLOR, lw=1.6,
                 zorder=4, label=r"Ellipsenfit $r_{fit}(\theta)$")
        ax3.set_xlabel("θ [°]")
        ax3.set_ylabel("r [px]")
        ax3.set_xlim(0, 360)
        ax3.set_xticks(np.arange(0, 361, 45))
        ax3.legend(loc="upper right", fontsize=8, framealpha=0.85)
        out3_path = args.out_dir / f"{args.tif_dir.name}_contour_angle_frame{frame_nr}.svg"
        fig3.savefig(out3_path, format="svg", facecolor="white", bbox_inches="tight")
        print(f"Plot gespeichert: {out3_path}")
    else:
        print("[WARN] Ellipsenfit fehlgeschlagen oder keine Konturpunkte – "
              "Winkelprofil-Plot entfällt.")

    plt.show()


if __name__ == "__main__":
    main()
