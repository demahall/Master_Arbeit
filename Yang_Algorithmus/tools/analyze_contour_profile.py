"""
analyze_contour_profile.py – Reine Prädiktions-Visualisierung: Maske, Außenkontur, Ellipsenfit, Winkelprofil
==============================================================================================================
Wählt Checkpoint + Aufnahme + Frame per Dialog (Muster identisch zu
analyze_inference_ellipsefit.py), führt eine Inferenz durch und erzeugt die
binäre Käfigmaske in 512er Netzwerkauflösung (DD#50: Arg-Max über die 2
Ausgabekanäle). KEIN Ground-Truth-Vergleich (keine TP/FP/FN-Einfärbung,
keine Holland-Referenzellipse) – reine Diagnostik des Modell-Outputs.

Außenkontur via centroid.extract_ring_contour() (DD#6, größte
RETR_EXTERNAL-Kontur ohne ConvexHull), Ellipsenfit via
centroid.fit_ellipse_direct() (cv2.fitEllipseDirect, Fitzgibbon-Pilu-Fisher
1999) – beide unverändert aus dem bestehenden Modul übernommen, keine
Reimplementierung.

Ausgabe (Output_Data/Yang_Algorithmus/Zwischen_Ergebnisse/):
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

Aufruf:
    python -m Yang_Algorithmus.tools.analyze_contour_profile

Reine Analyse/Diagnostik – kein Unit-Test, keine Assertions. Nicht Teil von
`python -m pytest Yang_Algorithmus/tests/`.
"""

import sys
import re
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt

from kaefigdynamik.inference.mittelpunkt_csv import _load_model_from_checkpoint
from diagnostics.analyze_inference_ellipsefit import (
    _pick_file,
    _pick_directory,
    _load_and_preprocess,
    _panel_base_image,
    _draw_ellipse,
    _ellipse_radius_at_angle,
    fit_ellipse_cv2,
    IMAGE_SIZE,
    CONTOUR_STRIDE,
    CONTOUR_COLOR,
    PRED_FIT_COLOR,
)
from kaefigdynamik.inference.centroid import extract_ring_contour
from kaefigdynamik.paths import BASE_TIF_DIR, MASK_DIR

ANGLE_CURVE_COLOR = "#000000"   # Schwarz – r_fit(theta), glatte Referenzkurve
ANGLE_STEP_DEG = 0.5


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

    # ── 3. Frame auswählen ───────────────────────────────────────────────────
    tif_path = _pick_file(
        title=f"Frame auswählen – Aufnahme: {recording_dir.name}",
        filetypes=[("TIF Bilder", "*.tif"), ("Alle Dateien", "*.*")],
        initial_dir=recording_dir,
    )
    frame_nr = int(re.search(r'(-?\d+)\.tif$', tif_path.name).group(1))
    print(f"Frame:      {frame_nr}  ({tif_path.name})")

    # ── 4. Modell laden + Inferenz ───────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt_info = _load_model_from_checkpoint(ckpt_path, device)
    print(f"Modell:     {ckpt_info}")

    tensor, _, _, _ = _load_and_preprocess(tif_path)
    with torch.no_grad():
        pred = model(tensor.to(device))          # [1, 2, 512, 512] Sigmoid je Kanal
    # Arg-max über die 2 Kanäle (Hintergrund/Käfig) statt festem 0.5-Threshold
    # auf nur einem Kanal (DD#50).
    pred_class = pred[0].argmax(dim=0).cpu().numpy()   # [512, 512]  0=Hintergrund, 1=Käfig
    pred_mask  = (pred_class == 1).astype(np.uint8)

    out_plot_dir = MASK_DIR / "Zwischen_Ergebnisse"
    out_plot_dir.mkdir(parents=True, exist_ok=True)

    # ── 5. Rohe Binärmaske als PNG (512×512, 0/255) ──────────────────────────
    mask_png_path = out_plot_dir / f"{recording_dir.name}_mask_frame{frame_nr}.png"
    cv2.imwrite(str(mask_png_path), (pred_mask * 255).astype(np.uint8))
    print(f"Maske gespeichert: {mask_png_path}")

    # ── 6. Außenkontur + Ellipsenfit ─────────────────────────────────────────
    points = extract_ring_contour(pred_mask)
    fit = fit_ellipse_cv2(points)

    base_img, _ = _panel_base_image(pred_mask, None)

    # ── 7. Konsolen-Report ────────────────────────────────────────────────────
    print(f"\n=== Konturprofil  |  Aufnahme: {recording_dir.name}  |  "
          f"Checkpoint: {ckpt_path.name} ===")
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

    # ── 8. SVG 1: Maske + Außenkontur (blaue x-Marker) ───────────────────────
    fig1, ax1 = plt.subplots(figsize=(7, 6.5), facecolor="white")
    ax1.set_facecolor("white")
    ax1.imshow(base_img)
    if len(points) > 0:
        thinned = points[::CONTOUR_STRIDE]
        ax1.scatter(thinned[:, 0], thinned[:, 1], marker="x", s=22,
                    c=CONTOUR_COLOR, linewidths=1.2, zorder=3,
                    label="Außenkontur (erkannt)")
        ax1.legend(loc="upper right", fontsize=8, framealpha=0.85)
    out1_path = out_plot_dir / f"{recording_dir.name}_mask_contour_frame{frame_nr}.svg"
    fig1.savefig(out1_path, format="svg", facecolor="white", bbox_inches="tight")
    print(f"Plot gespeichert: {out1_path}")

    # ── 9. SVG 2: Maske + Ellipsenfit ─────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(7, 6.5), facecolor="white")
    ax2.set_facecolor("white")
    ax2.imshow(base_img)
    if fit.ok:
        _draw_ellipse(ax2, fit.cx, fit.cy, fit.a, fit.b, fit.theta,
                      color=PRED_FIT_COLOR, label="Prädiktion (Ellipsenfit)")
        ax2.legend(loc="upper right", fontsize=8, framealpha=0.85)
    out2_path = out_plot_dir / f"{recording_dir.name}_mask_ellipsefit_frame{frame_nr}.svg"
    fig2.savefig(out2_path, format="svg", facecolor="white", bbox_inches="tight")
    print(f"Plot gespeichert: {out2_path}")

    # ── 10. SVG 3: Winkelprofil r(theta) – Kontur vs. Ellipsenfit ────────────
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
        out3_path = out_plot_dir / f"{recording_dir.name}_contour_angle_frame{frame_nr}.svg"
        fig3.savefig(out3_path, format="svg", facecolor="white", bbox_inches="tight")
        print(f"Plot gespeichert: {out3_path}")
    else:
        print("[WARN] Ellipsenfit fehlgeschlagen oder keine Konturpunkte – "
              "Winkelprofil-Plot entfällt.")

    plt.show()


if __name__ == "__main__":
    main()
