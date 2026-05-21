"""
Interaktive Visualisierung – matplotlib (wissenschaftlicher Stil)
=================================================================
Alle Funktionen nutzen den normierten elliptischen Radius ρ auf der x-Achse.

ρ = r_pixel / R(θ)  wobei R(θ) = a·b / sqrt((b·cosθ)² + (a·sinθ)²)
ρ < 1 → innerhalb, ρ = 1 → exakt auf der Kante, ρ > 1 → außerhalb

Funktionen
----------
show_gradient(gray, mask, roi_data)
    Gradientenmagnitude als radiales Profil + 2D Heatmap (Hover aktiv)

show_residuals(gray, result, mask, roi_data)
    Fit-Residuen als radiales Profil + 2D Residuenheatmap

show_roi_steps(gray, coarse_mask, fine_mask, info, roi_data)
    Ouellet Fig. 3 Stil:
    Spalte (a) Gradient + Otsu-Schwellwert
    Spalte (b) Binärmaske nach Otsu
    Spalte (c) Finale Maske nach Dilatation

Verwendung
----------
    from ouellet_detector.viz_interactive import (
        show_gradient, show_residuals, show_roi_steps)

    show_gradient(gray, mask=ring_mask, roi_data=roi_data)
    show_residuals(gray, result, mask=ring_mask, roi_data=roi_data)
    show_roi_steps(gray, coarse_mask, fine_mask, info, roi_data)
"""

import numpy as np
import cv2
import matplotlib
matplotlib.use('macosx')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
from matplotlib.patches import Ellipse as MEllipse
from typing import Optional


from Ouellet_Algorithmus.Detector.gradient import compute_gradient_lines
from Ouellet_Algorithmus.Detector.dual_conic_fit import fit_dual_conic, build_coefficient_vectors
from Ouellet_Algorithmus.Detector.detector import OuelletEllipseDetector
from Ouellet_Algorithmus.Detector.gradient import _KX, _KY

# ─── Stil ────────────────────────────────────────────────────────────────────

_BG = 'white'
_AX_BG = '#f7f7f7'
_GRID_MJ = '#cccccc'
_GRID_MN = '#e8e8e8'
_SPINE = '#aaaaaa'
_TC = '#222222'

_C_SCATTER = '#aaaaaa'
_C_MEAN = '#c0392b'
_C_SIGMA = '#e74c3c'
_C_OTSU = '#2980b9'
_C_ACTIVE = '#27ae60'
_C_RESID = '#e67e22'
_C_DELTA = '#8e44ad'
_C_INACT = '#eeeeee'



# ─────────────────────────────────────────────────────────────────────────────
# Gradientenrichtung vs. Radialrichtung
# ─────────────────────────────────────────────────────────────────────────────

def show_gradient_direction(gray: np.ndarray,
                            mask: np.ndarray,
                            roi_data: dict):
    """
    (A) Winkel δ zwischen Gradientenrichtung und elliptischer Normalen.

    Auf einer sauberen Kante sollte δ ≈ 0° sein (Gradient zeigt radial).
    Breite Verteilung → Rauschen / Störstrukturen / schlechte Beleuchtung.

    Links : 2D-Karte von |δ| (farbkodiert auf Bild)
    Rechts: Histogramm von |δ| über alle aktiven Pixel
    """
    gray = _to_gray(gray)
    mag, Iu, Iv = _gradient_full(gray)

    cx, cy, a, b, ang_deg = roi_data['ellipse_fit']
    ang_rad = np.radians(ang_deg)
    cos_a, sin_a = np.cos(-ang_rad), np.sin(-ang_rad)

    ys, xs = np.where(mask > 0)
    Iu_px = Iu[ys, xs]
    Iv_px = Iv[ys, xs]
    mag_px = mag[ys, xs]

    # Rotierte Relativposition im Ellipsen-Hauptachsensystem
    du = xs.astype(np.float64) - cx
    dv = ys.astype(np.float64) - cy
    du_r = du * cos_a - dv * sin_a
    dv_r = du * sin_a + dv * cos_a

    # Ellipsen-Normale im Hauptachsensystem: n_rot = (du_r/a², dv_r/b²)
    # Zurückrotieren ins Bildkoordinatensystem
    nx_r = du_r / (a ** 2)
    ny_r = dv_r / (b ** 2)
    nx = nx_r * np.cos(ang_rad) - ny_r * np.sin(ang_rad)
    ny = nx_r * np.sin(ang_rad) + ny_r * np.cos(ang_rad)
    n_norm = np.sqrt(nx ** 2 + ny ** 2) + 1e-10

    # Gradient normieren
    g_norm = mag_px + 1e-10
    dot = (Iu_px * nx + Iv_px * ny) / (g_norm * n_norm)
    dot = np.clip(dot, -1.0, 1.0)

    # |δ| ∈ [0°, 90°]
    delta_deg = np.degrees(np.arccos(np.abs(dot)))

    delta_map = np.full(gray.shape, np.nan, dtype=np.float32)
    delta_map[ys, xs] = delta_deg.astype(np.float32)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=_BG)
    fig.suptitle("(A) Gradientenrichtung vs. elliptische Normale  |δ|",
                 color=_TC, fontsize=13, fontweight='bold')

    # ── Links: 2D-Karte ───────────────────────────────────────────────────
    ax = axes[0]
    # Hintergrund grau für inaktive Pixel
    bg_rgb = np.full((*gray.shape, 3), int(0xee), dtype=np.uint8)
    ax.imshow(bg_rgb, interpolation='nearest', origin='upper')

    masked = np.ma.masked_invalid(delta_map)
    im = ax.imshow(masked, cmap='RdYlGn_r', vmin=0, vmax=90,
                   interpolation='nearest', alpha=0.9, origin='upper')
    _add_colorbar(fig, ax, im, label='|δ|  [°]')

    _style_image_ax(ax,
                    title='2D-Karte |δ|  (grau=inaktiv | grün=radial | rot=tangential)',
                    xlabel='u [px]', ylabel='v [px]')
    patch = mpatches.Patch(facecolor=_C_INACT, edgecolor=_SPINE,
                           linewidth=0.8, label='Inaktiv (außerh. ROI)')
    ax.legend(handles=[patch], fontsize=8, labelcolor=_TC,
              facecolor='white', edgecolor=_SPINE, loc='lower right')
    _add_hover(fig, ax, np.nan_to_num(delta_map), '|δ| [°]')

    # ── Rechts: Histogramm ────────────────────────────────────────────────
    ax = axes[1]
    ax.set_facecolor(_AX_BG)
    n, bins, patches = ax.hist(delta_deg, bins=45, range=(0, 90),
                               color=_C_DELTA, edgecolor='white',
                               linewidth=0.4, alpha=0.85,
                               label='Anzahl Pixel')
    ax.axvline(delta_deg.mean(), color=_C_MEAN, linewidth=2.0,
               linestyle='--',
               label=f'Mittelwert μ = {delta_deg.mean():.1f}°')
    ax.axvline(0, color=_C_ACTIVE, linewidth=1.5,
               linestyle=':', label='Ideal δ = 0°')

    _style_profile(ax,
                   xlabel='|δ|  [°]   (0° = radial, 90° = tangential)',
                   ylabel='Anzahl Pixel')
    ax.set_xlim(0, 90)
    _legend(ax)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show(block=True)
    plt.close('all')


# ─────────────────────────────────────────────────────────────────────────────
# Winkelaufgelöste Residuen
# ─────────────────────────────────────────────────────────────────────────────

def show_angular_residuals(gray: np.ndarray,
                           result,
                           mask: np.ndarray,
                           roi_data: dict,
                           n_bins: int = 36):
    """
    (B) Fit-Residuen aufgelöst nach dem Umfangswinkel θ.

    Zeigt wo der Algorithmus lokal schlechter fittet (Käfigtaschen,
    Fasen, Reflexionen, Außenring-Interferenz).

    Links : Polar-Plot: mittleres Residuum vs. θ (0°–360°)
    Rechts: Kartesischer Plot: Residuum vs. θ (Scatter + Mittelwert)
    """
    gray = _to_gray(gray)
    res_img, residuals, positions = _compute_residual_image(gray, result, mask)

    cx, cy, a, b, ang_deg = roi_data['ellipse_fit']
    ang_rad = np.radians(ang_deg)
    cos_a, sin_a = np.cos(-ang_rad), np.sin(-ang_rad)

    # Winkel θ für jeden aktiven Pixel (im Ellipsen-Hauptachsensystem)
    du = positions[:, 0] - cx
    dv = positions[:, 1] - cy
    du_r = du * cos_a - dv * sin_a
    dv_r = du * sin_a + dv * cos_a
    theta_rad = np.arctan2(dv_r, du_r)  # [-π, π]
    theta_deg = np.degrees(theta_rad) % 360  # [0°, 360°]

    # Binned mean Residuum pro Winkelbin
    bin_edges = np.linspace(0, 360, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_means = np.zeros(n_bins)
    bin_stds = np.zeros(n_bins)

    for i in range(n_bins):
        sel = (theta_deg >= bin_edges[i]) & (theta_deg < bin_edges[i + 1])
        if sel.sum() > 0:
            bin_means[i] = residuals[sel].mean()
            bin_stds[i] = residuals[sel].std()

    global_mean = bin_means.mean()
    max_idx = np.argmax(bin_means)

    # ── Figure: 1 × 2 ────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(15, 7), facecolor=_BG)
    fig.suptitle("(B) Winkelaufgelöste Fit-Residuen  r(θ)",
                 color=_TC, fontsize=13, fontweight='bold')

    gs = gridspec.GridSpec(1, 2, figure=fig,
                           left=0.06, right=0.97,
                           wspace=0.35, top=0.90, bottom=0.10)

    # ── Links: Polar-Plot ─────────────────────────────────────────────────
    ax_p = fig.add_subplot(gs[0, 0], projection='polar')
    ax_p.set_facecolor(_AX_BG)

    th = np.radians(bin_centers)
    thc = np.append(th, th[0])
    mc = np.append(bin_means, bin_means[0])
    sc = np.append(bin_stds, bin_stds[0])

    ax_p.plot(thc, mc, color=_C_RESID, linewidth=2.0,
              label='Mittl. Residuum r(θ)')
    ax_p.fill_between(thc, np.clip(mc - sc, 0, None), mc + sc,
                      alpha=0.25, color=_C_RESID,
                      label='±1σ Streuung')
    ax_p.plot(thc, np.full_like(thc, global_mean),
              color=_C_MEAN, linewidth=1.2, linestyle='--',
              label=f'Global μ = {global_mean:.4f}')

    ax_p.set_theta_zero_location('E')
    ax_p.set_theta_direction(1)
    ax_p.set_title('Polarplot: r(θ)', color=_TC, fontsize=10, pad=15)
    ax_p.tick_params(colors=_TC, labelsize=8)
    ax_p.set_rlabel_position(45)

    # Radiusbeschriftung
    r_ticks = ax_p.get_yticks()
    #ax_p.set_yticklabels([f'{v:.4f}' for v in r_ticks],
                         #color=_TC, fontsize=7)

    ax_p.grid(True, color=_GRID_MJ, linewidth=0.6)
    ax_p.legend(fontsize=8, loc='upper right',
                bbox_to_anchor=(1.4, 1.15), labelcolor=_TC,
                facecolor='white', edgecolor=_SPINE)

    # Hotspot
    ax_p.annotate(f'{bin_centers[max_idx]:.0f}°\nmax={bin_means[max_idx]:.4f}',
                  xy=(th[max_idx], bin_means[max_idx]),
                  xytext=(th[max_idx] + 0.35, bin_means[max_idx] * 1.18),
                  color='#e74c3c', fontsize=8, fontweight='bold',
                  arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.0))

    # ── Rechts: Kartesischer Plot ─────────────────────────────────────────
    ax_c = fig.add_subplot(gs[0, 1])
    ax_c.scatter(theta_deg, residuals, s=1.5, alpha=0.25,
                 color=_C_SCATTER, linewidths=0,
                 rasterized=True, label='r_i pro Pixel')
    ax_c.fill_between(bin_centers, np.clip(bin_means - bin_stds, 0, None),
                      bin_means + bin_stds, alpha=0.30, color=_C_RESID)
    ax_c.plot(bin_centers, bin_means, color=_C_RESID,
              linewidth=2.0, label='Mittl. Residuum r(θ)  ± 1σ')
    ax_c.axhline(global_mean, color=_C_MEAN, linewidth=1.5,
                 linestyle='--', label=f'Global μ = {global_mean:.4f}')
    ax_c.axvspan(bin_edges[max_idx], bin_edges[max_idx + 1],
                 alpha=0.15, color='#e74c3c',
                 label=f'Max-Residuum @ {bin_centers[max_idx]:.0f}°')

    # σ-Band Annotation
    _sigma_annotation(ax_c, bin_centers, bin_means, bin_stds,
                      label_text='±1σ: Streuung der\nResiduen pro\nWinkelbin')

    _style_profile(ax_c,
                   xlabel='Umfangswinkel θ [°]  (im Ellipsen-Hauptachsensystem)',
                   ylabel='Residuum  |K_i · Θ|',
                   title='Kartesisch: r(θ)  vs.  θ')
    ax_c.set_xlim(0, 360)
    ax_c.set_xticks(np.arange(0, 361, 45))
    _legend(ax_c)

    plt.show(block=True)
    plt.close('all')


def show_gradient(gray: np.ndarray,
                  mask: Optional[np.ndarray] = None,
                  roi_data: Optional[dict] = None):
    """Gradientenmagnitude: 2D Heatmap + radiales Profil."""
    gray = _to_gray(gray)
    mag = _gradient_mag(gray)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=_BG)
    fig.suptitle("Gradientenmagnitude  ||∇I||",
                 color=_TC, fontsize=13, fontweight='bold')

    # ── Links: 2D Heatmap ─────────────────────────────────────────────────
    ax = axes[0]
    disp = mag.copy()
    if mask is not None:
        disp[mask == 0] = 0
    rgb = _mag_to_rgb_with_inactive(disp, mask)
    im_plot = ax.imshow(rgb, interpolation='nearest', origin='upper')

    # Colorbar mit korrektem Mapping
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    vmax_m = disp.max() or 1.0
    sm = ScalarMappable(cmap='inferno', norm=Normalize(0, vmax_m))
    sm.set_array([])
    _add_colorbar(fig, ax, sm, label='||∇I||  [Graustufen/px]')

    _style_image_ax(ax,
                    title='2D Heatmap  (grau = inaktiv)',
                    xlabel='u [px]', ylabel='v [px]')
    # Legende: inaktiv = grau
    patch = mpatches.Patch(facecolor=_C_INACT, edgecolor=_SPINE,
                           linewidth=0.8, label='Inaktiv (außerh. ROI)')
    ax.legend(handles=[patch], fontsize=8, labelcolor=_TC,
              facecolor='white', edgecolor=_SPINE, loc='lower right')
    _add_hover(fig, ax, disp, '||∇I||')

    # ── Rechts: Radiales Profil ───────────────────────────────────────────
    ax = axes[1]
    if roi_data is not None and mask is not None:
        rho, mag_vals = _get_radial_values(mag, mask, roi_data)
        rho_bins, means, stds = _bin_profile(rho, mag_vals)

        ax.scatter(rho, mag_vals, s=2.0, alpha=0.35, color=_C_SCATTER,
                   linewidths=0, label='||∇I|| pro Pixel', rasterized=True)
        ax.fill_between(rho_bins,
                        np.clip(means - stds, 0, None), means + stds,
                        alpha=0.25, color=_C_SIGMA)
        ax.plot(rho_bins, means, color=_C_MEAN, linewidth=2.0,
                label='Mittelwert  ± 1σ')
        ax.axvline(1.0, color='#555555', linewidth=1.0,
                   linestyle=':', label='ρ = 1  (Ellipsenkante)')

        _sigma_annotation(ax, rho_bins, means, stds)
        _legend(ax)
    else:
        vals = mag[mask > 0] if mask is not None else mag.flatten()
        ax.hist(vals, bins=64, color='#4a90d9',
                edgecolor='white', linewidth=0.3, alpha=0.85)

    _style_profile(ax,
                   xlabel='Normierter elliptischer Radius  ρ',
                   ylabel='||∇I||  [Graustufen/px]',
                   title='Radiales Profil  ||∇I|| vs ρ')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show(block=True)
    plt.close('all')

# ─────────────────────────────────────────────────────────────────────────────
# show_residuals
# ─────────────────────────────────────────────────────────────────────────────

def show_residuals(gray: np.ndarray,
                   result,
                   mask: Optional[np.ndarray] = None,
                   roi_data: Optional[dict] = None):

    """Fit-Residuen: 2D Heatmap + radiales Profil."""

    gray = _to_gray(gray)
    res_img, residuals, positions = _compute_residual_image(gray, result, mask)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=_BG)
    fig.suptitle("Fit-Residuen  r_i = |K_i · Θ|  (Eq. 7)",
                 color=_TC, fontsize=13, fontweight='bold')

    # ── Links: 2D Heatmap ─────────────────────────────────────────────────
    ax = axes[0]
    vmax = float(np.percentile(residuals, 95)) if len(residuals) else 1.0
    rgb = _residual_to_rgb_with_inactive(res_img, mask, vmax)
    ax.imshow(rgb, interpolation='nearest', origin='upper')

    # ROI-Konturlinie
    if mask is not None:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            c = c[:, 0, :]
            ax.plot(c[:, 0], c[:, 1], color='black',
                    linewidth=0.8, alpha=0.5)

    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    sm = ScalarMappable(cmap='jet', norm=Normalize(0, vmax))
    sm.set_array([])
    _add_colorbar(fig, ax, sm, label='Residuum  |K_i · Θ|')

    # Ellipse
    cx_ = result.x_center
    cy_ = result.y_center
    a_ = result.a
    b_ = result.b
    if a_ > 0 and b_ > 0:
        e = MEllipse((cx_, cy_), 2 * a_, 2 * b_,
                     angle=result.angle_deg,
                     fill=False, edgecolor='#2ecc71', linewidth=1.5)
        ax.add_patch(e)
        ax.plot(cx_, cy_, '+', color='#2ecc71',
                markersize=12, markeredgewidth=1.5)

    _style_image_ax(ax,
                    title='2D Residuenheatmap  (grau=inaktiv | grün=Ellipse)',
                    xlabel='u [px]', ylabel='v [px]')
    patch_in = mpatches.Patch(facecolor=_C_INACT, edgecolor=_SPINE,
                              linewidth=0.8, label='Inaktiv (außerh. ROI)')
    patch_el = mpatches.Patch(facecolor='none', edgecolor='#2ecc71',
                              linewidth=1.5, label='Detektierte Ellipse')
    ax.legend(handles=[patch_in, patch_el], fontsize=8, labelcolor=_TC,
              facecolor='white', edgecolor=_SPINE, loc='lower right')
    _add_hover(fig, ax, res_img, 'Residuum')

    # ── Rechts: Radiales Profil ───────────────────────────────────────────
    ax = axes[1]
    if roi_data is not None and mask is not None and len(positions):
        cx2, cy2, a2, b2, ang2 = roi_data['ellipse_fit']
        ang_r2 = np.radians(ang2)
        ca, sa = np.cos(-ang_r2), np.sin(-ang_r2)
        du = positions[:, 0] - cx2
        dv = positions[:, 1] - cy2
        du_r = du * ca - dv * sa
        dv_r = du * sa + dv * ca
        rho = np.sqrt((du_r / a2) ** 2 + (dv_r / b2) ** 2)
        rho_bins, means, stds = _bin_profile(rho, residuals)

        ax.scatter(rho, residuals, s=2.0, alpha=0.35, color=_C_SCATTER,
                   linewidths=0, label='r_i pro Pixel', rasterized=True)
        ax.fill_between(rho_bins, np.clip(means - stds, 0, None), means + stds,
                        alpha=0.3, color=_C_RESID)
        ax.plot(rho_bins, means, color=_C_RESID, linewidth=2.0,
                label='Mittl. Residuum  ± 1σ')
        ax.axvline(1.0, color='#555555', linewidth=1.0,
                   linestyle=':', label='ρ = 1  (Ellipsenkante)')

        _sigma_annotation(ax, rho_bins, means, stds,
                          label_text='±1σ: Streuung der\nResiduen um\nden Mittelwert')
        _legend(ax)

    _style_profile(ax,
                   xlabel='Normierter elliptischer Radius  ρ',
                   ylabel='Residuum  |K_i · Θ|',
                   title='Radiales Profil  Residuum vs ρ')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show(block=True)
    plt.close('all')


# ─────────────────────────────────────────────────────────────────────────────
# show_roi_steps  (Ouellet Fig. 3 Stil)
# ─────────────────────────────────────────────────────────────────────────────

def show_roi_steps(gray, coarse_mask, fine_mask, info, roi_data):
    gray = _to_gray(gray)
    mag = _gradient_mag(gray)
    mag_roi = mag.copy()
    mag_roi[coarse_mask == 0] = 0

    binary = _otsu_binary(mag_roi, info.threshold_abs, coarse_mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dil1 = cv2.bitwise_and(cv2.dilate(binary, kernel), coarse_mask)

    rho_all, mag_all = _get_radial_values(mag, coarse_mask, roi_data)
    rho_bins, means, stds = _bin_profile(rho_all, mag_all)

    rho_otsu = rho_all[mag_all >= info.threshold_abs]
    rho_dil1 = _mask_to_rho(dil1, roi_data)
    rho_dil2 = _mask_to_rho(fine_mask, roi_data)

    fig = plt.figure(figsize=(16, 10), facecolor=_BG)
    fig.suptitle(
        "ROI-Identifikation nach Ouellet & Hébert (2007)  –  "
        "Radiales Gradientenprofil",
        color=_TC, fontsize=13, fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig,
                           hspace=0.10, wspace=0.14,
                           left=0.07, right=0.97,
                           top=0.93, bottom=0.09,
                           height_ratios=[1, 1.2])

    steps = [
        ('(a)  Gradient + Otsu-Schwellwert',
         coarse_mask, rho_otsu, True, False),
        ('(b)  Binärmaske nach Otsu',
         binary, rho_dil1, False, False),
        ('(c)  Finale Maske (2× Dilatation)',
         fine_mask, rho_dil2, False, True),
    ]

    for col, (title, step_mask, rho_active, show_otsu, is_final) in enumerate(steps):
        ax_img = fig.add_subplot(gs[0, col])
        ax_prof = fig.add_subplot(gs[1, col])

        _plot_step_image(ax_img, gray, step_mask, coarse_mask, is_final)
        ax_img.set_title(title, color=_TC, fontsize=10.5,
                         fontweight='bold', pad=6)
        _style_image_ax(ax_img, xlabel='u [px]',
                        ylabel='v [px]' if col == 0 else '')

        _plot_radial_step(ax_prof, rho_all, mag_all,
                          rho_bins, means, stds,
                          rho_active, info.threshold_abs,
                          show_otsu=show_otsu,
                          show_xlabel=(col == 1),
                          show_ylabel=(col == 0),
                          show_sigma_annot=(col == 0))
        if col > 0:
            ax_prof.tick_params(labelleft=False)

    plt.show(block=True)
    plt.close('all')


# ─────────────────────────────────────────────────────────────────────────────
# Radiale Profil-Plots
# ─────────────────────────────────────────────────────────────────────────────

def _plot_radial_gradient(ax, mag, mask, roi_data):
    rho, mag_vals = _get_radial_values(mag, mask, roi_data)
    rho_bins, means, stds = _bin_profile(rho, mag_vals)
    ax.scatter(rho, mag_vals, s=2.0, alpha=0.35, color=_C_SCATTER,
               linewidths=0, label='||∇I|| pro Pixel', rasterized=True)
    ax.fill_between(rho_bins, np.clip(means - stds, 0, None), means + stds,
                    alpha=0.25, color=_C_SIGMA)
    ax.plot(rho_bins, means, color=_C_MEAN, linewidth=2.0,
            label='Mittelwert  ± σ')
    ax.axvline(1.0, color='#555555', linewidth=1.0,
               linestyle=':', label='ρ = 1 (Ellipsenkante)')
    ax.set_xlabel('Normierter elliptischer Radius  ρ', color=_TC)
    ax.set_ylabel('||∇I||  [Graustufen/px]', color=_TC)
    _legend(ax);
    _style_profile(ax)


def _plot_radial_data(ax, vals, positions, roi_data,
                      ylabel, c_scatter, c_mean,
                      label_data, label_mean):
    cx, cy, a, b, ang_deg = roi_data['ellipse_fit']
    ang_rad = np.radians(ang_deg)
    cos_a, sin_a = np.cos(-ang_rad), np.sin(-ang_rad)
    du = positions[:, 0] - cx
    dv = positions[:, 1] - cy
    du_r = du * cos_a - dv * sin_a
    dv_r = du * sin_a + dv * cos_a
    rho = np.sqrt((du_r / a) ** 2 + (dv_r / b) ** 2)
    rho_bins, means, stds = _bin_profile(rho, vals)

    ax.scatter(rho, vals, s=2.0, alpha=0.35, color=c_scatter,
               linewidths=0, label=label_data, rasterized=True)
    ax.fill_between(rho_bins, np.clip(means - stds, 0, None), means + stds,
                    alpha=0.25, color=c_mean)
    ax.plot(rho_bins, means, color=c_mean, linewidth=2.0, label=label_mean)
    ax.axvline(1.0, color='#555555', linewidth=1.0,
               linestyle=':', label='ρ = 1')
    ax.set_xlabel('Normierter elliptischer Radius  ρ', color=_TC)
    ax.set_ylabel(ylabel, color=_TC)
    _legend(ax);
    _style_profile(ax)


def _plot_radial_step(ax, rho_all, mag_all, rho_bins, mean_vals, std_vals,
                      rho_active, thresh, show_otsu=False, show_xlabel=True):
    ax.scatter(rho_all, mag_all, s=1.2, alpha=0.2, color=_C_SCATTER,
               linewidths=0, rasterized=True)
    ax.fill_between(rho_bins, mean_vals - std_vals, mean_vals + std_vals,
                    alpha=0.2, color=_C_SIGMA)
    ax.plot(rho_bins, mean_vals, color=_C_MEAN, linewidth=1.8)

    if len(rho_active) > 0:
        rlo, rhi = rho_active.min(), rho_active.max()
        ax.axvspan(rlo, rhi, alpha=0.15, color=_C_ACTIVE,
                   label=f'Aktiv  ρ ∈ [{rlo:.2f}, {rhi:.2f}]')
        ax.axvline(rlo, color=_C_ACTIVE, linewidth=1.2, linestyle='--')
        ax.axvline(rhi, color=_C_ACTIVE, linewidth=1.2, linestyle='--')

    if show_otsu:
        ax.axhline(thresh, color=_C_OTSU, linewidth=1.8,
                   linestyle='--', label=f'Otsu  T = {thresh:.1f}')

    ax.axvline(1.0, color='#888888', linewidth=1.0, linestyle=':')
    ax.set_xlim(rho_all.min() - 0.01, rho_all.max() + 0.01)
    ax.set_ylim(0, mag_all.max() * 1.05)
    if show_xlabel:
        ax.set_xlabel('Normierter elliptischer Radius  ρ',
                      color=_TC, fontsize=9)
    ax.set_ylabel('||∇I||', color=_TC, fontsize=9)
    _legend(ax, fontsize=8);
    _style_profile(ax)


def _plot_step_image(ax, gray, step_mask, coarse_mask, highlight_final):
    rgb = np.stack([gray, gray, gray], axis=2).copy()
    blue_ov = rgb.copy()
    blue_ov[coarse_mask > 0] = np.clip(
        blue_ov[coarse_mask > 0] * 0.6 + np.array([180, 200, 230]) * 0.4,
        0, 255).astype(np.uint8)
    cv2.addWeighted(blue_ov, 0.4, rgb, 0.6, 0, rgb)
    if step_mask is not None and (step_mask > 0).any():
        col = np.array([50, 180, 80]) if highlight_final else np.array([220, 220, 220])
        w_ov = rgb.copy()
        w_ov[step_mask > 0] = np.clip(
            w_ov[step_mask > 0] * 0.2 + col * 0.8, 0, 255).astype(np.uint8)
        cv2.addWeighted(w_ov, 0.75, rgb, 0.25, 0, rgb)
    ax.imshow(rgb, interpolation='nearest')
    ax.set_xticks([]);
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(_SPINE)


def _plot_histogram_fallback(ax, mag, mask):
    vals = mag[mask > 0] if mask is not None else mag.flatten()
    ax.hist(vals, bins=64, color='#4a90d9', edgecolor='white',
            linewidth=0.3, alpha=0.85)
    ax.set_xlabel('||∇I||', color=_TC)
    ax.set_ylabel('Häufigkeit', color=_TC)
    _style_profile(ax)


# ─────────────────────────────────────────────────────────────────────────────
# Radiales Profil – Kernfunktionen
# ─────────────────────────────────────────────────────────────────────────────

def _get_radial_values(mag, mask, roi_data):
    cx, cy, a, b, ang_deg = roi_data['ellipse_fit']
    ang_rad = np.radians(ang_deg)
    cos_a, sin_a = np.cos(-ang_rad), np.sin(-ang_rad)
    ys, xs = np.where(mask > 0)
    du = xs.astype(np.float64) - cx
    dv = ys.astype(np.float64) - cy
    du_r = du * cos_a - dv * sin_a
    dv_r = du * sin_a + dv * cos_a
    rho = np.sqrt((du_r / a) ** 2 + (dv_r / b) ** 2)
    return rho, mag[ys, xs]


def _bin_profile(rho, vals, n_bins=60):
    edges = np.linspace(rho.min(), rho.max(), n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    means = np.zeros(n_bins);
    stds = np.zeros(n_bins)
    for i in range(n_bins):
        sel = (rho >= edges[i]) & (rho < edges[i + 1])
        if sel.sum() > 0:
            means[i] = vals[sel].mean()
            stds[i] = vals[sel].std()
    return centers, means, stds


def _mask_to_rho(mask, roi_data):
    cx, cy, a, b, ang_deg = roi_data['ellipse_fit']
    ang_rad = np.radians(ang_deg)
    cos_a, sin_a = np.cos(-ang_rad), np.sin(-ang_rad)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return np.array([])
    du_r = (xs - cx) * cos_a - (ys - cy) * sin_a
    dv_r = (xs - cx) * sin_a + (ys - cy) * cos_a
    return np.sqrt((du_r / a) ** 2 + (dv_r / b) ** 2)


def _plot_radial_step(ax, rho_all, mag_all, rho_bins, mean_vals, std_vals,
                      rho_active, thresh,
                      show_otsu=False, show_xlabel=True,
                      show_ylabel=True, show_sigma_annot=False):
    ax.scatter(rho_all, mag_all, s=1.2, alpha=0.20, color=_C_SCATTER,
               linewidths=0, rasterized=True)
    ax.fill_between(rho_bins, mean_vals - std_vals, mean_vals + std_vals,
                    alpha=0.20, color=_C_SIGMA)
    ax.plot(rho_bins, mean_vals, color=_C_MEAN, linewidth=1.8,
            label='Mittelwert  ± 1σ')

    if len(rho_active) > 0:
        rlo, rhi = rho_active.min(), rho_active.max()
        ax.axvspan(rlo, rhi, alpha=0.15, color=_C_ACTIVE,
                   label=f'Aktiv  [{rlo:.2f}, {rhi:.2f}]')
        ax.axvline(rlo, color=_C_ACTIVE, linewidth=1.2, linestyle='--')
        ax.axvline(rhi, color=_C_ACTIVE, linewidth=1.2, linestyle='--')

    if show_otsu:
        ax.axhline(thresh, color=_C_OTSU, linewidth=1.8,
                   linestyle='--', label=f'Otsu  T = {thresh:.1f}')

    ax.axvline(1.0, color='#777777', linewidth=1.0, linestyle=':',
               label='ρ = 1')
    ax.set_xlim(rho_all.min() - 0.01, rho_all.max() + 0.01)
    ax.set_ylim(0, mag_all.max() * 1.10)

    xlabel = 'Normierter elliptischer Radius  ρ' if show_xlabel else ''
    ylabel = '||∇I||' if show_ylabel else ''
    _style_profile(ax, xlabel=xlabel, ylabel=ylabel)

    if show_sigma_annot:
        _sigma_annotation(ax, rho_bins, mean_vals, std_vals)
    _legend(ax, fontsize=7.5)


def _plot_step_image(ax, gray, step_mask, coarse_mask, highlight_final):
    rgb = np.stack([gray] * 3, axis=2).copy()
    ov = rgb.copy()
    ov[coarse_mask > 0] = np.clip(
        ov[coarse_mask > 0] * 0.6 + np.array([180, 200, 230]) * 0.4,
        0, 255).astype(np.uint8)
    cv2.addWeighted(ov, 0.35, rgb, 0.65, 0, rgb)
    if step_mask is not None and (step_mask > 0).any():
        col = np.array([50, 180, 80]) if highlight_final else np.array([210, 210, 210])
        ov2 = rgb.copy()
        ov2[step_mask > 0] = np.clip(
            ov2[step_mask > 0] * 0.2 + col * 0.8, 0, 255).astype(np.uint8)
        cv2.addWeighted(ov2, 0.75, rgb, 0.25, 0, rgb)
    ax.imshow(rgb, interpolation='nearest', origin='upper')


# ─────────────────────────────────────────────────────────────────────────────
# Farb-Hilfsfunktionen (aktiv/inaktiv Trennung)
# ─────────────────────────────────────────────────────────────────────────────

def _mag_to_rgb_with_inactive(mag, mask):
    """Inferno-Heatmap, inaktive Pixel = hellgrau."""
    vmax = mag.max() + 1e-6
    norm = np.clip(mag / vmax, 0, 1)
    cmap = plt.cm.inferno
    rgb = (cmap(norm)[:, :, :3] * 255).astype(np.uint8)
    if mask is not None:
        gray_val = np.array([220, 220, 220], dtype=np.uint8)
        rgb[mask == 0] = gray_val
    return rgb


def _residual_to_rgb_with_inactive(res_img, mask, vmax):
    """JET-Heatmap für Residuen, inaktive Pixel = hellgrau."""
    norm = np.clip(res_img / (vmax + 1e-10), 0, 1)
    cmap = plt.cm.jet
    rgb = (cmap(norm)[:, :, :3] * 255).astype(np.uint8)
    if mask is not None:
        rgb[mask == 0] = np.array([220, 220, 220], dtype=np.uint8)
    # Pixel ohne Daten (res=0 außerhalb Maske) ebenfalls grau
    rgb[(res_img == 0) & (mask == 0 if mask is not None
                          else np.ones_like(res_img, bool))] = \
        np.array([220, 220, 220], dtype=np.uint8)
    return rgb


# ─────────────────────────────────────────────────────────────────────────────
# Interne Hilfsfunktionen
# ─────────────────────────────────────────────────────────────────────────────

def _to_gray(img):
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _gradient_mag(gray):

    g = gray.astype(np.float64)
    return np.sqrt(cv2.filter2D(g, cv2.CV_64F, _KX) ** 2 +
                   cv2.filter2D(g, cv2.CV_64F, _KY) ** 2)


def _gradient_full(gray):

    g = gray.astype(np.float64)
    Iu = cv2.filter2D(g, cv2.CV_64F, _KX)
    Iv = cv2.filter2D(g, cv2.CV_64F, _KY)
    return np.sqrt(Iu ** 2 + Iv ** 2), Iu, Iv


def _otsu_binary(mag_masked, thresh_abs, coarse_mask):
    binary = np.zeros(mag_masked.shape, dtype=np.uint8)
    binary[(coarse_mask > 0) & (mag_masked >= thresh_abs)] = 255
    return binary


def _compute_residual_image(gray, result, mask):

    g = gray.astype(np.float64)
    lines, weights, positions = compute_gradient_lines(g, mask)
    lines_n, _ = OuelletEllipseDetector._normalize(lines, positions)
    weights_n = weights / (weights.max() + 1e-10)
    theta, _ = fit_dual_conic(lines_n, weights_n)
    K_prime, c_sq = build_coefficient_vectors(lines_n)
    K_full = np.column_stack([K_prime, c_sq])
    residuals = np.abs(K_full @ np.append(theta, 1.0))
    res_img = np.zeros(g.shape, dtype=np.float32)
    h, w = g.shape
    for i, (px, py) in enumerate(positions):
        xi, yi = int(px), int(py)
        if 0 <= xi < w and 0 <= yi < h:
            res_img[yi, xi] = float(residuals[i])
    return res_img, residuals, positions


def _style_image_ax(ax, title='', xlabel='u [px]', ylabel='v [px]'):
    """Achsenstil für imshow-Panels (mit Ticks und Achsenbeschriftung)."""
    ax.set_facecolor(_AX_BG)
    if title:
        ax.set_title(title, color=_TC, fontsize=10, fontweight='bold', pad=5)
    ax.set_xlabel(xlabel, color=_TC, fontsize=9)
    ax.set_ylabel(ylabel, color=_TC, fontsize=9)
    ax.tick_params(which='major', length=5, width=0.8, color=_TC,
                   labelcolor=_TC, labelsize=8)
    ax.tick_params(which='minor', length=2.5, width=0.5, color=_TC)
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(6, integer=True))
    for sp in ax.spines.values():
        sp.set_color(_SPINE)


def _style_profile(ax, xlabel='', ylabel='', title=''):
    """Achsenstil für Profil-Plots (mit Major+Minor Ticks und Grid)."""
    ax.set_facecolor(_AX_BG)
    if title:
        ax.set_title(title, color=_TC, fontsize=10, fontweight='bold', pad=5)
    if xlabel:
        ax.set_xlabel(xlabel, color=_TC, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=_TC, fontsize=9)
    ax.tick_params(which='major', length=5, width=0.8,
                   color=_TC, labelcolor=_TC, labelsize=8)
    ax.tick_params(which='minor', length=2.5, width=0.5, color=_TC)
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.grid(which='major', color=_GRID_MJ, linewidth=0.7, alpha=0.9)
    ax.grid(which='minor', color=_GRID_MN, linewidth=0.4, alpha=0.7)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color(_SPINE)


def _add_inactive_patch(ax, label='Inaktiv (außerhalb ROI)'):
    """Fügt 'inaktiv = grau' als Legende-Eintrag hinzu."""
    patch = mpatches.Patch(facecolor=_C_INACT, edgecolor=_SPINE,
                           linewidth=0.8, label=label)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [patch],
              labels=labels + [label],
              fontsize=8, labelcolor=_TC,
              facecolor='white', edgecolor=_SPINE, loc='upper right')


def _add_colorbar(fig, ax, im, label=''):
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(label, color=_TC, fontsize=9)
    cb.ax.tick_params(labelcolor=_TC, labelsize=8, which='major',
                      length=4, color=_TC)
    cb.ax.tick_params(which='minor', length=2, color=_TC)
    cb.ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    return cb


def _sigma_annotation(ax, rho_bins, means, stds, label_text=None):
    """Annotiert das ±σ-Band mit Erklärung."""
    # Suche die Stelle mit der größten Streuung
    idx = np.argmax(stds)
    x = rho_bins[idx]
    y = means[idx] + stds[idx]
    txt = label_text or '±1σ: Streuung der\nEinzelwerte um\nden Mittelwert'
    ax.annotate(txt,
                xy=(x, y),
                xytext=(x + 0.06, y * 1.15),
                color=_C_SIGMA, fontsize=7.5,
                arrowprops=dict(arrowstyle='->', color=_C_SIGMA,
                                lw=0.9, connectionstyle='arc3,rad=0.2'),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          edgecolor=_C_SIGMA, alpha=0.85))


def _legend(ax, fontsize=9):
    h, l = ax.get_legend_handles_labels()
    if l:
        ax.legend(h, l, fontsize=fontsize, labelcolor=_TC,
                  facecolor='white', edgecolor=_SPINE, loc='upper right')


def _add_hover(fig, ax, data, label='Wert'):
    h, w = data.shape[:2]
    annot = ax.annotate("", xy=(0, 0), xytext=(10, 10),
                        textcoords="offset points",
                        bbox=dict(boxstyle="round,pad=0.3",
                                  fc="white", ec="#aaaaaa", alpha=0.9),
                        color=_TC, fontsize=9, visible=False)

    def on_move(event):
        if event.inaxes is not ax:
            annot.set_visible(False);
            fig.canvas.draw_idle();
            return
        xi, yi = int(round(event.xdata)), int(round(event.ydata))
        if 0 <= xi < w and 0 <= yi < h:
            annot.set_text(f"u={xi}  v={yi}\n{label}={data[yi, xi]:.3f}")
            annot.xy = (event.xdata, event.ydata)
            annot.set_visible(True)
        else:
            annot.set_visible(False)
        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes is not ax: return
        xi, yi = int(round(event.xdata)), int(round(event.ydata))
        if 0 <= xi < w and 0 <= yi < h:
            print(f"  Klick → u={xi:4d}  v={yi:4d}  {label}={data[yi, xi]:.4f}")

    fig.canvas.mpl_connect('motion_notify_event', on_move)
    fig.canvas.mpl_connect('button_press_event', on_click)
