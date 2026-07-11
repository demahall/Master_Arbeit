"""
Verifikation: Kovarianz-Rückskalierung des Mittelpunkts (Z5-Fix)
================================================================
Prüft den Fix in ellipse_params.build_result():

    scale = T_line[2, 2]                 # echter Skalenfaktor s
    S_center_img = S_center / scale**2   # Var_img = Var_n / s²

Hintergrund
-----------
Der Detector fittet im normierten Raum (Skalenfaktor s aus _normalize()).
Die Zentrums-Kovarianz S_center kommt aus compute_covariance() im normierten
Raum und muss in den Bildraum zurückskaliert werden. Wegen
    u_img = u_n / s + u0
gilt Var_img = Var_n / s²  — Division, nicht Multiplikation.

Checks
------
  C1  s == T_line[2,2]  (echter Skalenfaktor, nicht 1/T_line[0,0])
  C2  Zentrums-Std in px liegt im Subpixel-Bereich (scharfe Kante)
  C3  Zentrums-Std skaliert mit 1/s  (feineres Grid → kleinere px-Std)

Aufruf (CPU-only, keine echten Daten):
    python -m Ouellet_Algorithmus.Detector.verify_covariance_rescale

Exit-Code 0 = alle Checks bestanden, 1 = mindestens ein FAIL.
"""

import sys
import numpy as np
import cv2

from Ouellet_Algorithmus.Detector.detector import OuelletEllipseDetector


def _render_ellipse(size, cx, cy, a, b, angle_deg, blur_sigma=1.0):
    """Synthetisches Graustufenbild: gefüllte Ellipse (weiß auf schwarz)."""
    img = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(img, (int(round(cx)), int(round(cy))),
                (int(round(a)), int(round(b))),
                angle_deg, 0, 360, 255, -1)
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    return img


def _ring_mask(size, cx, cy, a, b, angle_deg, off_out=8, off_in=8):
    from Ouellet_Algorithmus.ROI.roi_auto import create_ring_mask
    return create_ring_mask((size, size), cx, cy, a, b, angle_deg,
                            off_out, off_in)


def _fit(size, cx, cy, a, b, angle_deg):
    img = _render_ellipse(size, cx, cy, a, b, angle_deg)
    mask = _ring_mask(size, cx, cy, a, b, angle_deg)
    return OuelletEllipseDetector().fit(img, mask=mask)


def main():
    fails = []

    # Referenz-Ellipse, moderate Größe
    SIZE, CX, CY, A, B, ANG = 256, 128.0, 120.0, 70.0, 50.0, 25.0

    res = _fit(SIZE, CX, CY, A, B, ANG)
    T_line = res.artifacts.T_line
    s_ref = float(T_line[2, 2])

    # ── C1: Skalenfaktor sitzt in T_line[2,2], nicht in [0,0] ────────────────
    if not np.isclose(T_line[0, 0], 1.0):
        fails.append(f"C1: T_line[0,0]={T_line[0,0]:.4f} (erwartet 1.0)")
    if not (s_ref > 0 and np.isfinite(s_ref)):
        fails.append(f"C1: T_line[2,2]={s_ref} ungültig als Skalenfaktor")
    # Der alte (fehlerhafte) Faktor 1/T_line[0,0] wäre 1.0 → No-Op.
    old_factor = 1.0 / T_line[0, 0]
    if np.isclose(old_factor, s_ref):
        fails.append("C1: alter Faktor 1/T_line[0,0] == echtem s "
                     "(kann Bug nicht unterscheiden)")
    print(f"[C1] T_line[0,0]={T_line[0,0]:.4f}, s=T_line[2,2]={s_ref:.4e}  "
          f"(alter Faktor 1/T[0,0]={old_factor:.4f})")

    # ── C2: Zentrums-Std im Subpixel-Bereich ─────────────────────────────────
    S_center = res.covariance_center
    if S_center is None:
        fails.append("C2: covariance_center ist None")
        std_ref = np.nan
    else:
        std_ref = float(np.sqrt(np.trace(S_center) / 2.0))  # RMS-Std beider Achsen
        if not (0 < std_ref < 1.0):
            fails.append(f"C2: Zentrums-Std {std_ref:.4f} px nicht im "
                         f"Subpixel-Bereich (0,1)")
    print(f"[C2] Zentrums-Std ~= {std_ref:.4f} px  "
          f"(Fit-Center: ({res.x_center:.2f},{res.y_center:.2f}) "
          f"vs. wahr ({CX:.1f},{CY:.1f}))")

    # ── C3: std ∝ 1/s  →  feineres Grid (größere Ellipse, größeres s?) ───────
    # Wir skalieren die gesamte Geometrie um Faktor k. Größere Struktur →
    # kleinerer Skalenfaktor s (s = √2/mean(|c_sh|), c_sh wächst mit Größe).
    # Erwartung: px-Std und s bewegen sich konsistent gemäß Var_img = Var_n/s².
    k = 1.6
    res2 = _fit(int(SIZE * k), CX * k, CY * k, A * k, B * k, ANG)
    s2 = float(res2.artifacts.T_line[2, 2])
    S2 = res2.covariance_center
    std2 = float(np.sqrt(np.trace(S2) / 2.0)) if S2 is not None else np.nan

    # Konsistenzprüfung der Richtung: Bildraum-Std = normraum-Std / s.
    # normraum-Std ist geometrieinvariant (~O(1)); also std_img ≈ C / s.
    # → std_ref * s_ref ≈ std2 * s2  (beide ≈ normraum-Std).
    if np.isfinite(std_ref) and np.isfinite(std2):
        norm_std_1 = std_ref * s_ref
        norm_std_2 = std2 * s2
        ratio = norm_std_1 / norm_std_2 if norm_std_2 else np.inf
        if not (0.5 < ratio < 2.0):
            fails.append(f"C3: std*s nicht invariant "
                         f"({norm_std_1:.4e} vs {norm_std_2:.4e}, ratio {ratio:.2f}) "
                         f"-> Rueckskalierung-Richtung falsch")
        print(f"[C3] std*s invariant? {norm_std_1:.4e} vs {norm_std_2:.4e}  "
              f"(ratio {ratio:.2f}); s: {s_ref:.4e}->{s2:.4e}, "
              f"std_px: {std_ref:.4f}->{std2:.4f}")
    else:
        fails.append("C3: std nicht berechenbar")

    # ── Ergebnis ──────────────────────────────────────────────────────────────
    print("-" * 60)
    if fails:
        print(f"FAIL ({len(fails)}):")
        for f in fails:
            print("  x", f)
        return 1
    print("OK - alle Checks bestanden.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
