"""
Modul 4: Ellipsenparameter und Kovarianz
==========================================
Implementiert Eq. 3, Eq. 10, Eq. 11 aus Ouellet & Hébert (2007).

Zentrum (Eq. 3):
    λ[u_c, v_c, 1]^T = [D*/2, E*/2, F*]^T
    Da F* = 1: u_c = D*/2, v_c = E*/2

Kovarianz (Eq. 10):
    S(Θ') = [(KΘ)^T W (KΘ)] / (n-5) · (K'^T W K')^{-1}

Zentrum-Unsicherheit (Eq. 11):
    S(u_c, v_c) = (1/4) · S(D*, E*)



build_result: Akzeptiert T_line (3×3) statt (norm_offset, norm_scale).
Rücktransformation via C*_orig = T_line^T · C*_norm · T_line.
Alle Parameter werden aus dem rücktransformierten C*_orig extrahiert.

3. Kovarianz-Rückskalierung: s = T_line[2,2] (echter Skalenfaktor),
   S_center_img = S_center / s²  (u_img = u_n/s + u0 → Var_img = Var_n/s²).

"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class FitArtifacts:
    """Interne Fit-Daten – nur für Diagnose und Visualisierung.

    Wird von build_result() befüllt und von _compute_residual_image()
    genutzt, um Residuen korrekt im normierten Fitting-Raum zu berechnen.
    """
    T_line: np.ndarray  # Normalisierungsmatrix (3×3) aus _normalize()


@dataclass
class EllipseResult:
    """Ergebnis der Ouellet-Ellipsendetektion."""
    # Mittelpunkt in Bildkoordinaten
    x_center: float
    y_center: float

    # Klassische Ellipsenparameter (F1-konform)
    a: float            # große Halbachse
    b: float            # kleine Halbachse
    angle_deg: float    # Orientierung in Grad

    # Duale Parameter (Bildkoordinaten, rücktransformiert)
    theta_prime: np.ndarray  # (A'*, B'*, C'*, D'*, E'*)

    # Unsicherheit
    # covariance_center: Bildkoordinaten [px²] – per /s² rückskaliert (tex Schritt 9 Hinweis)
    covariance_center: Optional[np.ndarray] = None  # 2×2, S(uc,vc) in Bildpixeln
    # covariance_theta: NORMALISIERTES Koordinatensystem (tex Schritt 4) – NICHT Bildpixel.
    # Tex spezifiziert keine Rücktransformation der vollen 5×5 → bleibt in Normierungsraum.
    covariance_theta:  Optional[np.ndarray] = None  # 5×5, S(Θ') in normiertem Raum

    # Interne Fit-Artefakte (optional, nur für Visualisierung/Diagnose)
    artifacts: Optional[FitArtifacts] = None

    @property
    def center(self):
        return np.array([self.x_center, self.y_center])

    @property
    def ellipse_params(self):
        """Gibt (x_M, y_M, a, b, θ) zurück – Format gemäß F1."""
        return (self.x_center, self.y_center,
                self.a, self.b, self.angle_deg)


def extract_standard_ellipse_params(theta_prime: np.ndarray):
    """
    Konvertiert duale Parameter zur klassischen Ellipsendarstellung.


    Duale Kegelschnittmatrix C*
    C_star = np.array([
        [A_s,     B_s / 2, D_s / 2],
        [B_s / 2, C_s,     E_s / 2],
        [D_s / 2, E_s / 2, F_s    ],
    ])

    Zentrierte Shape-Matrix M_centered
    Für C* mit F*=1 und Zentrum (u_c, v_c) = (D*/2, E*/2):

    M_centered = [[A* - u_c²,        B*/2 - u_c*v_c],
                 [B*/2 - u_c*v_c,   C* - v_c²     ]]

    Für eine reale Ellipse hat M_centered zwei negative Eigenwerte
    (-a², -b²). Daraus folgt:
    a = sqrt(-λ_min)   (große Halbachse)
    b = sqrt(-λ_max)   (kleine Halbachse)

    Ableitung:
    C*_centered = T^T C*_orig T (T = Translation um Zentrum)
    → M_centered = (T^T C*_orig T)[0:2, 0:2]
    → analytisch aufgelöst: A* - u_c², B*/2 - u_c*v_c, C* - v_c²

    Returns
    -------
    center : (u_c, v_c)
    semi_axes : (a, b) mit a >= b
    angle_deg : Orientierungswinkel in Grad
    """
    A, B, C, D, E = theta_prime

    # Zentrum (Eq. 3)
    u_c = D / 2.0
    v_c = E / 2.0

    # NEU: Zentrierte Shape-Matrix
    # Analytisch: M_c = C*[0:2,0:2] nach Translation auf (u_c, v_c) = Zentrum
    # M_c[0,0] = A* - u_c²
    # M_c[0,1] = M_c[1,0] = B*/2 - u_c*v_c
    # M_c[1,1] = C* - v_c²
    M_c = np.array([
        [A - u_c ** 2, B / 2.0 - u_c * v_c],
        [B / 2.0 - u_c * v_c, C - v_c ** 2],
    ])

    # Eigenwert-Zerlegung (eigh garantiert reelle Werte, sortiert aufsteigend)
    vals, vecs = np.linalg.eigh(M_c)  # λ_0 ≤ λ_1 < 0 für reale Ellipse

    if vals[1] >= 0:
        raise ValueError(
            f"Keine reale Ellipse: Eigenwerte = {vals}. "
            f"C* muss negativ definit sein (F*=1).")

    # Halbachsen: a = sqrt(-λ_min), b = sqrt(-λ_max)
    a = np.sqrt(-vals[0])  # λ_0 < λ_1 → -λ_0 > -λ_1 → a > b
    b = np.sqrt(-vals[1])

    # Orientierung: Eigenvektor des kleinsten Eigenwerts (→ große Halbachse)
    angle_deg = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])) % 180

    return (u_c, v_c), (a, b), angle_deg

def compute_covariance(theta_prime: np.ndarray, design_info: dict):
    """
    Eq. 10 + 11: Kovarianzmatrix der Parameter und des Zentrums.

    Eq. 10: S(Θ') = [(KΘ)^T W (KΘ)] / (n-5) · (K'^T W K')^{-1}
    Eq. 11: S(u_c, v_c) = (1/4) · S(D*, E*)

    Parameters
    ----------
    theta_prime : np.ndarray, shape (5,)
    design_info : dict
        Aus fit_dual_conic().

    Returns
    -------
    S_theta : np.ndarray, shape (5, 5)
        Kovarianzmatrix der dualen Parameter.
    S_center : np.ndarray, shape (2, 2)
        Kovarianzmatrix des Zentrums.
    """
    K_full = design_info['K_full']     # (N, 6)
    theta_full = design_info['theta_full']  # (6,)
    w_sq = design_info['w_sq']         # (N,)
    LHS = design_info['LHS']           # (5, 5) = K'^T W K'
    n = design_info['n']

    # Residuen: r_i = K_i^T · Θ (algebraischer Abstand im dualen Raum)
    residuals = K_full @ theta_full  # (N,)

    # Gewichtete Summe der quadrierten Residuen: (KΘ)^T W (KΘ)
    # W = diag(ω_i²)
    weighted_rss = np.sum(w_sq * residuals**2)

    # Varianzschätzung
    if n <= 5:
        sigma_sq = 0.0
    else:
        sigma_sq = weighted_rss / (n - 5)

    # Kovarianzmatrix der Parameter
    try:
        LHS_inv = np.linalg.inv(LHS)
    except np.linalg.LinAlgError:
        LHS_inv = np.linalg.pinv(LHS)

    S_theta = sigma_sq * LHS_inv  # (5, 5)

    # Eq. 11: Zentrum-Kovarianz aus D* und E* (Indizes 3 und 4)
    S_DE = S_theta[3:5, 3:5]      # (2, 2)
    S_center = S_DE / 4.0

    return S_theta, S_center


def build_result(theta_prime: np.ndarray,
                 design_info: dict,
                 T_line: Optional[np.ndarray] = None) -> EllipseResult:
    """
    Baut das Gesamtergebnis zusammen und transformiert zurück
    ins ursprüngliche Koordinatensystem.

    Rücktransformation via C*_orig = T_line^T · C*_norm · T_line.

    Parameters
    ----------
    theta_prime : np.ndarray, shape (5,)
    design_info : dict
    T_line      : (3,3) Normalisierungsmatrix aus detector._normalize()
    """
    # ── C*_norm aus normierten Parametern ────────────────────────────────────
    A, B, C, D, E = theta_prime
    C_star_norm = np.array([
        [A, B / 2, D / 2],
        [B / 2, C, E / 2],
        [D / 2, E / 2, 1.0],
    ])

    # ── Rücktransformation: C*_orig = T^T · C*_norm · T ──────────────────────
    if T_line is not None:
        C_star_orig = T_line.T @ C_star_norm @ T_line
    else:
        C_star_orig = C_star_norm

    # F* auf 1 normieren
    F_orig = C_star_orig[2, 2]
    if abs(F_orig) < 1e-12:
        raise ValueError("F*_orig ≈ 0 nach Rücktransformation.")
    C_star_orig = C_star_orig / F_orig

    # ── theta_orig im Bildkoordinatensystem ──────────────────────────────────
    theta_orig = np.array([
        C_star_orig[0, 0],
        2.0 * C_star_orig[0, 1],
        C_star_orig[1, 1],
        2.0 * C_star_orig[0, 2],
        2.0 * C_star_orig[1, 2],
    ])

    # ── Ellipsenparameter ────────────────────────────────────────────────────
    try:
        (u_c, v_c), (a, b), angle = extract_standard_ellipse_params(theta_orig)
    except (ValueError, np.linalg.LinAlgError) as e:
        print(f"  [WARNUNG] extract_standard_ellipse_params: {e}")
        u_c = theta_orig[3] / 2.0
        v_c = theta_orig[4] / 2.0
        a = b = angle = 0.0

    # ── Kovarianz ─────────────────────────────────────────────────────────────
    # compute_covariance() arbeitet im normierten Raum (theta_prime = normiert).
    # S_center wird per /s² in Bildkoordinaten zurückskaliert (tex Schritt 9 Hinweis).
    # S_theta bleibt im normierten Raum tex spezifiziert keine 5×5-Rücktransformation.
    try:
        S_theta, S_center = compute_covariance(theta_prime, design_info)
        if T_line is not None:
            # u_img = u_n/s + u0  →  Var_img = Var_n / s²
            scale = T_line[2, 2]
            S_center_img = S_center / scale ** 2
        else:
            S_center_img = S_center
    except Exception:
        S_theta = None
        S_center_img = None

    artifacts = FitArtifacts(T_line=T_line) if T_line is not None else None

    return EllipseResult(
        x_center=u_c,
        y_center=v_c,
        a=a,
        b=b,
        angle_deg=angle,
        theta_prime=theta_orig,
        covariance_center=S_center_img,
        covariance_theta=S_theta,
        artifacts=artifacts,
    )