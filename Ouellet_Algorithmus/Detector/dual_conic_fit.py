"""
Modul 3: Dualer Kegelschnitt-Fit
=================================
Implementiert Eq. 7 aus Ouellet & Hébert (2007).

Normalengleichung (Eq. 7):
    [Σ ω_i² K'_i K'_i^T] Θ' = Σ -ω_i² K'_i c_i²

Wobei:
    K_i  = [a_i², a_i·b_i, b_i², a_i·c_i, b_i·c_i, c_i²]^T  (voll)
    K'_i = K_i[0:5]  (reduziert, ohne c_i²)
    Θ'   = (A'*, B'*, C'*, D'*, E'*)^T
    F*   = 1  (Constraint)
"""

import numpy as np


def build_coefficient_vectors(lines: np.ndarray):
    """
    Baut die Koeffizientenvektoren K_i und K'_i aus den Linienkoeffizienten.

    Parameters
    ----------
    lines : np.ndarray, shape (N, 3)
        Linienkoeffizienten (a_i, b_i, c_i).

    Returns
    -------
    K_prime : np.ndarray, shape (N, 5)
        Reduzierte Koeffizientenvektoren K'_i = [a², ab, b², ac, bc].
    c_sq : np.ndarray, shape (N,)
        c_i² – der sechste Koeffizient, der auf die rechte Seite wandert.
    """
    a = lines[:, 0]
    b = lines[:, 1]
    c = lines[:, 2]

    K_prime = np.column_stack([
        a**2,       # A'*
        a * b,      # B'*
        b**2,       # C'*
        a * c,      # D'*
        b * c,      # E'*
    ])

    c_sq = c**2

    return K_prime, c_sq


def fit_dual_conic(lines: np.ndarray, weights: np.ndarray, debug:bool = False):
    """
    Fittet einen dualen Kegelschnitt an die gewichteten Gradientenlinien.

    Löst Eq. 7:
        [Σ ω_i² K'_i K'_i^T] Θ' = Σ -ω_i² K'_i c_i²

    Parameters
    ----------
    lines   : (N, 3) normierte Linienkoeffizienten
    weights : (N,)   Gewichte (sollten in [0,1] liegen nach Normalisierung)
    debug   : bool   Wenn True: Konditionszahl vor Lösung ausgeben

    Returns
    -------
    theta_prime : np.ndarray, shape (5,)
        Duale Parameter (A'*, B'*, C'*, D'*, E'*).
    design_info : dict
        Enthält Designmatrix-Informationen für die Kovarianzberechnung.
    """
    K_prime, c_sq = build_coefficient_vectors(lines)

    # Gewichtung: W = diag(ω_i²)
    # In der Praxis: gewichtete Matrixmultiplikation
    w_sq = weights**2  # ω_i² (weights sind bereits ||∇I||², also w_sq = ||∇I||⁴)

    # --- Linke Seite: Σ ω_i² K'_i K'_i^T ---
    # Effizient: (K' * sqrt(w))^T @ (K' * sqrt(w))
    # Aber da w_sq nicht-negativ: K_weighted = K' * w_sq[:, None]
    # LHS = K'^T @ diag(w_sq) @ K' = (K' * sqrt(w_sq)).T @ (K' * sqrt(w_sq))

    sqrt_w = np.sqrt(w_sq)
    K_weighted = K_prime * sqrt_w[:, np.newaxis]
    LHS = K_weighted.T @ K_weighted  # (5, 5)

    # --- Rechte Seite: Σ -ω_i² K'_i c_i² ---
    RHS = -K_prime.T @ (w_sq * c_sq)  # (5,)

    if debug:
        cond = np.linalg.cond(LHS)
        status = ("OK" if cond < 1e4
                  else "WARNUNG: schlecht konditioniert!" if cond > 1e6
        else "akzeptabel")
        print(f"  [dual_conic] Konditionszahl LHS: {cond:.2e}  [{status}]")
        if cond > 1e6:
            print("  → T_line-Normalisierung prüfen (Ziel: 10²–10⁴)")

    # --- Lösung des 5×5 Systems ---
    try:
        theta_prime = np.linalg.solve(LHS, RHS)
    except np.linalg.LinAlgError:
        # Fallback: Pseudoinverse
        theta_prime = np.linalg.lstsq(LHS, RHS, rcond=None)[0]

    # Für Kovarianzberechnung: Residuum und Designmatrix speichern
    # Vollständiger K-Vektor inklusive c²
    K_full = np.column_stack([K_prime, c_sq])
    theta_full = np.append(theta_prime, 1.0)  # F* = 1

    design_info = {
        'K_prime': K_prime,
        'K_full': K_full,
        'c_sq': c_sq,
        'w_sq': w_sq,
        'LHS': LHS,
        'theta_full': theta_full,
        'n': len(lines),
    }

    return theta_prime, design_info
