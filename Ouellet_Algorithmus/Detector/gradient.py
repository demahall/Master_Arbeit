"""
Modul 1+2: Gradientenfeld und Gewichtung
=========================================
Implementiert Eq. 8 und Eq. 9 aus Ouellet & Hébert (2007).


Modul 1+2: Gradientenfeld und Gewichtung

Implementierung: G(x,y) = Gaußkern 5×5 mit σ=1.
Ableitungsfilter:
   K_x = G_y ⊗ dG_x  (Gauß in y-Richtung × Ableitung in x)
   K_y = dG_y ⊗ G_x  (Ableitung in y × Gauß in x)

Vorteil gegenüber Sobel: bessere Rauschunterdrückung bei gleichzeitig
präziserer Gradientenorientierung (wichtig für Liniengleichung Eq. 8).

Eq. 8 – Linienkonstruktion:
    l_i = [I_ui / ||∇I_i||,  I_vi / ||∇I_i||,  -∇I_i^T x_i / ||∇I_i||]^T

Eq. 9 – Gewichtung:
    ω_i = ||∇I(x_i)||²
"""


import numpy as np
import cv2

def _gaussian_derivative_kernels(size: int = 5, sigma: float = 1.0):
    """
    Erzeugt 5×5 Gaußsche Ableitungsfilter K_x und K_y.

    K_x = G_1d(y) ⊗ dG_1d(x)   (separabel)
    K_y = dG_1d(y) ⊗ G_1d(x)

    Returns
    -------
    K_x : (size, size) Ableitung in u-Richtung
    K_y : (size, size) Ableitung in v-Richtung
    """
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float64)

    # 1D Gaußkern
    G = np.exp(-ax**2 / (2.0 * sigma**2))
    G /= G.sum()

    # 1D Gaußsche Ableitung: -x/σ² · G(x)
    dG = -ax / (sigma**2) * G

    # 2D separabler Filter
    K_x = np.outer(G, dG)    # G(v) · dG/du
    K_y = np.outer(dG, G)    # dG/dv · G(u)

    return K_x, K_y


# Kernel einmalig berechnen (global, spart Wiederberechnung pro Aufruf)
_KX, _KY = _gaussian_derivative_kernels(size=5, sigma=1.0)


def compute_gradient_lines(image: np.ndarray,
                           mask: np.ndarray = None):
    """
    Berechnet Gradientenlinien l_i und Gewichte ω_i.

    Parameters
    ----------
    image        : float64 Graustufenbild (ROI oder Vollbild)
    mask         : uint8-Maske (255=aktiv, 0=ignorieren).
                   Falls None: alle Pixel werden verwendet.

    Returns
    -------
    lines     : (N, 3)  Linienkoeffizienten (a_i, b_i, c_i)
    weights   : (N,)    ω_i = ||∇I||²
    positions : (N, 2)  Pixelpositionen (u_i, v_i)
    """
    if image.dtype != np.float64:
        image = image.astype(np.float64)

    I_u = cv2.filter2D(image, cv2.CV_64F, _KX)
    I_v = cv2.filter2D(image, cv2.CV_64F, _KY)

    grad_mag = np.sqrt(I_u**2 + I_v**2)

    # Kombinierte Maske: Gradient + Ring-Maske: Nimmt nur die Gradienten die größer als 0 ist

    active = grad_mag > 0

    if mask is not None:
        active = active & (mask > 0)

    rows, cols = np.where(active)
    u = cols.astype(np.float64)
    v = rows.astype(np.float64)

    Iu  = I_u[active]
    Iv  = I_v[active]
    mag = grad_mag[active]

    # Eq. 8
    a = Iu / mag
    b = Iv / mag
    c = -(Iu * u + Iv * v) / mag

    lines     = np.column_stack([a, b, c])
    weights   = mag**2
    positions = np.column_stack([u, v])

    return lines, weights, positions


