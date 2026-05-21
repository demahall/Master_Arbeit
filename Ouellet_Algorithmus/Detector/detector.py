"""
Ouellet & Hébert (2007) – Ellipsendetektor
===========================================
"""

import numpy as np
import cv2
from typing import Optional

from Ouellet_Algorithmus.Detector.gradient import compute_gradient_lines
from Ouellet_Algorithmus.Detector.dual_conic_fit import fit_dual_conic
from Ouellet_Algorithmus.Detector.ellipse_params import build_result, EllipseResult
from Ouellet_Algorithmus.ROI.roi_auto import create_ring_mask


class OuelletEllipseDetector:
    """
    Usage mit Ring-ROI (empfohlen):
    --------------------------------
    roi_data = select_roi(image)
    result   = detector.fit_ring(image, roi_data)

    Usage ohne ROI (ganzes Bild):
    ------------------------------
    result = detector.fit(image)
    """


    # ------------------------------------------------------------------
    def fit_ring(self, image: np.ndarray, roi_data: dict) -> EllipseResult:
        """
        Hauptmethode: Verarbeitet NUR Pixel im Ring zwischen
        innerer und äußerer Ellipse.

        Parameters
        ----------
        image    : Originalbild (Graustufen oder BGR)
        roi_data : dict von select_roi() mit Schlüsseln:
                   'ellipse_fit', 'offset_outer', 'offset_inner'
        """
        gray = self._to_gray(image)

        cx, cy, a, b, ang = roi_data['ellipse_fit']
        off_out = roi_data['offset_outer']
        off_in  = roi_data['offset_inner']

        # Ring-Maske erstellen
        ring_mask = create_ring_mask(
            gray.shape, cx, cy, a, b, ang, off_out, off_in)

        return self._run(gray, ring_mask)

    def fit(self, image: np.ndarray,
            mask: Optional[np.ndarray] = None) -> EllipseResult:
        """
        .
        """
        gray = self._to_gray(image)
        return self._run(gray, mask)

    # ------------------------------------------------------------------
    def _run(self, gray: np.ndarray,
             mask: Optional[np.ndarray]) -> EllipseResult:

        gray_f = gray.astype(np.float64)

        # Schritt 1+2: Gradientenlinien NUR in Maske
        lines, weights, positions = compute_gradient_lines(
            gray_f, mask=mask)

        if len(lines) < 6: #mindestens 5 Punkten haben, um eie Ellipse zu fitten (5 Parameter)
            raise ValueError(
                f"Zu wenige aktive Pixel ({len(lines)}). "
                f"Maske zu klein oder min_gradient zu hoch.")

        # Normalisierung (Abschnitt 3.2)
        lines_n, T_line = self._normalize(lines, positions)

        # Gewichts-Normalisierung  ω̂ = ω / max(ω) ∈ [0, 1]
        w_max = weights.max()
        weights_n = weights / (w_max + 1e-10)

        # Schritt 3: Dualer Fit
        theta_prime, design_info = fit_dual_conic(lines_n, weights_n)

        # Schritt 4: Ergebnis
        result = build_result(theta_prime, design_info, T_line = T_line)
        return result

    # ------------------------------------------------------------------
    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image.copy()

    @staticmethod
    def _normalize(lines: np.ndarray,
                   positions: np.ndarray):

        """
                Koordinaten-Normalisierung nach Abschnitt 3.2.

                Transformation T_line (Linien-Äquivalent zur Punkt-Transformation H):
                    H      : x_n = H x   (Punkte: Translation + Skalierung)
                    T_line : l_n = T_line l = H^{-T} l

                T_line = [[1/s, 0,  0 ],
                          [0,  1/s, 0 ],
                          [u0, v0,  1 ]]

                Anwendung:
                    a_n = a / s
                    b_n = b / s
                    c_n = a·u0 + b·v0 + c   (= c_shifted, ohne weiteren Scale)

                Skalierungsfaktor s wird so gewählt, dass
                    mean(|c_n|) / sqrt(a_n²+b_n²) = sqrt(2)
                d.h.  s = sqrt(2) / mean(|c_shifted|)

                Returns
                -------
                lines_n : (N, 3)  normierte Linienkoeffizienten
                T_line  : (3, 3)  Normalisierungsmatrix
                """


        #Verschiebung in die Mitte des ROIs
        u0 = float(np.mean(positions[:, 0]))
        v0 = float(np.mean(positions[:, 1]))

        a, b, c = lines[:,0], lines[:,1], lines[:,2]
        c_sh = c + a * u0 + b * v0
        mean_d = np.mean(np.abs(c_sh))
        s = np.sqrt(2) / mean_d if mean_d > 1e-10 else 1.0
        lines_n = np.column_stack([a, b, c_sh * s])

        T_line = np.array([[1.0 , 0.0, 0.0],
                           [0.0, 1.0 , 0.0],
                           [s * u0, s * v0, s]])

        return lines_n, T_line