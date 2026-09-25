"""
test_deviation_mm.py – Unit-Test: Centroid-Abweichung [mm] für Holland / Yang / Ouellet
=========================================================================================

Ziel: Verifizieren, dass _centroid_512_to_1024() (evaluate.py) korrekt
zurückprojiziert und dass zwei unabhängig implementierte
Abweichungsberechnungs-Formeln (ursprünglich aus load_boxplot_data() in
plot_results.py und validierung_drei_methoden.py extrahiert, beide Skripte
inzwischen entfernt) für alle drei Methoden dieselben mm-Werte liefern -
die beiden Formeln sind unten als lokale Referenzfunktionen eingefroren.

Kein Dateisystem-Zugriff – alle Eingaben sind synthetisch.

Synthetische Konfiguration
--------------------------
Crop-Config:  aus crop_config.json  (crop_width = crop_height = 966, quadratisch)
pixel_to_mm:  fiktiver Kalibrierfaktor

Drei unterschiedliche Mittelpunkte (ein Frame):
    Holland:  H = (512.0, 500.0) px  [1024-Space]
    Ouellet:  O = (514.3, 501.7) px  [1024-Space, direkt gespeichert]
    Yang:     Y = (265.0, 258.0) px  [512-Crop-Space, Netzwerk-Output]
              → Y_1024 = Y * (C/512) + (x1, y1) [1024-Space nach Rückprojektion]

Erwartetes Verhalten:
    dev_yang_mm   = ||Y_1024 − H||_2 × pixel_to_mm
    dev_ouellet_mm = ||O − H||_2 × pixel_to_mm
    Äquivalenz zu: dev_yang_mm = ||Y_512||_2 × (C/512) × pixel_to_mm
"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Yang_Algorithmus.pipeline.evaluate import _centroid_512_to_1024

# ===========================================================================
# SYNTHETISCHE KONFIGURATION
# ===========================================================================

PIXEL_TO_MM = 0.0573          # fiktiver Kalibrierungsfaktor [mm / px_1024]
IMAGE_SIZE   = 512
ORIG_W = ORIG_H = 1024

# Identisch mit D:/Masterthesis/Output_Data/Yang_Algorithmus/crop_config.json
CROP_CONFIG = {
    'crop_center_x': 527,
    'crop_center_y': 488,
    'crop_width':    966,
    'crop_height':   966,
}

# Aus CROP_CONFIG abgeleitete Crop-Geometrie (spiegelt _centroid_512_to_1024 wider)
_X1    = max(0, CROP_CONFIG['crop_center_x'] - CROP_CONFIG['crop_width']  // 2)
_Y1    = max(0, CROP_CONFIG['crop_center_y'] - CROP_CONFIG['crop_height'] // 2)
_ACT_W = min(ORIG_W, _X1 + CROP_CONFIG['crop_width'])  - _X1   # effektive Crop-Breite
_ACT_H = min(ORIG_H, _Y1 + CROP_CONFIG['crop_height']) - _Y1   # effektive Crop-Höhe

# ===========================================================================
# SYNTHETISCHE MITTELPUNKTE (ein Frame, alle drei verschieden)
# ===========================================================================

# Holland Ground Truth – 1024-Space
H_CX, H_CY = 512.0, 500.0

# Ouellet – 1024-Space (wie in {rec}_ergebnisse.csv gespeichert)
O_CX, O_CY = 514.3, 501.7

# Yang – 512-Crop-Space (Netzwerk-Output vor Rückprojektion)
Y_CX_512, Y_CY_512 = 265.0, 258.0

# Yang – 1024-Space nach Rückprojektion (analytisch berechnet)
Y_CX_1024 = Y_CX_512 * _ACT_W / IMAGE_SIZE + _X1
Y_CY_1024 = Y_CY_512 * _ACT_H / IMAGE_SIZE + _Y1

# Erwartete Abweichungen [mm]
_EXPECTED_YANG_MM    = math.sqrt((Y_CX_1024 - H_CX)**2 + (Y_CY_1024 - H_CY)**2) * PIXEL_TO_MM
_EXPECTED_OUELLET_MM = math.sqrt((O_CX      - H_CX)**2 + (O_CY      - H_CY)**2) * PIXEL_TO_MM


# ===========================================================================
# HILFSFUNKTIONEN (extrahiert aus den zu testenden Skripten)
# ===========================================================================

def _load_boxplot_dev_mm(mx: float, my: float, hx: float, hy: float, px2mm: float) -> float:
    """Eingefrorene Kernformel, ursprünglich aus plot_results.load_boxplot_data._dev_mm()."""
    return math.sqrt((mx - hx)**2 + (my - hy)**2) * px2mm


def _validierung_drei_methoden_dev_mm(x1: float, y1: float,
                                      x2: float, y2: float,
                                      scale: float) -> float:
    """Eingefrorene Kernformel, ursprünglich aus validierung_drei_methoden.euclidean_distance() * scale."""
    return math.sqrt((x1 - x2)**2 + (y1 - y2)**2) * scale


# ===========================================================================
# TESTS: Rückprojektion 512 → 1024
# ===========================================================================

class TestCentroid512To1024:
    """_centroid_512_to_1024 in evaluate.py: Inverse von Crop+Resize."""

    def test_crop_offset_correct(self):
        """Crop-Offset (x1, y1) muss mit CROP_CONFIG übereinstimmen."""
        assert _X1 == 44   # 527 - 966//2 = 527 - 483 = 44
        assert _Y1 == 5    # 488 - 966//2 = 488 - 483 = 5

    def test_crop_is_square(self):
        """Crop muss quadratisch sein (CLAUDE.md DD#29 Assumption)."""
        assert CROP_CONFIG['crop_width'] == CROP_CONFIG['crop_height']
        assert _ACT_W == _ACT_H

    def test_backprojection_matches_analytic(self):
        """_centroid_512_to_1024() muss analytischen Y_1024-Werten entsprechen."""
        cx_out, cy_out = _centroid_512_to_1024(
            Y_CX_512, Y_CY_512, CROP_CONFIG,
            orig_w=ORIG_W, orig_h=ORIG_H, image_size=IMAGE_SIZE,
        )
        assert math.isclose(cx_out, Y_CX_1024, rel_tol=1e-9)
        assert math.isclose(cy_out, Y_CY_1024, rel_tol=1e-9)

    def test_no_crop_linear_scale(self):
        """Ohne Crop-Config: lineare Skalierung 512 → 1024."""
        cx_out, cy_out = _centroid_512_to_1024(
            256.0, 256.0, crop_config=None,
            orig_w=1024, orig_h=1024, image_size=512,
        )
        assert math.isclose(cx_out, 512.0)
        assert math.isclose(cy_out, 512.0)

    def test_crop_right_edge_maps_to_crop_end(self):
        """cx_512 = image_size muss auf x1 + act_w projiziert werden."""
        cx_out, _ = _centroid_512_to_1024(
            float(IMAGE_SIZE), 0.0, CROP_CONFIG,
            orig_w=ORIG_W, orig_h=ORIG_H, image_size=IMAGE_SIZE,
        )
        assert math.isclose(cx_out, _X1 + _ACT_W)   # = 44 + 966 = 1010

    def test_crop_left_edge_maps_to_x1(self):
        """cx_512 = 0 muss auf x1 projiziert werden."""
        cx_out, _ = _centroid_512_to_1024(
            0.0, 0.0, CROP_CONFIG,
            orig_w=ORIG_W, orig_h=ORIG_H, image_size=IMAGE_SIZE,
        )
        assert math.isclose(cx_out, float(_X1))


# ===========================================================================
# TESTS: Abweichungsberechnung [mm]
# ===========================================================================

class TestDeviationMm:
    """Abweichungsformel identisch in beiden Skripten, für alle drei Methoden."""

    def test_all_centroids_different(self):
        """Sanity-Check: alle drei Mittelpunkte müssen verschieden sein."""
        assert (H_CX, H_CY)      != (O_CX, O_CY)
        assert (H_CX, H_CY)      != (Y_CX_1024, Y_CY_1024)
        assert (O_CX, O_CY)      != (Y_CX_1024, Y_CY_1024)

    def test_yang_dev_mm_from_1024(self):
        """Yang: Abweichung aus 1024-Space (wie load_boxplot_data)."""
        cx_1024, cy_1024 = _centroid_512_to_1024(
            Y_CX_512, Y_CY_512, CROP_CONFIG,
            orig_w=ORIG_W, orig_h=ORIG_H, image_size=IMAGE_SIZE,
        )
        dev_mm = _load_boxplot_dev_mm(cx_1024, cy_1024, H_CX, H_CY, PIXEL_TO_MM)
        assert math.isclose(dev_mm, _EXPECTED_YANG_MM, rel_tol=1e-9)

    def test_yang_dev_mm_user_formula(self):
        """
        Äquivalenz zur Benutzer-Formel:
            dev_mm = dev_px_512 × (C/512) × pixel_to_mm

        Holland muss dafür vom 1024- in den 512-Space transformiert werden.
        """
        # Holland in 512-Crop-Space (Umkehrung der Projektion)
        h_cx_512 = (H_CX - _X1) * IMAGE_SIZE / _ACT_W
        h_cy_512 = (H_CY - _Y1) * IMAGE_SIZE / _ACT_H

        dev_px_512 = math.sqrt((Y_CX_512 - h_cx_512)**2 + (Y_CY_512 - h_cy_512)**2)
        dev_mm_via_512 = dev_px_512 * (_ACT_W / IMAGE_SIZE) * PIXEL_TO_MM

        assert math.isclose(dev_mm_via_512, _EXPECTED_YANG_MM, rel_tol=1e-9), (
            f"Benutzer-Formel: {dev_mm_via_512:.6f} mm  !=  "
            f"1024-Formel: {_EXPECTED_YANG_MM:.6f} mm"
        )

    def test_ouellet_dev_mm(self):
        """Ouellet: Abweichung direkt in 1024-Space (kein Crop-Faktor)."""
        dev_mm = _load_boxplot_dev_mm(O_CX, O_CY, H_CX, H_CY, PIXEL_TO_MM)
        assert math.isclose(dev_mm, _EXPECTED_OUELLET_MM, rel_tol=1e-9)

    def test_yang_and_ouellet_load_boxplot_vs_validierung_drei(self):
        """Beide eingefrorenen Formeln müssen für Yang und Ouellet dieselben mm-Werte liefern."""
        cx_1024, cy_1024 = _centroid_512_to_1024(
            Y_CX_512, Y_CY_512, CROP_CONFIG,
            orig_w=ORIG_W, orig_h=ORIG_H, image_size=IMAGE_SIZE,
        )

        yang_boxplot       = _load_boxplot_dev_mm(cx_1024, cy_1024, H_CX, H_CY, PIXEL_TO_MM)
        yang_validierung   = _validierung_drei_methoden_dev_mm(H_CX, H_CY, cx_1024, cy_1024,
                                                               PIXEL_TO_MM)

        ouellet_boxplot    = _load_boxplot_dev_mm(O_CX, O_CY, H_CX, H_CY, PIXEL_TO_MM)
        ouellet_validierung = _validierung_drei_methoden_dev_mm(H_CX, H_CY, O_CX, O_CY,
                                                                PIXEL_TO_MM)

        assert math.isclose(yang_boxplot,     yang_validierung,    rel_tol=1e-9)
        assert math.isclose(ouellet_boxplot,  ouellet_validierung, rel_tol=1e-9)

    def test_yang_larger_than_ouellet(self):
        """Sanity-Check: Yang-Centroid weiter von Holland entfernt als Ouellet."""
        assert _EXPECTED_YANG_MM > _EXPECTED_OUELLET_MM

    def test_numerical_values(self):
        """
        Explizite Zahlenwerte für alle Zwischenschritte:
            x1=44, y1=5, act_w=act_h=966
            Y_1024 = (265 × 966/512 + 44,  258 × 966/512 + 5)
            dev_yang_px = ||Y_1024 - H||_2
            dev_yang_mm = dev_yang_px × 0.0573
        """
        expected_x1, expected_y1       = 44, 5
        expected_act_w, expected_act_h = 966, 966

        assert _X1    == expected_x1
        assert _Y1    == expected_y1
        assert _ACT_W == expected_act_w
        assert _ACT_H == expected_act_h

        expected_y_cx_1024 = 265.0 * 966 / 512 + 44
        expected_y_cy_1024 = 258.0 * 966 / 512 + 5
        assert math.isclose(Y_CX_1024, expected_y_cx_1024, rel_tol=1e-12)
        assert math.isclose(Y_CY_1024, expected_y_cy_1024, rel_tol=1e-12)

        expected_dev_px = math.sqrt((expected_y_cx_1024 - 512.0)**2
                                    + (expected_y_cy_1024 - 500.0)**2)
        expected_dev_mm = expected_dev_px * 0.0573
        assert math.isclose(_EXPECTED_YANG_MM, expected_dev_mm, rel_tol=1e-12)
