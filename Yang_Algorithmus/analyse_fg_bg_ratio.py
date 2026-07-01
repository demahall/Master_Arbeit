"""
analyse_fg_bg_ratio.py - T8: Vorder-/Hintergrund-Ratio und Crop-vs-Resize-Entscheidung
========================================================================================

Berechnet den Foreground-Pixel-Anteil ueber alle OK-Masken einer Aufnahme.
Gibt Empfehlung fuer:
  - pos_weight im BCE-Loss  (aktuell reaktiv: 6.25)
  - Crop (768x768, wie Yang) vs. Resize (1024->512, aktuell)

Aufruf:
    python Yang_Algorithmus/analyse_fg_bg_ratio.py
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import MASK_DIR, get_recording_dir

# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------
YANG_CROP_PX  = 768    # Yang et al. crop target [px]
OUR_RESIZE_PX = 512    # aktuell: resize Ziel [px]
CURRENT_POS_W = 6.25   # aktuell gesetztes pos_weight (reaktiv, zu pruefen)
MASK_SUFFIX   = "_mask.png"
METADATA_CSV  = "metadata.csv"


# ===========================================================================
# LADEN
# ===========================================================================

def _load_ok_rows(mask_output_dir: Path) -> list[dict]:
    """Liest metadata.csv; gibt nur Zeilen mit flag='OK' zurueck."""
    csv_path = mask_output_dir / METADATA_CSV
    if not csv_path.exists():
        raise FileNotFoundError(f"Keine metadata.csv gefunden: {csv_path}")
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["flag"] == "OK":
                rows.append(row)
    return rows


# ===========================================================================
# ANALYSE
# ===========================================================================

def analyse(recording_dir: Path) -> dict:
    """
    Laedt alle OK-Masken einer Aufnahme und berechnet:
      - fg_ratio pro Maske (Vordergrund-Pixel / Gesamtpixel)
      - outer-Ellipse-Halbachsen und -Mittelpunkte (fuer Crop-Analyse)
      - Bildgroesse (H, W) aus erster gelesener Maske

    Gibt dict mit Arrays und Metadaten zurueck.
    """
    mask_output_dir = MASK_DIR / recording_dir.name
    masks_dir       = mask_output_dir / "masks"

    if not masks_dir.exists():
        raise FileNotFoundError(
            f"Masken-Verzeichnis nicht gefunden: {masks_dir}\n"
            "  -> Bitte zuerst mask_generator.py ausfuehren."
        )

    ok_rows = _load_ok_rows(mask_output_dir)
    if not ok_rows:
        raise ValueError("Keine Zeilen mit flag='OK' in metadata.csv.")

    print(f"Aufnahme:   {recording_dir.name}")
    print(f"Masken-Dir: {masks_dir}")
    print(f"OK-Masken:  {len(ok_rows)}\n")

    fg_ratios = []
    outer_a   = []
    outer_b   = []
    cx_vals   = []
    cy_vals   = []
    image_H = image_W = None

    for row in ok_rows:
        mask_path = masks_dir / f"{row['filename']}{MASK_SUFFIX}"
        if not mask_path.exists():
            print(f"  WARN: {mask_path.name} nicht gefunden, uebersprungen.")
            continue

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"  WARN: {mask_path.name} nicht lesbar, uebersprungen.")
            continue

        fg_ratios.append(float(np.sum(mask > 0)) / float(mask.size))
        outer_a.append(float(row["a_outer"]))
        outer_b.append(float(row["b_outer"]))
        cx_vals.append(float(row["cx_outer"]))
        cy_vals.append(float(row["cy_outer"]))

        if image_H is None:
            image_H, image_W = mask.shape[:2]

    if not fg_ratios:
        raise ValueError("Keine lesbaren Masken gefunden.")

    return {
        "fg_ratios":       np.array(fg_ratios),
        "outer_a":         np.array(outer_a),
        "outer_b":         np.array(outer_b),
        "cx":              np.array(cx_vals),
        "cy":              np.array(cy_vals),
        "image_H":         image_H,
        "image_W":         image_W,
        "n":               len(fg_ratios),
        "recording_name":  recording_dir.name,
        "mask_output_dir": mask_output_dir,
    }


# ===========================================================================
# BERICHT UND EMPFEHLUNG
# ===========================================================================

def report_and_recommend(result: dict) -> None:
    """Gibt vollstaendigen T8-Bericht aus: FG/BG-Ratio, pos_weight, Crop vs. Resize."""
    fg    = result["fg_ratios"]
    H, W  = result["image_H"], result["image_W"]

    # ── FG/BG-Statistik (volle Bildgroesse) ─────────────────────────────────
    fg_mean = float(fg.mean())
    fg_std  = float(fg.std())
    bg_mean = 1.0 - fg_mean

    # pos_weight bei voller Bildgroesse: Hintergrund / Vordergrund
    pos_weight_full = bg_mean / fg_mean

    # ── pos_weight bei Crop-Szenario ─────────────────────────────────────────
    # Im Crop-Fenster sind gleich viele FG-Pixel, aber weniger Gesamtpixel
    # => FG-Anteil steigt => pos_weight sinkt
    fg_px_mean      = fg_mean * H * W
    fg_ratio_crop   = fg_px_mean / (YANG_CROP_PX ** 2)
    pos_weight_crop = (1.0 - fg_ratio_crop) / fg_ratio_crop

    # ── Crop-Machbarkeit ─────────────────────────────────────────────────────
    # Bedingung 1: Ring passt in Crop-Fenster
    #   max(a_outer, b_outer) <= YANG_CROP_PX / 2
    ring_half     = np.maximum(result["outer_a"], result["outer_b"])
    max_ring_half = float(ring_half.max())
    crop_half     = YANG_CROP_PX // 2
    ring_fits     = max_ring_half <= crop_half

    # Bedingung 2: Crop-Mittelpunkt (= Aussenring-Mittelpunkt) kann ohne
    # Rand-Clipping zentriert werden
    #   min Abstand cx/cy zum Bildrand >= YANG_CROP_PX / 2
    cx, cy      = result["cx"], result["cy"]
    min_margin  = float(min(cx.min(), W - cx.max(), cy.min(), H - cy.max()))
    crop_centered = min_margin >= crop_half
    crop_viable   = ring_fits and crop_centered

    # ── Ausgabe ──────────────────────────────────────────────────────────────
    SEP = "=" * 64
    print(SEP)
    print("  T8 - FG/BG-Ratio und Vorverarbeitungs-Entscheidung")
    print(f"  Aufnahme: {result['recording_name']}")
    print(SEP)
    print(f"  Auswertung: {result['n']} OK-Masken  |  Bild: {H} x {W} px")
    print()

    # Statistik
    print("  Vordergrund-Anteil (volle Bildgroesse):")
    print(f"    FG-Ratio Mittelwert:  {fg_mean:.5f}  ({fg_mean * 100:.3f} %)")
    print(f"    FG-Ratio Std:         {fg_std:.5f}")
    print(f"    FG-Ratio Min / Max:   {fg.min():.5f}  /  {fg.max():.5f}")
    print(f"    FG-Ratio P5  / P95:   {np.percentile(fg, 5):.5f}  /  {np.percentile(fg, 95):.5f}")
    print(f"    BG-Ratio Mittelwert:  {bg_mean:.5f}  ({bg_mean * 100:.3f} %)")
    print()

    # pos_weight
    W_col = 32
    print("  pos_weight-Analyse:")
    print(f"    {'Szenario':<{W_col}} {'FG-Ratio':>10}  {'pos_weight':>11}")
    print("    " + "-" * (W_col + 23))
    print(f"    {'Volles Bild ' + str(H) + 'x' + str(W):<{W_col}} {fg_mean:>10.5f}  {pos_weight_full:>11.2f}")
    print(f"    {'Crop ' + str(YANG_CROP_PX) + 'x' + str(YANG_CROP_PX) + ' (Yang-Szenario)':<{W_col}} {fg_ratio_crop:>10.5f}  {pos_weight_crop:>11.2f}")
    print(f"    {'Aktuell gesetzt':<{W_col}} {'---':>10}  {CURRENT_POS_W:>11.2f}")
    print()

    diff_pct = 100 * (pos_weight_full - CURRENT_POS_W) / CURRENT_POS_W
    if abs(diff_pct) < 20:
        print(f"    pos_weight={CURRENT_POS_W} liegt innerhalb +/-20% vom berechneten Wert.")
    else:
        print(f"    ACHTUNG: pos_weight={CURRENT_POS_W} weicht {diff_pct:+.1f}% vom berechneten Wert ab!")
        print(f"    -> Anpassung auf {pos_weight_full:.1f} (volles Bild) empfohlen.")
    print()

    # Crop-Analyse
    print("  Aussenring-Halbachsen:")
    print(f"    a_outer: {result['outer_a'].mean():.1f} +/- {result['outer_a'].std():.1f} px  "
          f"(min: {result['outer_a'].min():.1f}  max: {result['outer_a'].max():.1f})")
    print(f"    b_outer: {result['outer_b'].mean():.1f} +/- {result['outer_b'].std():.1f} px  "
          f"(min: {result['outer_b'].min():.1f}  max: {result['outer_b'].max():.1f})")
    print(f"    max(a,b) ueber alle Frames: {max_ring_half:.1f} px")
    print(f"    Grenze fuer {YANG_CROP_PX}x{YANG_CROP_PX}-Crop:   {crop_half} px (= crop/2)")
    print()
    print("  Crop-Machbarkeit:")
    print(f"    [{'OK' if ring_fits else 'NEIN'}] Ring passt in {YANG_CROP_PX}x{YANG_CROP_PX}  "
          f"(max ring_half={max_ring_half:.1f} px, Grenze={crop_half} px)")
    print(f"    [{'OK' if crop_centered else 'NEIN'}] Crop zentrierbar ohne Clipping  "
          f"(min Rand-Abstand={min_margin:.1f} px, benoetigt={crop_half} px)")
    print()

    # Empfehlung
    print("  EMPFEHLUNG:")
    if crop_viable:
        print(f"    -> CROP {YANG_CROP_PX}x{YANG_CROP_PX} (wie Yang) ist moeglich.")
        print(f"       1. Crop {YANG_CROP_PX}x{YANG_CROP_PX} zentriert auf Aussenring-Mittelpunkt (cx_outer, cy_outer).")
        print(f"       2. Danach Resize auf {OUR_RESIZE_PX}x{OUR_RESIZE_PX} fuer Dataloader.")
        print(f"       3. pos_weight im Crop-Szenario: {pos_weight_crop:.2f}")
        print(f"          (statt {pos_weight_full:.2f} bei vollem Bild -- FG-Anteil steigt durch Crop)")
        print(f"       4. Masken neu generieren mit Crop-Koordinaten.")
    elif ring_fits and not crop_centered:
        print(f"    -> Ring passt in {YANG_CROP_PX}x{YANG_CROP_PX}, aber Mittelpunkt liegt zu nah am Bildrand.")
        print(f"       Optionen:")
        print(f"       A) Padding der Bilder, dann Crop.")
        print(f"       B) Crop mit adaptivem Clipping (Rand-Pixel duplizieren).")
        print(f"       C) Resize beibehalten (einfacher, weniger Detailverlust am Rand).")
    else:
        min_crop_needed = int(np.ceil(2 * max_ring_half)) + 20
        print(f"    -> RESIZE beibehalten: Ring zu gross fuer {YANG_CROP_PX}x{YANG_CROP_PX}.")
        print(f"       Minimale Crop-Groesse waere {min_crop_needed}x{min_crop_needed} px.")
        print(f"       Aktuelles Resize {H}x{W} -> {OUR_RESIZE_PX}x{OUR_RESIZE_PX} ist korrekte Wahl.")
        print(f"       pos_weight = {pos_weight_full:.2f} (volles Bild, anpassen wenn noetig).")

    print(SEP)


# ===========================================================================
# HISTOGRAMM-PLOT
# ===========================================================================

def save_histogram(result: dict) -> Path:
    """Speichert FG-Ratio-Histogramm als SVG in mask_output_dir."""
    fg       = result["fg_ratios"]
    out_path = result["mask_output_dir"] / "fg_bg_ratio_histogram.svg"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Linkes Subplot: Histogramm FG-Ratio
    ax = axes[0]
    ax.hist(fg * 100, bins=30, color="#2196F3", edgecolor="white", linewidth=0.5)
    ax.axvline(fg.mean() * 100, color="red",    linestyle="--", lw=1.5,
               label=f"Mittelwert {fg.mean()*100:.2f}%")
    ax.axvline(np.percentile(fg, 5)  * 100, color="orange", linestyle=":", lw=1.0,
               label=f"P5  {np.percentile(fg, 5)*100:.2f}%")
    ax.axvline(np.percentile(fg, 95) * 100, color="orange", linestyle=":", lw=1.0,
               label=f"P95 {np.percentile(fg, 95)*100:.2f}%")
    ax.set_xlabel("Vordergrund-Anteil [%]")
    ax.set_ylabel("Anzahl Masken")
    ax.set_title("FG-Ratio Verteilung")
    ax.legend(fontsize=8)

    # Rechtes Subplot: pos_weight bei verschiedenen Szenarien
    ax2 = axes[1]
    fg_mean = float(fg.mean())
    H, W    = result["image_H"], result["image_W"]
    fg_px   = fg_mean * H * W

    crop_sizes = [512, 640, 768, 896, 1024]
    pos_weights = []
    for cs in crop_sizes:
        fg_r = fg_px / (cs ** 2)
        fg_r = min(fg_r, 0.9999)
        pos_weights.append((1.0 - fg_r) / fg_r)

    ax2.plot(crop_sizes, pos_weights, "o-", color="#2196F3", lw=2, markersize=5)
    ax2.axvline(YANG_CROP_PX,  color="green",  linestyle="--", lw=1.2,
                label=f"Yang Crop {YANG_CROP_PX}px")
    ax2.axvline(H,             color="gray",   linestyle=":",  lw=1.2,
                label=f"Volles Bild {H}px")
    ax2.axhline(CURRENT_POS_W, color="red",    linestyle="--", lw=1.2,
                label=f"Aktuell pos_weight={CURRENT_POS_W}")
    ax2.set_xlabel("Crop-Groesse [px]")
    ax2.set_ylabel("Empfohlenes pos_weight")
    ax2.set_title("pos_weight vs. Crop-Groesse")
    ax2.legend(fontsize=8)

    fig.suptitle(f"T8 FG/BG-Ratio – {result['recording_name']}  (n={result['n']})",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(str(out_path), format="svg")
    plt.close(fig)
    print(f"\nHistogramm gespeichert: {out_path}")
    return out_path


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    recording_dir = get_recording_dir()
    result = analyse(recording_dir)
    report_and_recommend(result)
    save_histogram(result)


if __name__ == "__main__":
    main()
