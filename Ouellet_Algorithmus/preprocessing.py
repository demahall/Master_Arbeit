"""
Preprocessing-Pipeline: TIF → NPZ (einmalig)
=============================================
Lädt alle .tif-Bilder aus dem "Bilder"-Ordner,
croppt den ROI, berechnet die grobe Ringmaske einmalig
und speichert alles als .npz für schnellen Zugriff.

Ausgabe-Struktur:
  preprocessed/
    meta.json                  ← ROI-Parameter, Bildgröße, etc.
    coarse_mask.npy            ← Grobe Ringmaske (einmalig, identisch für alle)
    Y_Camera-000001.npz        ← crop (uint8) + bbox
    Y_Camera-000002.npz
    ...

Verwendung:
    python -m ouellet_detector.preprocessing \\
        --input  Bilder/ \\
        --output preprocessed/ \\
        --roi    roi_cache.json
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def load_roi_cache(roi_cache_path: str) -> dict:
    """Lädt roi_cache.json vom ROI-Selektor (nested: outer_ring_roi + bearing_cage_roi)."""
    with open(roi_cache_path, 'r') as f:
        data = json.load(f)

    def _restore(roi: dict) -> dict:
        roi['ellipse_fit'] = tuple(roi['ellipse_fit'])
        roi['points']      = [tuple(p) for p in roi['points']]
        return roi

    data['outer_ring_roi']   = _restore(data['outer_ring_roi'])
    data['bearing_cage_roi'] = _restore(data['bearing_cage_roi'])
    return data


def compute_coarse_mask(image_shape: tuple, roi_data: dict) -> np.ndarray:
    """
    Berechnet die grobe Ringmaske einmalig.
    Wird für alle Bilder wiederverwendet.
    """
    from Ouellet_Algorithmus.ROI.roi_auto import create_ring_mask
    cx, cy, a, b, ang = roi_data['ellipse_fit']
    return create_ring_mask(
        image_shape, cx, cy, a, b, ang,
        roi_data['offset_outer'],
        roi_data['offset_inner']
    )


def crop_to_mask(gray: np.ndarray,
                 coarse_mask: np.ndarray) -> tuple[np.ndarray, tuple]:
    """
    Croppt das Graustufenbild auf die Bounding Box der groben Maske.

    Returns
    -------
    crop  : (H_roi, W_roi) uint8
    bbox  : (x, y, w, h) im Originalbild
    """
    from Ouellet_Algorithmus.ROI.roi_auto import bounding_box
    x, y, w, h = bounding_box(coarse_mask)
    crop = gray[y:y+h, x:x+w]
    return crop.astype(np.uint8), (x, y, w, h)


def preprocess_single(tif_path: str,
                      coarse_mask: np.ndarray,
                      out_path: str) -> dict:
    """
    Verarbeitet ein einzelnes TIF-Bild und speichert es als .npz.

    Returns
    -------
    dict mit Statistiken (Dateigröße, Laufzeit, etc.)
    """
    t0 = time.perf_counter()

    # TIF laden
    img = cv2.imread(str(tif_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Bild konnte nicht geladen werden: {tif_path}")

    # Graustufen
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # Crop auf ROI-Bounding-Box
    crop, bbox = crop_to_mask(gray, coarse_mask) #crop = nur gecroppte Bild, keine mask enthalten

    t_load = time.perf_counter() - t0 #Zeit aufzuladen

    # Als .npz speichern (crop + bbox)
    np.savez_compressed(
        out_path,
        crop = crop,
        bbox = np.array(bbox, dtype=np.int32)
    )

    t_total = time.perf_counter() - t0 #gesamte Zeit
    size_kb  = os.path.getsize(out_path + '.npz') / 1024

    return {
        'file':      os.path.basename(tif_path),
        't_load_ms': round(t_load * 1000, 2),
        't_total_ms':round(t_total * 1000, 2),
        'size_kb':   round(size_kb, 1),
        'crop_shape': crop.shape,
    }


def run_preprocessing(input_dir:  str,
                      output_dir: str,
                      roi_cache:  str,
                      pattern:    str = "Y Camera*.tif") -> None: # name pattern
    """
    Vollständige Preprocessing-Pipeline für alle TIF-Bilder.

    Parameters
    ----------
    input_dir  : Ordner mit .tif-Dateien
    output_dir : Ausgabe-Ordner ("preprocessed/")
    roi_cache  : Pfad zur roi_cache.json
    pattern    : Glob-Muster für Dateinamen
    """
    input_path  = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # ── ROI-Daten laden ──────────────────────────────────────────────────────
    roi_cache_data = load_roi_cache(roi_cache)
    cage_roi = roi_cache_data['bearing_cage_roi']

    # ── Bilddateien finden ───────────────────────────────────────────────────
    tif_files = sorted(input_path.glob(pattern))
    if not tif_files:
        # Fallback: alle .tif-Dateien
        tif_files = sorted(input_path.glob("*.tif"))
    if not tif_files:
        raise FileNotFoundError(f"Keine TIF-Dateien in {input_dir}")
    print(f"\n{len(tif_files)} Bilder gefunden in {input_dir}")

    # ── Grobe Käfigmaske aus erstem Bild berechnen (einmalig) ────────────────
    first_img = cv2.imread(str(tif_files[0]), cv2.IMREAD_GRAYSCALE)
    if first_img is None:
        raise IOError(f"Erstes Bild konnte nicht geladen werden: {tif_files[0]}")

    coarse_mask = compute_coarse_mask(first_img.shape, cage_roi)
    np.save(str(output_path / 'coarse_mask.npy'), coarse_mask)

    # Bounding Box der Maske (für spätere Rücktransformation)
    from Ouellet_Algorithmus.ROI.roi_auto import bounding_box
    bbox = bounding_box(coarse_mask)

    # ── Metadaten speichern ──────────────────────────────────────────────────
    meta = {
        'image_shape':   list(first_img.shape),
        'roi_data':      {k: (list(v) if isinstance(v, (tuple, list)) else v)
                          for k, v in cage_roi.items()
                          if k != 'points'},
        'coarse_bbox':   list(bbox),
        'n_images':      len(tif_files),
        'pattern':       pattern,
        'input_dir':     str(input_path.resolve()),
    }
    with open(output_path / 'meta.json', 'w') as f: ##meta digunakan kah? kalo iya namanya diganti aja
        json.dump(meta, f, indent=2)

    # ── Batch-Preprocessing ──────────────────────────────────────────────────
    print(f"\nStarte Preprocessing...")
    stats = []
    errors = []

    for tif_path in tqdm(tif_files, desc="TIF → NPZ", unit="img"):
        stem     = tif_path.stem.replace(' ', '_')
        out_path = str(output_path / stem)

        try:
            s = preprocess_single(str(tif_path), coarse_mask, out_path)
            stats.append(s)
        except Exception as e:
            errors.append({'file': tif_path.name, 'error': str(e)})
            tqdm.write(f"  FEHLER: {tif_path.name}: {e}")

    # ── Zusammenfassung ──────────────────────────────────────────────────────
    if stats:
        t_mean  = np.mean([s['t_total_ms'] for s in stats])
        t_total = sum(s['t_total_ms'] for s in stats) / 1000
        kb_mean = np.mean([s['size_kb'] for s in stats])
        print(f"\n{'='*50}")
        print(f"Preprocessing abgeschlossen")
        print(f"  Bilder verarbeitet : {len(stats)} / {len(tif_files)}")
        print(f"  Fehler             : {len(errors)}")
        print(f"  Ø Zeit pro Bild    : {t_mean:.1f} ms")
        print(f"  Gesamtzeit         : {t_total:.1f} s")
        print(f"  Ø Dateigröße       : {kb_mean:.1f} KB/Bild")
        crop_shape = stats[0]['crop_shape']
        orig_kb    = (first_img.shape[0] * first_img.shape[1]) / 1024
        print(f"  Crop-Größe         : {crop_shape[1]}×{crop_shape[0]} px "
              f"(Original: {first_img.shape[1]}×{first_img.shape[0]})")
        print(f"  Datenmenge gespart : ~{orig_kb/kb_mean:.1f}x weniger")
        print(f"{'='*50}")

    if errors:
        err_path = output_path / 'preprocessing_errors.json'
        with open(err_path, 'w') as f:
            json.dump(errors, f, indent=2)
        print(f"\nFehler gespeichert: {err_path}")


# ── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Preprocessing: TIF → NPZ')
    parser.add_argument('--input',   default='250620_FAG_M_6k_x_001/',
                        help='Ordner mit .tif-Dateien')
    parser.add_argument('--output',  default='preprocessed/',
                        help='Ausgabe-Ordner')
    parser.add_argument('--roi',     default='roi_cache.json',
                        help='Pfad zur roi_cache.json')
    parser.add_argument('--pattern', default='Y Camera*.tif',
                        help='Dateiname-Muster')
    args = parser.parse_args()

    run_preprocessing(args.input, args.output, args.roi, args.pattern)