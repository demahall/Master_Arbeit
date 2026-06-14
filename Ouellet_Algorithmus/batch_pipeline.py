"""
Batch-Pipeline: Vorverarbeitete NPZ → CSV mit Ellipsenparametern
=================================================================
Verarbeitet alle vorverarbeiteten .npz-Dateien, führt die vollständige
Ouellet-Pipeline aus und schreibt die Ergebnisse in eine CSV-Datei.

CSV-Spalten:
  filename         Dateiname des Originalbilds
  frame_nr         Vorzeichenbehafteter Frame-Index (aus Dateiname; negativ = vor Trigger)
  x_center         Mittelpunkt u [px] (Bildkoordinaten)
  y_center         Mittelpunkt v [px] (Bildkoordinaten)
  a       Große Halbachse a [px]
  b       Kleine Halbachse b [px]
  angle_deg        Orientierungswinkel θ [°]
  sigma_u          Standardabweichung u (Kovarianz) [px]
  sigma_v          Standardabweichung v (Kovarianz) [px]
  n_active_px      Anzahl aktiver Pixel in der Maske
  otsu_thresh      Otsu-Schwellwert (Gradienteneinheiten)
  is_bimodal       Bimodalitäts-Heuristik (True/False)
  t_load_ms        Ladezeit NPZ [ms]
  t_mask_ms        Maskenerstellung [ms]
  t_fit_ms         Ouellet-Fit [ms]
  t_total_ms       Gesamtzeit pro Bild [ms]
  status           'ok' oder 'error'
  error_msg        Fehlermeldung (leer wenn ok)

Verwendung:
    python -m ouellet_detector.batch_pipeline \\
        --preprocessed preprocessed/ \\
        --output       ergebnisse.csv \\
        --workers      4
"""

import re
import json
import time
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Einzelbild-Verarbeitung
# ─────────────────────────────────────────────────────────────────────────────

def _process_single_worker(args: tuple) -> dict:
    """
    Worker-Funktion für Parallelverarbeitung (muss picklebar sein).

    Parameters (als tuple, weil ProcessPoolExecutor nur ein Argument nimmt)
    ----------
    npz_path      : Pfad zur .npz-Datei
    coarse_mask   : Grobe Ringmaske (numpy array)
    roi_data      : dict mit Ellipsenfit-Parametern
    n_dilations   : Anzahl Dilatationen für auto_mask
    """
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    from Ouellet_Algorithmus.Detector.detector import OuelletEllipseDetector
    from Ouellet_Algorithmus.ROI.roi_auto import compute_auto_mask

    (npz_path, coarse_mask_crop, bbox,
     roi_data_local, n_dilations) = args

    filename = Path(npz_path).stem.replace('_', ' ')

    # Vorzeichenbehafteten Frame-Index extrahieren: "Y_Camera-000001" → -1, "Y_Camera000001" → 1
    m = re.search(r'(-?\d+)$', Path(npz_path).stem)
    frame_nr = int(m.group(1)) if m else 0

    result_row = {
        'filename':    filename + '.tif',
        'frame_nr':    frame_nr,
        'x_center':    np.nan, 'y_center':    np.nan,
        'a':  np.nan, 'b':  np.nan,
        'angle_deg':   np.nan,
        'sigma_u':     np.nan, 'sigma_v':     np.nan,
        'n_active_px': 0,
        'otsu_thresh': np.nan,
        'is_bimodal':  False,
        't_load_ms':   np.nan, 't_mask_ms': np.nan,
        't_fit_ms':    np.nan, 't_total_ms': np.nan,
        'status':      'error',
        'error_msg':   '',
    }

    t_start = time.perf_counter()

    try:
        # ── 1. NPZ laden ──────────────────────────────────────────────────────
        t0 = time.perf_counter()
        data = np.load(npz_path) #npz data sind nur gecroppte Bilder ohne Maske und bbox
        crop = data['crop']                         # (H_roi, W_roi) uint8
        bbox_arr = data['bbox']                     # (x, y, w, h)
        t_load = (time.perf_counter() - t0) * 1000

        # Coarse Mask auf Crop zuschneiden
        x, y, w, h = bbox_arr
        coarse_crop = coarse_mask_crop[y:y+h, x:x+w] # coarse_crop = coarse_maske in bbox (nicht 1024 x 1024),
        # coarse_mask_crop = coarse_mask in gesamte Pixelbbild (1024 x 1024)

        # ── 2. Automatische Maske (Ouellet) ───────────────────────────────────
        t0 = time.perf_counter()
        fine_mask, info = compute_auto_mask(
            crop, coarse_crop, n_dilations=n_dilations)
        t_mask = (time.perf_counter() - t0) * 1000

        result_row.update({
            'n_active_px': info.n_final_pixels,
            'otsu_thresh': round(info.threshold_abs, 4),
            'is_bimodal':  info.is_bimodal,
        })

        # ── 3. Ouellet-Fit ────────────────────────────────────────────────────
        t0 = time.perf_counter()
        detector = OuelletEllipseDetector()
        #result   = detector.fit(crop, mask=fine_mask) #detector funktioniert in bbox Bilder
        result = detector.fit(fine_mask,mask=coarse_crop)
        t_fit    = (time.perf_counter() - t0) * 1000

        # Koordinaten zurück vom gecroppten bbox ins Originalbild transformieren
        x_center_orig = result.x_center + x
        y_center_orig = result.y_center + y

        su = (np.sqrt(abs(result.covariance_center[0,0]))
              if result.covariance_center is not None else np.nan)
        sv = (np.sqrt(abs(result.covariance_center[1,1]))
              if result.covariance_center is not None else np.nan)

        t_total = (time.perf_counter() - t_start) * 1000

        result_row.update({
            'x_center':   round(x_center_orig, 4),
            'y_center':   round(y_center_orig, 4),
            'a': round(result.a, 4),
            'b': round(result.b, 4),
            'angle_deg':  round(result.angle_deg, 4),
            'sigma_u':    round(su, 6) if not np.isnan(su) else np.nan,
            'sigma_v':    round(sv, 6) if not np.isnan(sv) else np.nan,
            't_load_ms':  round(t_load, 2),
            't_mask_ms':  round(t_mask, 2),
            't_fit_ms':   round(t_fit,  2),
            't_total_ms': round(t_total, 2),
            'status':     'ok',
        })

    except Exception as e:
        result_row['error_msg'] = str(e)
        result_row['t_total_ms'] = round(
            (time.perf_counter() - t_start) * 1000, 2)

    return result_row


# ─────────────────────────────────────────────────────────────────────────────
# Batch-Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_batch(preprocessed_dir: str,
              output_csv:       str,
              n_dilations:      int   = 2,
              n_workers:        int   = 1) -> pd.DataFrame:
    """
    Verarbeitet alle .npz-Dateien und schreibt CSV.

    Parameters
    ----------
    preprocessed_dir : Ordner mit .npz-Dateien und meta.json
    output_csv       : Pfad der Ausgabe-CSV
    min_gradient     : Schwellwert Gradientenberechnung
    n_dilations      : Dilatationen für auto_mask
    n_workers        : Parallele Prozesse (1 = sequenziell)
    """
    pre_path = Path(preprocessed_dir)

    # ── Metadaten und Maske laden ────────────────────────────────────────────
    with open(pre_path / 'meta.json') as f:
        meta = json.load(f)
    coarse_mask = np.load(str(pre_path / 'coarse_mask.npy'))
    roi_data    = meta['roi_data']
    roi_data['ellipse_fit'] = tuple(roi_data['ellipse_fit'])
    bbox        = tuple(meta['coarse_bbox'])   # (x, y, w, h) für Rücktransformation

    print(f"\nBatch-Pipeline")
    print(f"  Preprocessing: {preprocessed_dir}")
    print(f"  Ausgabe CSV:   {output_csv}")
    print(f"  Workers:       {n_workers}")

    # ── NPZ-Dateien finden ───────────────────────────────────────────────────
    npz_files = sorted(
        pre_path.glob("Y_Camera*.npz"),
        key=lambda p: int(re.search(r'(-?\d+)$', p.stem).group(1))
    )
    if not npz_files:
        raise FileNotFoundError(f"Keine .npz-Dateien in {preprocessed_dir}")

    print(f"  Bilder:        {len(npz_files)}")

    # ── Argumente für Worker vorbereiten ─────────────────────────────────────
    worker_args = [
        (str(f), coarse_mask, bbox, roi_data, n_dilations)
        for f in npz_files
    ]

    # ── Verarbeitung ─────────────────────────────────────────────────────────
    rows = []
    t_batch_start = time.perf_counter()

    if n_workers == 1:
        # Sequenziell
        for args in tqdm(worker_args, desc="Ouellet-Fit", unit="img"):
            rows.append(_process_single_worker(args))
    else:
        # Parallel
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_process_single_worker, a): a
                       for a in worker_args}
            for future in tqdm(as_completed(futures),
                               total=len(futures),
                               desc="Ouellet-Fit", unit="img"):
                rows.append(future.result())

    t_batch = time.perf_counter() - t_batch_start

    # ── Sortieren und CSV schreiben ───────────────────────────────────────────
    df = pd.DataFrame(rows)
    df = df.sort_values('frame_nr').reset_index(drop=True)

    # Spaltenreihenfolge
    col_order = [
        'filename', 'frame_nr',
        'x_center', 'y_center',
        'a', 'b', 'angle_deg',
        'sigma_u', 'sigma_v',
        'n_active_px', 'otsu_thresh', 'is_bimodal',
        't_load_ms', 't_mask_ms', 't_fit_ms', 't_total_ms',
        'status', 'error_msg',
    ]
    df = df[[c for c in col_order if c in df.columns]]
    df.to_csv(output_csv, index=False, float_format='%.6f')

    # ── Zusammenfassung ───────────────────────────────────────────────────────
    ok      = df[df['status'] == 'ok']
    errors  = df[df['status'] != 'ok']

    print(f"\n{'='*55}")
    print(f"Batch abgeschlossen")
    print(f"  Bilder gesamt     : {len(df)}")
    print(f"  Erfolgreich       : {len(ok)}")
    print(f"  Fehler            : {len(errors)}")
    print(f"  Gesamtzeit        : {t_batch:.1f} s")
    if len(ok):
        print(f"  Ø t_total/Bild   : {ok['t_total_ms'].mean():.1f} ms")
        print(f"  Ø t_load         : {ok['t_load_ms'].mean():.1f} ms")
        print(f"  Ø t_mask         : {ok['t_mask_ms'].mean():.1f} ms")
        print(f"  Ø t_fit          : {ok['t_fit_ms'].mean():.1f} ms")
        print(f"  Ø x_center       : {ok['x_center'].mean():.3f} px")
        print(f"  Ø y_center       : {ok['y_center'].mean():.3f} px")
        print(f"  Bimodal-Rate     : "
              f"{ok['is_bimodal'].sum()/len(ok)*100:.1f}%")
    print(f"  CSV gespeichert   : {output_csv}")
    print(f"{'='*55}")

    if len(errors):
        print(f"\nFehlerhafte Bilder:")
        for _, row in errors.iterrows():
            print(f"  {row['filename']}: {row['error_msg']}")

    return df


# ── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':

    ##ALLE PARAMETER FÜR DIES VERFAHREN SOLLEN HIER PARSIEREN


    parser = argparse.ArgumentParser(
        description='Batch-Pipeline: NPZ → CSV')
    parser.add_argument('--preprocessed', default='preprocessed/',
                        help='Ordner mit .npz-Dateien')
    parser.add_argument('--output',  default='ergebnisse.csv',
                        help='Ausgabe-CSV-Datei')
    parser.add_argument('--dilations', type=int, default=2,
                        help='Anzahl Dilatationen')
    parser.add_argument('--workers', type=int, default=1,
                        help='Parallele Prozesse (1=sequenziell)')

    args = parser.parse_args()

    run_batch(args.preprocessed, args.output, args.dilations, args.workers)