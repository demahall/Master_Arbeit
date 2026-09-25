"""Evaluation-Pipeline: Segmentierungsmetriken, Boundary-IoU und Centroid-Abweichung.

Metriken nach Yang et al. (2026), Table 3:
    Accuracy, Precision, Recall, F1-Score, IoU

Zusätzlich für diese Arbeit (Anforderung F3):
    Centroid Deviation [mm] gegenüber Holland-Benchmark
    Zielwert: ≤ 0.02 ± 0.01 mm

Zwei Auswertungspfade: evaluate_model() (einfacher Test-Set-Loop, Val-
Monitoring in training.py/training_apmt.py nutzt mask_to_center()/
batch_centroid_deviation() direkt) und evaluate_recording_cross_domain()
(vollständige Aufnahme-Auswertung inkl. Boundary-IoU, Per-Frame-CSV und
Summary-Zeile). Importiert von scripts/train/evaluate.py, training.py und
training_apmt.py.

Verwendung:
    # Nach dem Training
    from evaluate import evaluate_model
    results = evaluate_model(
        model      = trained_model,
        test_loader= test_dl,
        device     = device,
        pixel_to_mm= 0.02,   # Kalibrierungsfaktor [mm/px]
    )

    # CSV exportieren (via mittelpunkt_csv.py):
    #   python -m kaefigdynamik.inference.mittelpunkt_csv --checkpoint <ckpt>
    #           --recording <name> --method sup --run_index <k> --eval_frame_set @test_split

Author: Danil Almahalli
Date: September 2026
"""

import re
import time
import csv
import torch
import torch.nn as nn
import numpy as np
import cv2
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from kaefigdynamik.inference.centroid import extract_centroid_from_mask

# ===========================================================================
# MASKE -> MITTELPUNKT (einzige Austauschstelle fuer Postprocessing)
# ===========================================================================

def mask_to_center(pred_mask: np.ndarray) -> tuple[Optional[float], Optional[float]]:
    """Zentrale Schnittstelle Maske -> Mittelpunkt.

    Nimmt eine bereits binarisierte Maske entgegen (Arg-Max über die 2
    Ausgabekanäle, nicht fester Threshold) und liefert (x, y) im Netzwerk-
    Koordinatenraum der übergebenen Maske. Dünner Wrapper um
    centroid.extract_centroid_from_mask() (äußere Kontur -> cv2.
    fitEllipseDirect) - bewusst die EINZIGE Austauschstelle für spätere
    Postprocessing-Iterationen (z.B. andere Kontur-/Fit-Strategie): wer sie
    ändert, ändert Val-Monitoring (training.py/training_apmt.py) und
    Test-Auswertung gleichzeitig.

    Parameters
    ----------
    pred_mask : np.ndarray
        Binäre Segmentierungsmaske.

    Returns
    -------
    cx : float or None
    cy : float or None
        (None, None) wenn kein Fit möglich ist (z.B. leere Maske).
    """
    cx, cy, _, _, _ = extract_centroid_from_mask(pred_mask)
    return cx, cy


def batch_centroid_deviation(pred_argmax: np.ndarray, gt_mask: np.ndarray) -> list[float]:
    """Mittelpunktabweichung [px, Netzwerkauflösung] pro Sample eines Batches.

    Val-Monitoring in training.py/training_apmt.py. Wendet mask_to_center()
    auf BEIDE Masken an (Vorhersage UND GT-Ringmaske) - dieselbe Methode für
    beide Seiten, damit die Abweichung nicht durch zwei unterschiedliche
    Zentrums-Definitionen verzerrt wird. Die so gewonnene "GT"-Zentrierung
    ist ein aus der Holland-Ellipsen-Ringmaske refittetes Zentrum, NICHT das
    in der .mat gespeicherte cage_outer.cx/cy selbst (das verwendet
    ausschließlich evaluate_recording_cross_domain() für die eigentliche
    Test-Auswertung) - für ein Trainings-Monitoring-Signal ist diese
    Näherung ausreichend und vermeidet eine zweite, Masken-unabhängige
    Datenquelle (metadata.csv/.mat) im Val-Loop.

    Parameters
    ----------
    pred_argmax : np.ndarray, shape (B, H, W)
        Vorhersage-Maske (argmax-binarisiert), uint8/int.
    gt_mask : np.ndarray, shape (B, H, W)
        Ground-Truth-Ringmaske, uint8/int.

    Returns
    -------
    deviations : list of float
        Eine Abweichung pro Sample; Samples ohne möglichen Fit (z.B. leere
        Maske) werden übersprungen, nicht als NaN aufgenommen.
    """
    devs = []
    for i in range(pred_argmax.shape[0]):
        px, py = mask_to_center(pred_argmax[i])
        gx, gy = mask_to_center(gt_mask[i])
        if px is None or gx is None:
            continue
        devs.append(float(np.hypot(px - gx, py - gy)))
    return devs


# ===========================================================================
# METRIK-BERECHNUNG (Yang et al. Table 3)
# ===========================================================================

@dataclass
class BatchMetrics:
    """Metriken für einen Batch."""
    tp: float = 0.0   # True Positives
    fp: float = 0.0   # False Positives
    fn: float = 0.0   # False Negatives
    tn: float = 0.0   # True Negatives


def compute_batch_metrics(
    pred_binary: torch.Tensor,   # [B, H, W] binär {0,1}
    target:      torch.Tensor,   # [B, H, W] binär {0,1}
) -> BatchMetrics:
    """Pixel-level TP/FP/FN/TN für einen Batch.

    Parameters
    ----------
    pred_binary : torch.Tensor, shape (B, H, W)
        Binäre Vorhersage {0, 1}.
    target : torch.Tensor, shape (B, H, W)
        Binäre Ground Truth {0, 1}.

    Returns
    -------
    metrics : BatchMetrics
    """
    pred = pred_binary.float()
    tgt  = target.float()
    return BatchMetrics(
        tp=(pred * tgt).sum().item(),
        fp=(pred * (1 - tgt)).sum().item(),
        fn=((1 - pred) * tgt).sum().item(),
        tn=((1 - pred) * (1 - tgt)).sum().item(),
    )


def fill_outer_contour(mask: np.ndarray) -> tuple[Optional[np.ndarray], int]:
    """Wandelt eine Segmentierungsmaske in eine gefüllte Scheibe ihrer größten Außenkontur um.

    Vorverarbeitung für boundary_iou(). Nutzt dieselbe Konturauswahl wie
    centroid.extract_ring_contour() (größte RETR_EXTERNAL-Kontur, kein
    ConvexHull) - hier als gefüllte Fläche statt Punktwolke, damit Region-
    und Boundary-IoU auf derselben "bereinigten" Kontur (ohne isolierte
    False-Positive-Blobs) operieren.

    Parameters
    ----------
    mask : np.ndarray, shape (H, W)
        uint8 {0, 1} oder {0, 255}.

    Returns
    -------
    filled_disc : np.ndarray or None
        shape (H, W), uint8 {0, 1}, gefüllte Scheibe der größten Kontur,
        oder None bei leerer Maske/keiner Kontur.
    n_contours : int
        Anzahl der von cv2.findContours gefundenen RETR_EXTERNAL-Konturen
        (0 im degenerate Fall).
    """
    mask_255 = (mask * 255).astype(np.uint8) if mask.max() <= 1 else mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask_255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        return None, 0

    largest = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(mask_255)
    cv2.drawContours(filled, [largest], -1, color=255, thickness=cv2.FILLED)
    return (filled > 0).astype(np.uint8), len(contours)


def _boundary_band(filled: np.ndarray, d: int = 1) -> np.ndarray:
    """Symmetrischer Boundary-Streifen je d Pixel nach innen UND außen um die Außenkontur.

    Cheng et al. 2021: A_d = alle Pixel innerhalb Distanz d von der
    Konturlinie, beidseitig. Umsetzung als Dilation XOR Erosion (disk d);
    bei d=1 also Gesamtbreite 2 Pixel.

    Parameters
    ----------
    filled : np.ndarray, shape (H, W)
        uint8 {0, 1}, gefüllte Scheibe (fill_outer_contour()).
    d : int, optional
        Streifenbreite in Pixel (Default 1).

    Returns
    -------
    band : np.ndarray, shape (H, W), dtype bool
        Boundary-Streifen.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
    dilated = cv2.dilate(filled, kernel)
    eroded  = cv2.erode(filled, kernel)
    return (dilated ^ eroded).astype(bool)


def boundary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray, d: int = 1) -> tuple[float, bool]:
    """Boundary IoU (Außenkontur-Streifen der Breite d) zwischen Vorhersage- und GT-Maske.

    Postprocessing-Diagnostik, ergänzt die Region-IoU aus
    aggregate_metrics(). Region-IoU kann Kontur-Wackeln verdecken, das über
    den Ellipsenfit die Zentroid-Präzision beeinflusst - Boundary IoU
    diagnostiziert gezielt die Außenkontur-Qualität.

    Beide Masken werden zuerst via fill_outer_contour() zur gefüllten Scheibe
    ihrer größten Außenkontur konvertiert (GT-Symmetrie: Holland-Ringmaske
    und Vorhersage werden identisch behandelt). Der Boundary-Streifen jeder
    Scheibe ist ein symmetrischer Streifen je d Pixel nach innen UND außen um
    die Konturlinie (Cheng et al. 2021: A_d = alle Pixel innerhalb Distanz d
    von der Kontur, beidseitig) - erzeugt durch morphologische Dilation XOR
    Erosion (disk d); bei d=1 also Gesamtbreite 2 Pixel. IoU wird nur zwischen
    diesen beiden Streifen berechnet.

    Parameters
    ----------
    pred_mask : np.ndarray, shape (H, W)
        Binarisierte Vorhersage-Maske (Arg-Max).
    gt_mask : np.ndarray, shape (H, W)
        Binäre GT-Ringmaske.
    d : int, optional
        Breite des Boundary-Streifens in Pixel (Default 1).

    Returns
    -------
    iou : float
        Boundary-IoU, oder NaN bei degeneriertem Fall (eine oder beide
        Masken ohne Kontur).
    single_contour : bool
        True wenn die Vorhersage-Maske genau eine RETR_EXTERNAL-Kontur hat,
        False bei > 1 (z.B. fragmentierte Segmentierung) oder degeneriertem
        Fall.
    """
    pred_filled, n_contours_pred = fill_outer_contour(pred_mask)
    gt_filled, _ = fill_outer_contour(gt_mask)

    if pred_filled is None or gt_filled is None:
        return float('nan'), False

    pred_band = _boundary_band(pred_filled, d)
    gt_band   = _boundary_band(gt_filled, d)

    union = pred_band | gt_band
    if not union.any():
        return float('nan'), n_contours_pred == 1

    intersection = pred_band & gt_band
    iou = float(intersection.sum()) / float(union.sum())
    return iou, n_contours_pred == 1


def aggregate_metrics(metrics_list: list[BatchMetrics]) -> dict:
    """Aggregiert Batch-Metriken zur Gesamtevaluation.

    Berechnung über akkumulierte TP/FP/FN/TN (micro-average). Entspricht
    Yang et al. Table 3.

    Parameters
    ----------
    metrics_list : list of BatchMetrics

    Returns
    -------
    metrics : dict
        'accuracy', 'precision', 'recall', 'f1', 'iou'.
    """
    eps = 1e-7
    tp = sum(m.tp for m in metrics_list)
    fp = sum(m.fp for m in metrics_list)
    fn = sum(m.fn for m in metrics_list)
    tn = sum(m.tn for m in metrics_list)

    accuracy  = (tp + tn) / (tp + fp + fn + tn + eps)
    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    iou       = tp / (tp + fp + fn + eps)    # Jaccard Index

    return {
        'accuracy':  accuracy,
        'precision': precision,
        'recall':    recall,
        'f1':        f1,
        'iou':       iou,
    }


# ===========================================================================
# INFERENZ-LAUFZEIT (Yang et al. Table 5: 9.27 ms/Bild)
# ===========================================================================

def measure_inference_time(
    model:  nn.Module,
    device: torch.device,
    n_runs: int = 100,
    image_size: int = 512,
    in_channels: int = 3,
) -> float:
    """Misst mittlere Inferenzzeit [ms/Bild] bei Batch=1.

    Referenz Yang et al. Table 5: 9.27 ms auf RTX 4060.

    Parameters
    ----------
    model : nn.Module
    device : torch.device
    n_runs : int, optional
        Anzahl gemessener Forward-Passes (Default 100).
    image_size : int, optional
        Kantenlänge des quadratischen Dummy-Inputs (Default 512).
    in_channels : int, optional
        Kanäle des Dummy-Inputs (Default 3).

    Returns
    -------
    elapsed_ms : float
        Mittlere Inferenzzeit pro Bild [ms].
    """
    model.eval()
    dummy = torch.randn(1, in_channels, image_size, image_size, device=device)

    # Warm-up (GPU-Cache aufwärmen)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model(dummy)
            if device.type == 'cuda':
                torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    return elapsed_ms


def _centroid_512_to_1024(
    cx: float, cy: float,
    crop_config: Optional[dict],
    orig_w: int = 1024,
    orig_h: int = 1024,
    image_size: int = 512,
) -> tuple:
    """Transformiert Centroid von 512-Crop-Space → 1024-Original-Bildraum.

    Entspricht der Rückskalierung in mittelpunkt_csv.py:
        cx_1024 = cx_512 * (act_w / image_size) + x1
    mit scale_x und scale_y getrennt (für den Fall nicht-quadratischer Crops).

    Parameters
    ----------
    cx : float
    cy : float
        Centroid im 512-Crop-Space.
    crop_config : dict or None
        Crop-Konfiguration (crop_center_x/y, crop_width/height), oder None
        für Vollbild (keine Crop-Rückrechnung).
    orig_w : int, optional
    orig_h : int, optional
        Original-Bildgröße (Default 1024×1024).
    image_size : int, optional
        Netzwerk-Eingabegröße (Default 512).

    Returns
    -------
    cx_1024 : float
    cy_1024 : float
    """
    if crop_config is None:
        return cx * orig_w / image_size, cy * orig_h / image_size
    ccx = crop_config['crop_center_x']
    ccy = crop_config['crop_center_y']
    cw  = crop_config['crop_width']
    ch  = crop_config['crop_height']
    x1  = max(0, ccx - cw // 2)
    y1  = max(0, ccy - ch // 2)
    act_w = min(orig_w, x1 + cw) - x1
    act_h = min(orig_h, y1 + ch) - y1
    return cx * act_w / image_size + x1, cy * act_h / image_size + y1


# ===========================================================================
# HAUPT-EVALUATION
# ===========================================================================

@torch.no_grad()
def evaluate_model(
    model:       nn.Module,
    test_loader: DataLoader,
    device:      torch.device,
    pixel_to_mm: float = None,
    crop_config: Optional[dict] = None,
    orig_w:      int = 1024,
    orig_h:      int = 1024,
) -> dict:
    """Vollständige Evaluation auf dem Test-Set.

    Metriken:
        Accuracy, Precision, Recall, F1, IoU   (Yang et al. Table 3)
        Centroid Deviation [px] und [mm]        (Anforderung F3)
        Inferenzzeit [ms/Bild]                  (Yang et al. Table 5)

    Parameters
    ----------
    model : nn.Module
        Trainiertes SAMUNet.
    test_loader : DataLoader
        DataLoader ohne Augmentation.
    device : torch.device
    pixel_to_mm : float or None, optional
        Kalibrierungsfaktor. None → Deviation nur in Pixel.
    crop_config : dict or None, optional
        Crop-Konfiguration für die Centroid-Rückskalierung.
    orig_w : int, optional
    orig_h : int, optional
        Original-Bildgröße (Default 1024×1024).

    Returns
    -------
    results : dict
        Alle Metriken (siehe _print_results()).
    """
    model.eval()

    all_metrics      = []
    centroid_devs_px = []   # Centroid Deviation in Pixeln (Netzwerkauflösung)

    print(f"\n{'─'*55}")
    print(f"  Evaluation auf Test-Set ({len(test_loader)} Batches)")
    print(f"{'─'*55}")

    for batch in test_loader:
        images = batch['image'].to(device)     # [B, 3, 512, 512]
        masks  = batch['mask'].to(device)      # [B, 512, 512]

        pred = model(images)                   # [B, 2, 512, 512] Sigmoid je Kanal
        # Arg-max über die 2 Kanäle (Hintergrund/Käfig) statt festem Threshold
        # auf nur einem Kanal (äquivalent zu argmax auf Logits/Softmax, s. Algorithm 1).
        pred_binary = pred.argmax(dim=1).long()   # [B, 512, 512]

        bm = compute_batch_metrics(pred_binary, masks)
        all_metrics.append(bm)

    # Aggregieren
    seg_results = aggregate_metrics(all_metrics)

    # Centroid Deviation
    if centroid_devs_px:
        dev_mean_px = float(np.mean(centroid_devs_px))
        dev_std_px  = float(np.std(centroid_devs_px))
    else:
        dev_mean_px = dev_std_px = float('nan')

    if pixel_to_mm and not np.isnan(dev_mean_px):
        dev_mean_mm = dev_mean_px * pixel_to_mm
        dev_std_mm  = dev_std_px  * pixel_to_mm
        f3_met      = dev_mean_mm <= 0.02
    else:
        dev_mean_mm = dev_std_mm = float('nan')
        f3_met      = None

    # Inferenzzeit
    in_ch = batch['image'].shape[1]
    inference_ms = measure_inference_time(model, device, in_channels=in_ch)

    results = {
        **seg_results,
        'centroid_dev_mean_px': dev_mean_px,
        'centroid_dev_std_px':  dev_std_px,
        'centroid_dev_mean_mm': dev_mean_mm,
        'centroid_dev_std_mm':  dev_std_mm,
        'f3_requirement_met':   f3_met,       # ≤ 0.02 mm (Anforderung F3)
        'inference_ms':         inference_ms,
        'n_test_images':        len(centroid_devs_px),
    }

    _print_results(results)
    return results


def _print_results(r: dict):
    """Druckt Evaluationsergebnisse formatiert (siehe evaluate_model())."""
    print(f"\n{'═'*55}")
    print(f"  EVALUATIONSERGEBNISSE")
    print(f"{'═'*55}")
    print(f"  Segmentierung (Yang et al. Table 3):")
    print(f"    Accuracy:  {r['accuracy']:.4f}")
    print(f"    Precision: {r['precision']:.4f}")
    print(f"    Recall:    {r['recall']:.4f}")
    print(f"    F1-Score:  {r['f1']:.4f}")
    print(f"    IoU:       {r['iou']:.4f}")
    print(f"\n  Referenz Yang et al. APMT-SAM-UNet (Table 3):")
    print(f"    Accuracy=0.9964, Precision=0.9850,")
    print(f"    Recall=0.9948,   F1=0.9898,  IoU=0.9731")
    print(f"\n  Centroid Deviation (Anforderung F3: ≤ 0.02 mm):")
    print(f"    Deviation: {r['centroid_dev_mean_px']:.3f} ± "
          f"{r['centroid_dev_std_px']:.3f} px")
    if not np.isnan(r['centroid_dev_mean_mm']):
        f3_icon = '✓' if r['f3_requirement_met'] else '✗'
        print(f"    Deviation: {r['centroid_dev_mean_mm']:.4f} ± "
              f"{r['centroid_dev_std_mm']:.4f} mm  {f3_icon} F3")
    else:
        print(f"    (pixel_to_mm nicht gesetzt → kein mm-Vergleich)")
    print(f"\n  Laufzeit:")
    print(f"    Inferenz:  {r['inference_ms']:.2f} ms/Bild (Batch=1)")
    print(f"    Referenz:  9.27 ms/Bild (Yang et al. RTX 4060)")
    print(f"{'═'*55}\n")


# ===========================================================================
# CSV-EXPORT
# ===========================================================================

def save_results_csv(results: dict, path: Path):
    """Speichert Evaluationsergebnisse als CSV (Spalten: metric, value).

    Parameters
    ----------
    results : dict
        z.B. Rückgabe von evaluate_model().
    path : Path
        Zielpfad der CSV.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'value'])
        for k, v in results.items():
            writer.writerow([k, f"{v:.6f}" if isinstance(v, float) else v])
    print(f"  Ergebnisse gespeichert: {path}")


# Gemeinsame Spaltenliste für Summary-CSVs, damit Transfer-Task-Summaries
# (eval_summary_a_nach_b.csv) und die bestehenden K1/K3-Summaries
# kompatibel bleiben.
# 'boundary_iou_avg' - Mittel der per-Frame boundary_iou-Werte einer
# Aufnahme, NaN-Frames ignoriert. Nur vom Split-Kontrakt-Pfad
# (scripts/train/evaluate.py) tatsächlich befüllt; evaluate_recording_cross_domain()s
# eigener Rückgabewert (Transfer-Task-Pfad) berechnet dieses Aggregat NICHT -
# append_summary_row() schreibt dort einfach "" für diese Spalte
# (row.get(c, "")-Fallback), kein Fehler.
# 'single_contour_pct' am Ende ergänzt - Anteil [%] der ausgewerteten Frames
# mit genau EINER RETR_EXTERNAL-Kontur (single_contour==True) als
# Qualitätsindikator je Aufnahme (bei guter Segmentierung nahe 100). Ersetzt
# die frühere per-Frame single_contour-Spalte (deren Einzelwerte kaum
# interpretierbar waren). BEIDE Pfade befüllen diese Spalte: scripts/train/evaluate.py
# und evaluate_recording_cross_domain() berechnen den Prozentsatz intern.
SUMMARY_COLS = [
    "run_index", "recording", "eval_split", "n_frames",
    "accuracy", "precision", "recall", "f1", "iou",
    "centroid_dev_mean_px", "centroid_dev_std_px",
    "centroid_dev_mean_mm", "centroid_dev_std_mm",
    "inference_ms_mean", "pixel_to_mm",
    "boundary_iou_avg",
    "single_contour_pct",
]


def append_summary_row(row: dict, summary_csv: Path) -> None:
    """Hängt eine Zeile an eine Summary-CSV an, Spalten = SUMMARY_COLS.

    Schreibt den Header nur beim ersten Aufruf (Datei existiert noch nicht).
    `row` muss zusätzlich zu den evaluate_recording_cross_domain()-Feldern
    'run_index' und 'eval_split' enthalten. Für Transfer-Tasks entsteht so
    eine einzige, über mehrere Läufe wachsende Datei (eval_summary_a_nach_b.csv)
    statt einer separaten Datei pro Lauf.

    Schema-Guard: existiert die Datei bereits, wird ihr Header gegen das
    AKTUELLE SUMMARY_COLS geprüft. Bei Mismatch (z.B. eine vor der
    'boundary_iou_avg'-Erweiterung erzeugte Datei mit einer Spalte weniger)
    wird ein ValueError mit Klartext-Diff geworfen - KEIN stilles Anhängen
    versetzter Spalten (Zeilen mit N Werten unter einem Header mit N-1
    Namen). Gewählte Variante: Fehler statt Migration - eine automatische
    Neuschreibung bestehender, bereits ausgewerteter Summary-CSVs (die z.B.
    Grundlage für Aggregationen oder Validierung/validierung.py-Deltas sein
    können) wäre eine stille Datenmutation; ein klarer Abbruch zwingt zu
    einer bewussten Entscheidung (alte Datei umbenennen/löschen oder neuen
    --out_dir wählen) statt automatisch draufzuschreiben.

    Parameters
    ----------
    row : dict
        Muss 'run_index' und 'eval_split' zusätzlich zu den SUMMARY_COLS-
        Feldern enthalten; fehlende Schlüssel werden als "" geschrieben.
    summary_csv : Path
        Zielpfad der Summary-CSV.

    Raises
    ------
    ValueError
        Wenn eine bestehende Datei einen anderen Header als SUMMARY_COLS hat.
    """
    summary_csv = Path(summary_csv)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not summary_csv.exists()

    if not write_header:
        with open(summary_csv, 'r', encoding='utf-8', newline='') as f:
            existing_header = next(csv.reader(f), [])
        if existing_header != SUMMARY_COLS:
            missing = [c for c in SUMMARY_COLS if c not in existing_header]
            extra = [c for c in existing_header if c not in SUMMARY_COLS]
            raise ValueError(
                f"Summary-CSV-Schema-Mismatch: {summary_csv} hat einen anderen "
                f"Header als das aktuelle SUMMARY_COLS.\n"
                f"  Vorhanden: {existing_header}\n"
                f"  Erwartet:  {SUMMARY_COLS}\n"
                f"  Fehlt in Datei: {missing or '-'}\n"
                f"  Zusätzlich in Datei: {extra or '-'}\n"
                f"Fix: alte Datei umbenennen/löschen oder --out_dir auf einen neuen "
                f"Pfad setzen, statt in eine Datei mit altem Schema hineinzuschreiben "
                f"(verhindert stillen Spaltenversatz)."
            )

    with open(summary_csv, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(SUMMARY_COLS)
        writer.writerow([_fmt_summary_val(row.get(c, "")) for c in SUMMARY_COLS])
    print(f"  Summary-Zeile angehängt: {summary_csv}")


def _fmt_summary_val(v):
    """Formatiert einen Summary-Wert für die CSV (Floats auf 8 Nachkommastellen, NaN als 'nan')."""
    if isinstance(v, float):
        return f"{v:.8f}" if v == v else "nan"   # NaN-Check
    return v


# ===========================================================================
# CROSS-DOMAIN DATASET (Modul-Ebene – nötig für DataLoader num_workers > 0)
# ===========================================================================

class _CrossDomainDataset(Dataset):
    """TIF + GT-Masken-Dataset für evaluate_recording_cross_domain().

    Muss auf Modulebene stehen, damit pickle (für DataLoader-Worker) funktioniert.
    Lokale Klassen innerhalb einer Funktion können nicht gepickelt werden.
    """
    def __init__(self, records: list, crop_config: Optional[dict], image_size: int):
        self.records     = records
        self.crop_config = crop_config
        self.image_size  = image_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        """Lädt TIF+Maske, croppt/resized auf image_size, gibt Tensoren + GT-Zentrum zurück."""
        rec = self.records[idx]
        img = cv2.imread(str(rec["tif_path"]), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        oh, ow = img.shape[:2]
        gt = cv2.imread(str(rec["mask_path"]), cv2.IMREAD_GRAYSCALE)

        cc = self.crop_config
        if cc:
            ccx, ccy = cc['crop_center_x'], cc['crop_center_y']
            cw,  ch  = cc['crop_width'],    cc['crop_height']
            x1 = max(0, ccx - cw // 2)
            y1 = max(0, ccy - ch // 2)
            img = img[y1:min(oh, y1 + ch), x1:min(ow, x1 + cw)]
            gt  = gt[y1:min(oh, y1 + ch), x1:min(ow, x1 + cw)]

        sz = self.image_size
        img = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_LINEAR)
        gt  = cv2.resize(gt,  (sz, sz), interpolation=cv2.INTER_NEAREST)

        img_t  = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        mask_t = torch.from_numpy((gt > 127).astype(np.int64))
        return {
            "image":    img_t,
            "mask":     mask_t,
            "frame_nr": rec["frame_nr"],
            "gt_cx":    float(rec["gt_cx"]),
            "gt_cy":    float(rec["gt_cy"]),
        }


# ===========================================================================
# CROSS-DOMAIN EVALUATION HARNESS
# ===========================================================================

@torch.no_grad()
def evaluate_recording_cross_domain(
    checkpoint_path: Path,
    recording_dir:   Path,
    mask_root:       Path,
    eval_frame_set:  Optional[set]  = None,
    crop_config:     Optional[dict] = None,
    device:          Optional[torch.device] = None,
    image_size:      int            = 512,
    batch_size:      int            = 8,
    num_workers:     int            = 4,
    orig_size:       tuple          = (1024, 1024),
    out_csv:         Optional[Path] = None,
    summary_csv:     Optional[Path] = None,
    run_index:       Optional[int]  = None,
    eval_split:      Optional[str]  = None,
) -> dict:
    """Cross-Domain Evaluation für eine Aufnahme.

    Mask-Metriken: nativ in 512-Crop-Space (Pred-512 vs GT-512).
    Centroid: 512-Crop → 1024 → mm via aufnahme-eigenem UmrechenfaktorPx2mm.
    Holland-Match: per frame_nr. Nur saubere Holland-Frames.

    Parameters
    ----------
    checkpoint_path : Path
        Pfad zum trainierten Checkpoint (supervised oder APMT-Teacher,
        erkannt am 'teacher_state_dict'-Key).
    recording_dir : Path
        TIF-Aufnahme-Ordner.
    mask_root : Path
        MASK_DIR (enthält <aufnahme>/masks/*_mask.png).
    eval_frame_set : set of int or None, optional
        None = alle validen Holland-Frames; sonst nur diese frame_nrs. K1
        (Source): Testsplit-frame_nrs (Rest nach train_count=900 + 15% Val);
        K3 (Target): alle validen.
    crop_config : dict or None, optional
        crop_center_x/y, crop_width/height; None = Vollbild.
    device : torch.device or None, optional
        Zielgerät; None wählt automatisch (CUDA > MPS > CPU).
    image_size : int, optional
        Netzwerk-Eingabegröße (Default 512).
    batch_size : int, optional
    num_workers : int, optional
    orig_size : tuple, optional
        (orig_h, orig_w) – Standard (1024, 1024) für alle Aufnahmen.
    out_csv : Path or None, optional
        Pfad für per-Frame-CSV; None = kein Export. Spalten: frame_nr,
        x_center, y_center, a, b, angle_deg [1024-px], inference_ms
        [Forward-Pass + Ellipsenfit], boundary_iou. Abweichung/Holland-GT
        werden NICHT geschrieben – nur intern für die Summary genutzt.
    summary_csv : Path or None, optional
        Pfad für eine wachsende Summary-CSV (z.B. Transfer-Tasks
        eval_summary_a_nach_b.csv); None = kein Export. Hängt eine Zeile an
        (Spalten: evaluate.SUMMARY_COLS). Erfordert run_index/eval_split
        (sonst ValueError).
    run_index : int or None, optional
        Lauf-Nummer für die Summary-Zeile (Pflicht wenn summary_csv gesetzt).
    eval_split : str or None, optional
        "K1_source" | "K3_target" für die Summary-Zeile (Pflicht wenn
        summary_csv gesetzt).

    Returns
    -------
    result : dict
        recording : Aufnahme-Name
        n_frames : Anzahl ausgewerteter Frames
        accuracy/precision/recall/f1/iou : Mask-Metriken (512-Space)
        centroid_dev_mean_px/std_px : Centroid-Abweichung [px, 1024-Space]
        centroid_dev_mean_mm/std_mm : Centroid-Abweichung [mm]
        pixel_to_mm : verwendeter Kalibrierungsfaktor
        single_contour_pct : Anteil Frames mit genau einer Außenkontur [%]

    Raises
    ------
    ValueError
        Wenn summary_csv gesetzt ist, aber run_index oder eval_split fehlt.
    """
    # Lazy imports – Abhängigkeiten nur für diese Funktion
    from kaefigdynamik.paths import load_mat_from_data_subfolder, MASK_DIR as _DEFAULT_MASK_DIR
    from kaefigdynamik.io.frame_alignment import build_frame_alignment, get_valid_frames
    from kaefigdynamik.model.sam_unet import SAMUNet

    recording_dir   = Path(recording_dir)
    mask_root       = Path(mask_root)
    checkpoint_path = Path(checkpoint_path)
    orig_h, orig_w  = orig_size

    if summary_csv is not None and (run_index is None or eval_split is None):
        raise ValueError(
            "summary_csv gesetzt, aber run_index/eval_split fehlen "
            "(beide Pflicht für eine vollständige Summary-Zeile)."
        )

    # ── Gerät ──────────────────────────────────────────────────────────────
    if device is None:
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
            num_workers = 0
        else:
            device = torch.device('cpu')

    # ── Modell laden (supervised oder APMT-Teacher) ─────────────────────────
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    if 'teacher_state_dict' in ckpt:
        cfg_saved = ckpt.get('config', {})
        model = SAMUNet(
            in_channels=3,
            n_classes=int(cfg_saved.get('n_classes', 2)),
            base=int(cfg_saved.get('base_channels', 16)),
            use_sam=bool(cfg_saved.get('use_sam', True)),
        ).to(device)
        model.load_state_dict(ckpt['teacher_state_dict'])
        print(f"  Checkpoint: APMT Teacher  Epoche={ckpt.get('epoch', '?')}")
    else:
        from kaefigdynamik.training.training import TrainConfig as _TC
        _tc = _TC()
        model = SAMUNet(_tc.in_channels, _tc.n_classes, _tc.base_channels).to(device)
        state_key = 'model' if 'model' in ckpt else 'student_state_dict'
        model.load_state_dict(ckpt[state_key])
        print(f"  Checkpoint: Supervised  Epoche={ckpt.get('epoch', '?')}  "
              f"val_loss={ckpt.get('val_loss', float('nan')):.4f}")
    model.eval()

    # ── Holland laden (aufnahme-eigener UmrechenfaktorPx2mm) ───────────────
    params = load_mat_from_data_subfolder(recording_dir)
    pixel_to_mm = float(params.pixel_to_mm) if params.pixel_to_mm else float('nan')
    alignment   = build_frame_alignment(params, recording_dir)
    valid       = get_valid_frames(alignment)
    params.close()

    # ── Frame-Records aufbauen ─────────────────────────────────────────────
    mask_dir = mask_root / recording_dir.name / "masks"
    frame_records = []

    for fnr, entry in sorted(valid.items()):
        if eval_frame_set is not None and fnr not in eval_frame_set:
            continue
        co = entry["cage_outer"]
        ci = entry.get("cage_inner")
        if co is None:
            continue
        tif_path = entry["tif_path"]
        if tif_path is None or not tif_path.exists():
            continue
        mask_path = mask_dir / (tif_path.stem + "_mask.png")
        if not mask_path.exists():
            continue

        # GT-Centroid: cage_outer-Zentrum (äußere Kontour, konsistent mit Ouellet + mittelpunkt_csv.py)
        gt_cx = co["cx"]
        gt_cy = co["cy"]

        frame_records.append({
            "frame_nr": fnr,
            "tif_path": tif_path,
            "mask_path": mask_path,
            "gt_cx": gt_cx,
            "gt_cy": gt_cy,
        })

    if not frame_records:
        print(f"  [WARN] {recording_dir.name}: Keine auswertbaren Frames "
              f"(eval_frame_set={len(eval_frame_set) if eval_frame_set else 'alle'}, "
              f"GT-Masken in {mask_dir})")
        empty_result = {
            "recording": recording_dir.name, "n_frames": 0,
            "accuracy": float("nan"), "precision": float("nan"),
            "recall": float("nan"), "f1": float("nan"), "iou": float("nan"),
            "centroid_dev_mean_px": float("nan"), "centroid_dev_std_px": float("nan"),
            "centroid_dev_mean_mm": float("nan"), "centroid_dev_std_mm": float("nan"),
            "inference_ms_mean": float("nan"),
            "pixel_to_mm": pixel_to_mm,
            "single_contour_pct": float("nan"),
        }
        if summary_csv is not None:
            append_summary_row(
                {**empty_result, "run_index": run_index, "eval_split": eval_split},
                summary_csv,
            )
        return empty_result

    # ── Dataset: TIF + GT-Maske, Crop+Resize auf 512 ─────────────────────────
    ds = _CrossDomainDataset(frame_records, crop_config, image_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    print(f"\n  Cross-Domain Eval: {recording_dir.name}")
    print(f"  Frames: {len(frame_records)}  |  Gerät: {device}  |  px→mm: {pixel_to_mm:.6f}")

    # ── Inferenz + Metrik-Akkumulation ─────────────────────────────────────
    all_metrics    = []
    dev_px_list    = []
    infer_ms_list  = []   # K2: Laufzeit pro Bild
    per_frame_rows = []
    n_single_contour = 0  # Zähler für single_contour_pct (Summary)

    for batch in loader:
        images    = batch["image"].to(device)
        masks_gt  = batch["mask"].to(device)
        frame_nrs = batch["frame_nr"].tolist()
        gt_cxs    = [float(v) for v in batch["gt_cx"]]
        gt_cys    = [float(v) for v in batch["gt_cy"]]

        # Timing K2 (Laufzeit): Forward-Pass pro Bild (Batch-Zeit / B), cuda.sync
        # vor/nach. Der Ellipsenfit wird pro Frame separat gemessen und addiert –
        # inference_ms = Forward-Pass + Ellipsenfit (exkl. Preprocessing/Resize).
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0       = time.perf_counter()
        pred     = model(images)                # [B, 2, 512, 512] Sigmoid je Kanal
        # Arg-max über die 2 Kanäle (Hintergrund/Käfig) statt festem Threshold
        # auf nur einem Kanal (äquivalent zu argmax auf Logits/Softmax, s. Algorithm 1).
        pred_bin = pred.argmax(dim=1).long()    # [B, 512, 512]
        if device.type == 'cuda':
            torch.cuda.synchronize()
        infer_ms_per_image = (time.perf_counter() - t0) * 1000.0 / images.shape[0]

        bm = compute_batch_metrics(pred_bin, masks_gt)
        all_metrics.append(bm)

        for i in range(images.shape[0]):
            mask_np = pred_bin[i].cpu().numpy().astype(np.uint8)

            # inference_ms = Forward-Pass (per-Bild) + Ellipsenfit (Contour + Centroid)
            t_fit = time.perf_counter()
            cx_512, cy_512, a_512, b_512, angle_deg = extract_centroid_from_mask(mask_np)
            fit_ms   = (time.perf_counter() - t_fit) * 1000.0
            total_ms = infer_ms_per_image + fit_ms
            infer_ms_list.append(total_ms)

            # Boundary IoU (Postprocessing-Diagnostik): AUSSERHALB des
            # Zeitmessblocks (t0..t_fit) - beeinflusst inference_ms nicht.
            gt_mask_np = masks_gt[i].cpu().numpy().astype(np.uint8)
            b_iou, single_contour = boundary_iou(mask_np, gt_mask_np, d=1)
            if single_contour:
                n_single_contour += 1

            # per-Frame-CSV: frame_nr, x_center, y_center, a, b, angle_deg (1024-Space), inference_ms
            # single_contour NICHT mehr per-Frame - als single_contour_pct aggregiert in die Summary.
            row = {
                "frame_nr":       int(frame_nrs[i]),
                "x_center":       "",
                "y_center":       "",
                "a":              "",
                "b":              "",
                "angle_deg":      "",
                "inference_ms":   f"{total_ms:.4f}",
                "boundary_iou":   f"{b_iou:.4f}" if not np.isnan(b_iou) else "",
            }

            if cx_512 is not None:
                cx_1024, cy_1024 = _centroid_512_to_1024(
                    cx_512, cy_512, crop_config, orig_w=orig_w, orig_h=orig_h,
                    image_size=image_size,
                )
                # Scale factor for semi-axes (crop is square so act_w == act_h)
                if crop_config is not None:
                    _x1   = max(0, crop_config['crop_center_x'] - crop_config['crop_width'] // 2)
                    _actw = min(orig_w, _x1 + crop_config['crop_width']) - _x1
                    _scale = _actw / image_size
                else:
                    _scale = orig_w / image_size
                # Abweichung nur INTERN fuer die Summary (nicht ins per-Frame-CSV):
                # GT = Holland cage_outer aus der .mat, Join per frame_nr.
                dev_px = float(np.sqrt((cx_1024 - gt_cxs[i])**2 +
                                       (cy_1024 - gt_cys[i])**2))
                dev_px_list.append(dev_px)
                row["x_center"]  = f"{cx_1024:.4f}"
                row["y_center"]  = f"{cy_1024:.4f}"
                row["a"]         = f"{a_512 * _scale:.4f}"
                row["b"]         = f"{b_512 * _scale:.4f}"
                row["angle_deg"] = f"{angle_deg:.4f}"

            per_frame_rows.append(row)

    # ── per-Frame CSV: frame_nr, x_center, y_center, a, b, angle_deg, inference_ms ──
    if out_csv is not None:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        _cols = ["frame_nr", "x_center", "y_center", "a", "b", "angle_deg",
                 "inference_ms", "boundary_iou"]
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(_cols)
            for row in per_frame_rows:
                w.writerow([row.get(c, "") for c in _cols])
        print(f"  Per-Frame CSV: {out_csv}")

    # ── Aggregation ─────────────────────────────────────────────────────────
    seg = aggregate_metrics(all_metrics)
    dev_arr = np.array(dev_px_list) if dev_px_list else np.array([float("nan")])
    dev_mean_px = float(np.mean(dev_arr))
    dev_std_px  = float(np.std(dev_arr))
    dev_mean_mm = dev_mean_px * pixel_to_mm if not np.isnan(pixel_to_mm) else float("nan")
    dev_std_mm  = dev_std_px  * pixel_to_mm if not np.isnan(pixel_to_mm) else float("nan")

    infer_ms_mean = float(np.mean(infer_ms_list)) if infer_ms_list else float("nan")
    n_eval = len(per_frame_rows)
    single_contour_pct = (n_single_contour / n_eval * 100.0) if n_eval else float("nan")

    result = {
        "recording": recording_dir.name,
        "n_frames":  len(per_frame_rows),
        **seg,
        "centroid_dev_mean_px": dev_mean_px,
        "centroid_dev_std_px":  dev_std_px,
        "centroid_dev_mean_mm": dev_mean_mm,
        "centroid_dev_std_mm":  dev_std_mm,
        "inference_ms_mean":    infer_ms_mean,
        "pixel_to_mm":          pixel_to_mm,
        "single_contour_pct":   single_contour_pct,
    }

    _print_results_cross_domain(result)

    if summary_csv is not None:
        append_summary_row({**result, "run_index": run_index, "eval_split": eval_split}, summary_csv)

    return result


def _print_results_cross_domain(r: dict):
    """Druckt Cross-Domain-Evaluationsergebnisse formatiert (siehe evaluate_recording_cross_domain())."""
    sep = "=" * 57
    print(f"\n  {sep}")
    print(f"  EVAL: {r['recording']}  [{r['n_frames']} Frames]")
    print(f"  {'-'*57}")
    print(f"  Mask-Metriken (512-Space):")
    print(f"    Acc={r['accuracy']:.4f}  Prec={r['precision']:.4f}  "
          f"Rec={r['recall']:.4f}  F1={r['f1']:.4f}  IoU={r['iou']:.4f}")
    print(f"  Centroid-Abweichung (vs Holland cage_outer, 1024-Space):")
    print(f"    {r['centroid_dev_mean_px']:.3f} +/- {r['centroid_dev_std_px']:.3f} px")
    if not np.isnan(r.get('centroid_dev_mean_mm', float('nan'))):
        print(f"    {r['centroid_dev_mean_mm']:.4f} +/- {r['centroid_dev_std_mm']:.4f} mm  "
              f"(px->mm: {r['pixel_to_mm']:.6f})")
    if not np.isnan(r.get('inference_ms_mean', float('nan'))):
        print(f"  K2 Laufzeit: {r['inference_ms_mean']:.2f} ms/Bild")
    print(f"  {sep}")