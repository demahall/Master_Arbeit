"""
evaluate.py – Evaluation Pipeline (Phase 4)
============================================

Metriken nach Yang et al. (2026), Table 3:
    Accuracy, Precision, Recall, F1-Score, IoU

Zusätzlich für diese Arbeit (Anforderung F3):
    Centroid Deviation [mm] gegenüber Holland-Benchmark
    Zielwert: ≤ 0.02 ± 0.01 mm

Verwendung:
    # Nach dem Training
    from evaluate import evaluate_model
    results = evaluate_model(
        model      = trained_model,
        test_loader= test_dl,
        device     = device,
        pixel_to_mm= 0.02,   # Kalibrierungsfaktor [mm/px]
    )
     # Für Validierung.py – CSV exportieren
    from evaluate import export_test_centroids_csv
    export_test_centroids_csv(model, test_dl, device,
                              checkpoint_dir=Path("checkpoints/run_01"))

"""

import re
import time
import csv
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from pathlib import Path
from dataclasses import dataclass

from centroid import extract_centroid_from_mask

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
    """Pixel-level TP/FP/FN/TN für einen Batch."""
    pred = pred_binary.float()
    tgt  = target.float()
    return BatchMetrics(
        tp=(pred * tgt).sum().item(),
        fp=(pred * (1 - tgt)).sum().item(),
        fn=((1 - pred) * tgt).sum().item(),
        tn=((1 - pred) * (1 - tgt)).sum().item(),
    )


def aggregate_metrics(metrics_list: list[BatchMetrics]) -> dict:
    """
    Aggregiert Batch-Metriken zur Gesamtevaluation.
    Berechnung über akkumulierte TP/FP/FN/TN (micro-average).
    Entspricht Yang et al. Table 3.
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
    """
    Misst mittlere Inferenzzeit [ms/Bild] bei Batch=1.
    Referenz Yang et al. Table 5: 9.27 ms auf RTX 4060.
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

def _parse_frame_nr(image_id: str) -> int:
    """
    Extrahiert frame_nr aus image_id wie 'frame_0001.tif' → 1.
    Fallback: -1 wenn kein Zahlenmuster gefunden.
    """
    m = re.search(r'(\d+)', image_id)
    return int(m.group(1)) if m else -1


# ===========================================================================
# CSV-EXPORT: Mittelpunkte des Testsets (für validierung.py)
# ===========================================================================

@torch.no_grad()
def export_test_centroids_csv(
        model: nn.Module,
        test_loader: DataLoader,
        device: torch.device,
        checkpoint_dir: Path,
        threshold: float = 0.5,
        filename: str = "yang_centroids_test.csv",
) -> Path:
    """
    Exportiert Käfig-Mittelpunkte des Testsets als CSV.

    Für jedes Testbild wird gemessen:
        1. Modell-Inferenz (Forward Pass)             → pred_binary
        2. Kreisfit auf die Segmentierungsmaske        → (cx, cy)
        3. Gesamtzeit Schritt 1+2                      → inferenz_zeit_ms

    Die Gesamtzeit entspricht dem, was in der Praxis pro Bild anfällt:
    Vorverarbeitung (Resize, Normalisierung) ist im DataLoader und
    wird nicht mitgezählt, da sie für alle Methoden gleich ist.

    CSV-Spalten (kompatibel mit Ouellet-CSV in validierung.py):
        filename        : image_id (z.B. 'frame_0001.tif')
        frame_nr        : Framenummer als Integer (aus Dateinamen)
        x_center        : Vorhergesagter Mittelpunkt x [Netzwerk-px, 0–512]
        y_center        : Vorhergesagter Mittelpunkt y [Netzwerk-px, 0–512]
        inferenz_zeit_ms: Inferenz + Kreisfit [ms]

    Eingang
    -------
    model          : trainiertes SAMUNet (bereits auf device)
    test_loader    : DataLoader des Testsets (shuffle=False, kein Augmentation)
    device         : torch.device
    checkpoint_dir : Zielordner (CSV wird dort abgelegt)
    threshold      : Binärisierungsschwelle für Cage-Wahrscheinlichkeit
    filename       : Ausgabedateiname

    Rückgabe
    --------
    Path zur gespeicherten CSV-Datei
    """
    model.eval()
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    csv_path = checkpoint_dir / filename

    n_batches = len(test_loader)
    print(f"\n{'─' * 55}")
    print(f"  CSV-Export: Yang-Mittelpunkte (Testset)")
    print(f"  Batches:   {n_batches}")
    print(f"  Schwelle:  {threshold}")
    print(f"  Ziel:      {csv_path}")
    print(f"{'─' * 55}")

    rows_written = 0
    rows_skipped = 0  # Bilder ohne gültigen Mittelpunkt (Maske leer)

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'frame_nr', 'x_center', 'y_center', 'inferenz_zeit_ms'])

        for batch_idx, batch in enumerate(test_loader):
            images = batch['image'].to(device)  # [B, 3, 512, 512]
            meta_list = batch['meta']  # dict of lists nach DataLoader-Collation
            image_ids = meta_list['image_id']  # list[str], Länge B

            B = images.shape[0]

            # ── Inferenz: gesamter Batch auf einmal (GPU-Effizienz) ──────────
            # Timing pro Bild: Batch-Zeit / B
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t_infer_start = time.perf_counter()

            pred = model(images)  # [B, 2, 512, 512] Sigmoid
            cage_prob = pred[:, 1, :, :]  # [B, 512, 512]
            pred_bin = (cage_prob > threshold).cpu().numpy().astype(np.uint8)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t_infer_end = time.perf_counter()

            infer_ms_per_image = (t_infer_end - t_infer_start) * 1000.0 / B

            # ── Pro Bild: Kreisfit + Zeitmessung ────────────────────────────
            for b in range(B):
                image_id = image_ids[b]
                frame_nr = _parse_frame_nr(image_id)

                t_centroid_start = time.perf_counter()
                cx, cy = extract_centroid_from_mask(pred_bin[b])
                t_centroid_end = time.perf_counter()

                centroid_ms = (t_centroid_end - t_centroid_start) * 1000.0
                total_ms_per_image = infer_ms_per_image + centroid_ms

                if cx is None:
                    # Modell hat keinen Käfig segmentiert → kein gültiger Mittelpunkt
                    rows_skipped += 1
                    print(f"  [WARN] Frame {image_id}: kein Mittelpunkt (leere Maske)")
                    writer.writerow([image_id, frame_nr, '', '', f"{total_ms_per_image:.4f}"])
                    continue

                writer.writerow([
                    image_id,
                    frame_nr,
                    f"{cx:.4f}",
                    f"{cy:.4f}",
                    f"{total_ms_per_image:.4f}",
                ])
                rows_written += 1

            # Fortschritt
            if (batch_idx + 1) % max(1, n_batches // 10) == 0 or batch_idx == n_batches - 1:
                print(f"  [{batch_idx + 1:4d}/{n_batches}] "
                      f"geschrieben: {rows_written}, übersprungen: {rows_skipped}")

    print(f"\n  Fertig: {rows_written} Zeilen exportiert"
          f"{f', {rows_skipped} ohne Mittelpunkt' if rows_skipped else ''}.")
    print(f"  CSV gespeichert: {csv_path}\n")
    return csv_path


# ===========================================================================
# HAUPT-EVALUATION
# ===========================================================================

@torch.no_grad()
def evaluate_model(
    model:       nn.Module,
    test_loader: DataLoader,
    device:      torch.device,
    pixel_to_mm: float = None,   # Kalibrierungsfaktor [mm/px], None = nur Pixel
    threshold:   float = 0.5,    # Schwellwert für Binärisierung der Cage-Wahrsch.
) -> dict:
    """
    Vollständige Evaluation auf dem Test-Set.

    Metriken:
        Accuracy, Precision, Recall, F1, IoU   (Yang et al. Table 3)
        Centroid Deviation [px] und [mm]        (Anforderung F3)
        Inferenzzeit [ms/Bild]                  (Yang et al. Table 5)

    Eingang
    -------
    model        : trainiertes SAMUNet
    test_loader  : DataLoader (keine Augmentation)
    device       : torch.device
    pixel_to_mm  : Kalibrierungsfaktor. None → Deviation nur in Pixel
    threshold    : Binärisierungsschwelle (Standard 0.5)

    Rückgabe
    --------
    dict mit allen Metriken
    """
    model.eval()

    all_metrics      = []
    centroid_devs_px = []   # Centroid Deviation in Pixeln (Netzwerkauflösung)

    print(f"\n{'─'*55}")
    print(f"  Evaluation auf Test-Set ({len(test_loader)} Batches)")
    print(f"  Schwellwert: {threshold}")
    print(f"{'─'*55}")

    for batch in test_loader:
        images    = batch['image'].to(device)     # [B, 3, 512, 512]
        masks     = batch['mask'].to(device)      # [B, 512, 512]
        centroids = batch['centroid']             # [B, 2] Holland GT (auf CPU lassen)

        pred = model(images)                      # [B, 2, 512, 512] Sigmoid
        cage_prob   = pred[:, 1, :, :]            # [B, 512, 512]
        pred_binary = (cage_prob > threshold).long()

        # Segmentierungs-Metriken
        bm = compute_batch_metrics(pred_binary, masks)
        all_metrics.append(bm)

        # Centroid Deviation (importiert aus centroid.py)
        from centroid import extract_centroid_from_mask
        for b in range(images.shape[0]):
            mask_np = pred_binary[b].cpu().numpy().astype(np.uint8)
            pred_cx, pred_cy = extract_centroid_from_mask(mask_np)
            gt_cx, gt_cy = centroids[b, 0].item(), centroids[b, 1].item()

            if pred_cx is not None and gt_cx > 0:
                dev_px = np.sqrt((pred_cx - gt_cx)**2 + (pred_cy - gt_cy)**2)
                centroid_devs_px.append(dev_px)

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
    """Druckt Evaluationsergebnisse formatiert."""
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
    """Speichert Evaluationsergebnisse als CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'value'])
        for k, v in results.items():
            writer.writerow([k, f"{v:.6f}" if isinstance(v, float) else v])
    print(f"  Ergebnisse gespeichert: {path}")