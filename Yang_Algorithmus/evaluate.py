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
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from pathlib import Path
from dataclasses import dataclass
import csv
import time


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