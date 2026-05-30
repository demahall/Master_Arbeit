"""
run.py – Komplette Pipeline (Windows-kompatibel)
===========================================================

Startet Training + Evaluation für eine Aufnahme.
Muss auf Windows IMMER über dieses Skript gestartet werden
(nicht direkt train.py), da PyTorch DataLoader mit num_workers > 0
auf Windows den  if __name__ == '__main__': Guard benötigt.

Verwendung (Windows CMD / PowerShell):
    python run_pipeline.py --tif_dir "D:\\Daten\\aufnahme_01" --epochs 200

Verwendung (Mac / Linux Terminal):
    python run_pipeline.py --tif_dir /Daten/aufnahme_01 --epochs 200
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from training import TrainConfig, train
from evaluate import evaluate_model, save_results_csv

from paths import CHECK_POINT_PATH, get_recording_dir


def main(args_list=None):
    parser = argparse.ArgumentParser(description='SAM-UNet Training + Evaluation')
    parser.add_argument('--tif_dir',     type=str, required=True,
                        help='Pfad zum TIF-Bildordner der Aufnahme')
    parser.add_argument('--epochs',      type=int, default=200)
    parser.add_argument('--batch_size',  type=int, default=4,
                        help='RTX 3060: 4-8, Mac: 2')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Windows/Linux: 4, Mac: 0')
    parser.add_argument('--pixel_to_mm',type=float, default=None,
                        help='Kalibrierungsfaktor [mm/px] (optional)')
    parser.add_argument('--resume',      type=str, default=None,
                        help='Checkpoint zum Fortsetzen (optional)')

    args = parser.parse_args(args_list)

    # Gerät
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        args.num_workers = 0
    else:
        device = torch.device('cpu')

    # Konfiguration
    cfg = TrainConfig(
        epochs      = args.epochs,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
    )

    # ── Training ──────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  Phase 3: Training")
    print(f"{'='*55}")
    model = train(
        tif_dir     = args.tif_dir,
        cfg         = cfg,
        device      = device,
        resume_from = args.resume,
    )

    # ── Evaluation ────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  Phase 4+5: Evaluation")
    print(f"{'='*55}")

    from Yang_Algorithmus.dataset import get_dataloaders
    _, _, test_dl = get_dataloaders(
        tif_dir     = args.tif_dir,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
    )

    results = evaluate_model(
        model       = model,
        test_loader = test_dl,
        device      = device,
        pixel_to_mm = args.pixel_to_mm,
    )

    # Ergebnisse speichern
    out_path = cfg.checkpoint_dir / 'eval_results.csv'
    save_results_csv(results, out_path)


if __name__ == '__main__':
    main([
        '--tif_dir',     str(get_recording_dir()),
        '--epochs',      '600',
        '--batch_size',  '4',
        '--num_workers', '4',
        '--resume',      str(CHECK_POINT_PATH),
    ])