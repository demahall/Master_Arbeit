#!/usr/bin/env python3
"""
analyze_apmt_supervised_metrik.py — Supervised vs. APMT Segmentierungsmetrik-Vergleich

Vergleicht einen Supervised-Checkpoint und einen APMT-Checkpoint (gleicher
init_seed, z.B. run1_seed1) auf denselben Target-Val-Frames
(select_target_split(), DD#54) — IoU, Accuracy, Precision, Recall, F1
nebeneinander.

Kein Leckage-Risiko: der Supervised-Checkpoint sieht Target nie im Training
(DD#38); fuer den APMT-Checkpoint sind das exakt die 30 Val-Frames, die auch
beim Training zur Best-Model-Selection genutzt wurden (DD#51, Teacher-IoU).

Reine Analyse/Diagnostik – kein Unit-Test, keine Assertions. Nicht Teil von
`python -m pytest Yang_Algorithmus/tests/`.

Aufruf aus Projektwurzel (almahalli_thesis/):
  python -m Yang_Algorithmus.tools.analyze_apmt_supervised_metrik \
      --supervised_checkpoint Yang_Algorithmus/experiments/sam_unet_supervised/run1_seed1/checkpoints/best_model.pt \
      --apmt_checkpoint Yang_Algorithmus/experiments/sam_unet_apmt_yang_repro/A_nach_B/run1_seed1/checkpoints/best_model.pt \
      --target B
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

try:
    from Yang_Algorithmus.pipeline.dataset import CageBearingDataset
    from Yang_Algorithmus.pipeline.training_apmt import select_target_split
    from Yang_Algorithmus.pipeline.evaluate import evaluate_model
    from Yang_Algorithmus.tools.crop_selector import load_crop_for_recording
    from Yang_Algorithmus.tools.mittelpunkt_csv import _load_model_from_checkpoint
    from paths import letter_to_path, get_output_dir
except ImportError:
    _root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(_root))
    from Yang_Algorithmus.pipeline.dataset import CageBearingDataset
    from Yang_Algorithmus.pipeline.training_apmt import select_target_split
    from Yang_Algorithmus.pipeline.evaluate import evaluate_model
    from Yang_Algorithmus.tools.crop_selector import load_crop_for_recording
    from Yang_Algorithmus.tools.mittelpunkt_csv import _load_model_from_checkpoint
    from paths import letter_to_path, get_output_dir


def build_target_val_subset(
    target_dir: Path,
    frame_selection_seed: int,
    train_count: int,
    val_count: int,
) -> Subset:
    """Baut das Target-Val-Subset — identisch zu build_target_val_loader() (DD#51)."""
    out_dir = get_output_dir('yang', target_dir)
    crop_config, crop_source = load_crop_for_recording(target_dir, out_dir)
    print(f"[INFO] Crop-Config Quelle: {crop_source}")

    ds = CageBearingDataset(tif_dir=target_dir, image_size=512,
                            augment=False, crop_config=crop_config)
    print(f"[INFO] Target-Dataset: {len(ds)} valide Frames ({target_dir.name})")

    _, val_idx, _ = select_target_split(
        len(ds), train_count=train_count, val_count=val_count,
        seed=frame_selection_seed,
    )
    print(f"[INFO] Val-Split: {len(val_idx)} Frames (frame_selection_seed={frame_selection_seed})")
    return Subset(ds, val_idx)


def print_comparison(name_a: str, r_a: dict, name_b: str, r_b: dict) -> None:
    print(f"\n{'='*70}")
    print(f"  VERGLEICH: {name_a}  vs.  {name_b}  (identischer Target-Val-Split)")
    print(f"{'='*70}")
    print(f"  {'Metrik':<12} {name_a:>15} {name_b:>15} {'Delta':>10}")
    print(f"  {'-'*12} {'-'*15} {'-'*15} {'-'*10}")
    for key, label in [('iou', 'IoU'), ('accuracy', 'Accuracy'),
                        ('precision', 'Precision'), ('recall', 'Recall'),
                        ('f1', 'F1')]:
        va, vb = r_a[key], r_b[key]
        print(f"  {label:<12} {va:>15.4f} {vb:>15.4f} {vb - va:>+10.4f}")
    print(f"{'='*70}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Supervised vs. APMT Segmentierungsmetrik-Vergleich (gleicher Target-Val-Split)",
    )
    parser.add_argument('--supervised_checkpoint', type=Path, required=True)
    parser.add_argument('--apmt_checkpoint', type=Path, required=True)
    parser.add_argument('--target', type=str, default='B',
                        help="Buchstaben-Kürzel der Target-Aufnahme (paths.RECORDINGS)")
    parser.add_argument('--frame_selection_seed', type=int, default=42,
                        help="TrainConfig-Default (DD#54)")
    parser.add_argument('--train_count', type=int, default=1000, help="DD#51")
    parser.add_argument('--val_count', type=int, default=30, help="DD#53")
    parser.add_argument('--batch_size', type=int, default=4)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Device: {device}")

    target_dir = letter_to_path(args.target)
    val_sub = build_target_val_subset(
        target_dir, args.frame_selection_seed, args.train_count, args.val_count,
    )
    val_loader = DataLoader(val_sub, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=(device.type == 'cuda'))

    print(f"\n[INFO] Lade Supervised-Checkpoint: {args.supervised_checkpoint}")
    model_sup, info_sup = _load_model_from_checkpoint(args.supervised_checkpoint, device)
    print(f"[INFO] {info_sup}")

    print(f"\n[INFO] Lade APMT-Checkpoint: {args.apmt_checkpoint}")
    model_apmt, info_apmt = _load_model_from_checkpoint(args.apmt_checkpoint, device)
    print(f"[INFO] {info_apmt}")

    print(f"\n[INFO] Evaluiere Supervised auf {len(val_sub)} Target-Val-Frames...")
    r_sup = evaluate_model(model_sup, val_loader, device)

    print(f"\n[INFO] Evaluiere APMT (Teacher) auf {len(val_sub)} Target-Val-Frames...")
    r_apmt = evaluate_model(model_apmt, val_loader, device)

    print_comparison('Supervised', r_sup, 'APMT', r_apmt)


if __name__ == '__main__':
    main()
