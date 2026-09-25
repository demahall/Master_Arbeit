"""train.py – Trainiert SAM-UNet auf einem materialisierten Mixed-Split.

Dünner Wrapper um APMTTrainer.train()/training.train() (--method apmt/sup),
vormals die Subkommandos "train"/"train-supervised" in run_mixed_apmt.py.
--init_seed variiert pro Lauf/Modus (Gewichts-Init + Batch-Shuffle) - der
Split selbst (scripts/train/make_split.py) bleibt für alle Kombinationen
gleich.

Pipeline step 5/8 (--method apmt) bzw. 6/8 (--method sup).

Verwendung
----------
    # APMT-Training, mehrfach mit unterschiedlichem --init_seed/--run_index:
    python -m scripts.train.train --method apmt --split_dir <dir> --init_seed 1 --run_index 1 --epochs 600 --skip-crop-confirm

    # Supervised-Training (Ablation-Baseline), analog mit denselben Seeds:
    python -m scripts.train.train --method sup --split_dir <dir> --init_seed 1 --run_index 1 --epochs 600 --skip-crop-confirm

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Non-interaktive/umgeleitete Läufe erben unter Windows sonst cp1252 statt
# UTF-8 - dieselbe Absicherung wie frühere run.py/run_mixed_apmt.py.
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')


def _require_manifest(split_dir: Path) -> None:
    manifest = split_dir / 'split_manifest.csv'
    if not manifest.exists():
        print(f"FEHLER: {manifest} nicht gefunden.")
        print(f"Zuerst materialisieren: python -m scripts.train.make_split --split_dir {split_dir}")
        sys.exit(1)


def cmd_train_apmt(args) -> None:
    """APMT-Training: APMTTrainer.train(split_dir=...) auf einem bereits
    materialisierten --split_dir.

    Parameters
    ----------
    args : argparse.Namespace
        --split_dir, --init_seed, --run_index, --epochs, --n_iter,
        --batch_size, --num_workers, --patience, --min_delta, --use_sam,
        --experiment_tag, --resume, --skip-crop-confirm.
    """
    import torch
    from kaefigdynamik.config import TrainConfig
    from kaefigdynamik.training.training_apmt import APMTTrainer
    from kaefigdynamik.training.training_utils import write_run_config
    from kaefigdynamik.data.crop import load_crop_for_recording, confirm_crop
    from kaefigdynamik.data.dataset import MaterializedSplitDataset
    import kaefigdynamik.paths as paths

    split_dir = args.split_dir
    _require_manifest(split_dir)

    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"  Geraet: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("  Geraet: CPU")

    # n_iter automatisch aus der tatsaechlichen Source-Groesse ableiten (sofern
    # nicht explizit gesetzt), damit "1 Epoch ~= 1 Pass" auch bei einer von der
    # alten Yang-Reproduktion abweichenden Source-Groesse sinngemaess erhalten
    # bleibt - kein hartkodierter Default aus config.py (der war fuer 900/60
    # Source-Frames kalibriert, nicht fuer den Mixed-Split-Umfang).
    n_iter = args.n_iter
    if n_iter is None:
        n_source = len(list((split_dir / 'source').glob('*.tif')))
        n_iter = max(1, n_source // args.batch_size)
        print(f"  n_iter automatisch abgeleitet: {n_source} Source-Frames / "
              f"batch_size={args.batch_size} = {n_iter}")

    experiment_name = f"sam_unet_apmt_mixed{f'_{args.experiment_tag}' if args.experiment_tag else ''}"

    cfg = TrainConfig(
        mode='apmt',
        use_sam=args.use_sam,
        use_adaptive_threshold=True,
        use_kl_rectification=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        n_iter=n_iter,
        patience=args.patience,
        min_delta=args.min_delta,
        init_seed=args.init_seed,
        run_index=args.run_index,
        experiment_name=experiment_name,
        target_recording='mixed_ansatz',   # kein Einzel-Target im Split-Kontrakt
        eval_mode='qualitative',           # quantitative Auswertung laeuft separat ueber scripts/train/evaluate.py
    )

    # ── Crop-Konfiguration: globaler Default (Mixed mischt Frames aus 9
    # Ordnern in einem Batch - EIN gemeinsamer Crop, keine Per-Ordner-Auswahl
    # moeglich). load_crop_for_recording() braucht formal einen recording_dir,
    # loest aber (ohne Override) auf denselben globalen Default auf,
    # unabhaengig davon welcher der validen Ordner uebergeben wird.
    any_frames_dir, _ = paths.get_aufnahme('A')
    out_dir_yang = paths.get_output_dir('yang', any_frames_dir)
    crop_config, crop_source = load_crop_for_recording(any_frames_dir, out_dir_yang)
    print(f"  Crop (Quelle={crop_source}): {crop_config}")
    if crop_config is not None and not args.skip_crop_confirm:
        sample_ds = MaterializedSplitDataset(split_dir / 'source', image_size=512)
        if len(sample_ds.samples) > 0:
            confirm_crop(sample_ds.samples[0]['tif_path'], crop_config)

    write_run_config(cfg, mode='apmt', extra={'split_dir': str(split_dir)})
    print(f"  config.json geschrieben nach: {cfg.checkpoint_dir.parent / 'config.json'}")

    print(f"\n{'=' * 55}")
    print("  Mixed-Ansatz APMT Training")
    print(f"  Split:      {split_dir}")
    print(f"  init_seed={cfg.init_seed}  run_index={cfg.run_index}  "
          f"epochs={cfg.epochs}  n_iter={cfg.n_iter}  batch_size={cfg.batch_size}")
    print(f"  patience={cfg.patience}  min_delta={cfg.min_delta}  "
          f"(Early Stopping auf Target-Val Teacher-IoU)")
    print(f"  checkpoint_dir: {cfg.checkpoint_dir}")
    print(f"{'=' * 55}")

    trainer = APMTTrainer(cfg, device)
    trainer.train(split_dir=split_dir, resume_from=args.resume, crop_config=crop_config)


def cmd_train_supervised(args) -> None:
    """Supervised-Training auf demselben Split (Ablation-Baseline zu APMT).

    training.train(split_dir=...) - source/ als Training, val/ zur
    Checkpoint-Selektion via Val-IoU (Ablation-Fairness zu APMT). Nutzt
    training.py's TrainConfig (deutlich schlankere Parameter-Menge als
    APMT: kein n_iter/use_sam/target_recording).

    Parameters
    ----------
    args : argparse.Namespace
        --split_dir, --init_seed, --run_index, --epochs, --batch_size,
        --num_workers, --patience, --min_delta, --experiment_tag, --resume,
        --skip-crop-confirm.
    """
    import torch
    from kaefigdynamik.training.training import TrainConfig, train as supervised_train
    from kaefigdynamik.training.training_utils import write_run_config
    from kaefigdynamik.data.crop import load_crop_for_recording, confirm_crop
    from kaefigdynamik.data.dataset import MaterializedSplitDataset
    import kaefigdynamik.paths as paths

    split_dir = args.split_dir
    _require_manifest(split_dir)

    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"  Geraet: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("  Geraet: CPU")

    experiment_name = f"sam_unet_supervised_mixed{f'_{args.experiment_tag}' if args.experiment_tag else ''}"

    # training.TrainConfig ist deutlich schlanker als die APMT-Variante -
    # kein n_iter/use_sam/target_recording/eval_mode (die APMT-spezifisch sind).
    cfg = TrainConfig(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        patience=args.patience,
        min_delta=args.min_delta,
        init_seed=args.init_seed,
        run_index=args.run_index,
        experiment_name=experiment_name,
    )

    # Crop-Konfiguration: identische Logik zu cmd_train_apmt (globaler Default) -
    # Mixed mischt Frames aus mehreren Ordnern in einem Batch.
    any_frames_dir, _ = paths.get_aufnahme('A')
    out_dir_yang = paths.get_output_dir('yang', any_frames_dir)
    crop_config, crop_source = load_crop_for_recording(any_frames_dir, out_dir_yang)
    print(f"  Crop (Quelle={crop_source}): {crop_config}")
    if crop_config is not None and not args.skip_crop_confirm:
        sample_ds = MaterializedSplitDataset(split_dir / 'source', image_size=512)
        if len(sample_ds.samples) > 0:
            confirm_crop(sample_ds.samples[0]['tif_path'], crop_config)

    write_run_config(cfg, mode='supervised', extra={'split_dir': str(split_dir)})
    print(f"  config.json geschrieben nach: {cfg.checkpoint_dir.parent / 'config.json'}")

    print(f"\n{'=' * 55}")
    print("  Mixed-Ansatz Supervised Training")
    print(f"  Split:      {split_dir}")
    print(f"  init_seed={cfg.init_seed}  run_index={cfg.run_index}  "
          f"epochs={cfg.epochs}  batch_size={cfg.batch_size}")
    print(f"  patience={cfg.patience}  min_delta={cfg.min_delta}  "
          f"(Early Stopping auf Val-IoU)")
    print(f"  checkpoint_dir: {cfg.checkpoint_dir}")
    print(f"{'=' * 55}")

    supervised_train(split_dir=split_dir, cfg=cfg, device=device,
                      resume_from=args.resume, crop_config=crop_config)


def build_parser() -> argparse.ArgumentParser:
    """Baut den CLI-Parser mit --method sup|apmt und den gemeinsamen Trainings-Optionen."""
    parser = argparse.ArgumentParser(
        description="Trainiert SAM-UNet auf einem materialisierten Mixed-Split "
                    "(supervised oder APMT)."
    )
    parser.add_argument('--method', choices=['sup', 'apmt'], required=True,
                         help="'apmt' (Mean-Teacher-Domain-Adaptation) oder "
                              "'sup' (supervised Ablation-Baseline)")
    parser.add_argument('--split_dir', required=True, type=Path,
                         help="Materialisierter Split-Ordner (scripts/train/make_split.py)")
    parser.add_argument('--init_seed', type=int, required=True,
                         help="Gewichts-Init + Batch-Shuffle-Seed (variiert pro Lauf)")
    parser.add_argument('--run_index', type=int, required=True,
                         help="Lauf-Nummer (kodiert im Checkpoint-Pfad)")
    parser.add_argument('--epochs', type=int, default=600)
    parser.add_argument('--n_iter', type=int, default=None,
                         help="[nur --method apmt] Iterationen pro Epoche "
                              "(Standard: automatisch aus Source-Groesse abgeleitet)")
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--patience', type=int, default=30,
                         help='Early Stopping: Epochen ohne Val-IoU-Verbesserung > min_delta, '
                              'bevor abgebrochen wird (Default: 30; TrainConfig-eigener '
                              'Default waere 500, faktisch deaktiviert).')
    parser.add_argument('--min_delta', type=float, default=1e-4,
                         help='Early Stopping: minimale Val-IoU-Verbesserung, die als '
                              '"Fortschritt" zaehlt (Default: 1e-4).')
    parser.add_argument('--use_sam', action=argparse.BooleanOptionalAction, default=True,
                         help="[nur --method apmt] SAM-UNet (Spatial Attention Module) "
                              "vs. plain U-Net-Ablation")
    parser.add_argument('--experiment_tag', type=str, default=None)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--skip-crop-confirm', dest='skip_crop_confirm', action='store_true')
    return parser


def main(args_list: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(args_list)
    if args.method == 'apmt':
        cmd_train_apmt(args)
    else:
        cmd_train_supervised(args)


if __name__ == '__main__':
    main()
