"""
run.py – Komplette Pipeline (Windows-kompatibel)
===========================================================

Startet Training + Evaluation für eine Aufnahme.
Muss auf Windows IMMER über dieses Skript gestartet werden
(nicht direkt train.py), da PyTorch DataLoader mit num_workers > 0
auf Windows den  if __name__ == '__main__': Guard benötigt.

Verwendung – supervised (bisheriger Modus):
    python -m Yang_Algorithmus.run --source_recording GMNL_127N_6-5k_noAir_001_OK --epochs 600

Verwendung – APMT/WSMT (T-APMT-11):
    python run.py --mode apmt
                  --source_recording FAG_M_7.5krpm_203NPL_stable_noAir_001
                  --target_recording FAG_M_7.5krpm_203NPL_rattling_noAir_001
                  [--epochs 80] [--n_iter 225]
                  [--target_eval_mat "D:\\...\\evalParam.mat"]
                  [--no-use_sam]
                  [--resume checkpoints/checkpoint_epoch_0030.pt]

    --epochs/--n_iter ohne Angabe -> TrainConfig-Default (80/225, 1:1 Yang bei
    n_labeled_train=900, batch_size=4: n_iter=900/4=225, epochs=18000/225=80).

Routing:
    --mode supervised  →  training.py  (SAM-UNet Baseline, wie bisher)
    --mode wsmt        →  training_apmt.py  APMTTrainer (keine KL/Threshold)
    --mode apmt        →  training_apmt.py  APMTTrainer (vollständiger Algorithm 1)
"""

import argparse
import sys
from pathlib import Path

import torch
from paths import (BASE_TIF_DIR, MASK_DIR, SOURCE_RECORDING,
                   get_output_dir, find_mat_file)
from Yang_Algorithmus.tools.crop_selector import confirm_crop, load_crop_for_recording


# ===========================================================================
# ARGUMENT PARSER
# ===========================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='SAM-UNet Training + Evaluation (supervised / WSMT / APMT)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Modus ────────────────────────────────────────────────────────────────
    parser.add_argument(
        '--mode',
        choices=['supervised', 'wsmt', 'apmt'],
        default='supervised',
        help='Trainings-Modus: supervised | wsmt | apmt  (default: supervised)',
    )

    # ── Pfade ────────────────────────────────────────────────────────────────
    parser.add_argument(
        '--source_recording',
        type=str,
        default=None,
        help='Ordnername der gelabelten Source-Aufnahme relativ zu BASE_TIF_DIR '
             '(z.B. GMNL_127N_6-5k_noAir_001_OK).',
    )
    parser.add_argument(
        '--target_recording',
        type=str,
        default=None,
        help='Ordnername der ungelabelten Target-Aufnahme relativ zu BASE_TIF_DIR. '
             'Pflicht für --mode wsmt/apmt.',
    )
    parser.add_argument(
        '--target_eval_mat',
        type=str,
        default=None,
        help='Pfad zur .mat-Datei der Target-Aufnahme für quantitative Auswertung '
             '(optional; ohne → nur qualitative Auswertung möglich).',
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Checkpoint-Pfad zum Fortsetzen des Trainings (optional). '
             'Unterstützt sowohl APMT- als auch supervised-Checkpoints.',
    )

    # ── Modell ───────────────────────────────────────────────────────────────
    parser.add_argument(
        '--use_sam',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='SAM-Attention-Gates aktivieren (default: --use_sam). '
             '--no-use_sam → plain U-Net Ablation-Baseline.',
    )

    # ── Training allgemein ───────────────────────────────────────────────────
    parser.add_argument('--epochs',      type=int,   default=None,
                        help='Epochen. Default: None -> TrainConfig-eigener Default '
                             '(supervised: 200; apmt/wsmt: 80, 1:1 Yang bei n_labeled=900, batch=4).')
    parser.add_argument('--batch_size',  type=int,   default=4,
                        help='RTX 3060: 4-8, Mac: 2')
    parser.add_argument('--num_workers', type=int,   default=4,
                        help='Windows/Linux: 4, Mac: 0')
    parser.add_argument('--pixel_to_mm', type=float, default=None,
                        help='Kalibrierungsfaktor [mm/px] (nur supervised eval)')

    # ── Reproduzierbarkeit (DD#3, B3) ───────────────────────────────────────
    parser.add_argument('--init_seed',  type=int, default=1,
                        help='Gewichts-Init + Batch-Shuffle Seed; variiert pro Lauf (1/2/3)')
    parser.add_argument('--run_index',  type=int, default=1,
                        help='Lauf-Nummer; bestimmt experiments/-Unterordner (run<k>_seed<s>)')

    # ── APMT-Hyperparameter ──────────────────────────────────────────────────
    parser.add_argument('--n_iter',      type=int,   default=None,
                        help='Iterationen pro Epoche (APMT, Yang N_iter). Default: None -> '
                             'TrainConfig-eigener Default 225 (= n_labeled_train/batch_size, '
                             '1 Epoch = 1 exakter Pass, 1:1 Yang).')
    parser.add_argument('--sigma_noise', type=float, default=0.05,
                        help='Gauss-Rauschen Std für Strong-Augmentation')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Pseudo-Label Softmax-Temperatur')
    parser.add_argument('--alpha_ema',   type=float, default=0.999,
                        help='EMA-Decay Teacher (Algorithm 1 Line 26)')

    # ── Sonstige ─────────────────────────────────────────────────────────────
    parser.add_argument(
        '--skip-crop-confirm',
        action='store_true',
        help='Crop-Bestätigung überspringen (für Batch-Jobs)',
    )

    return parser


# ===========================================================================
# T-APMT-12: PRE-TRAINING VALIDATION
# ===========================================================================

def validate_apmt_preconditions(source_dir: Path, target_dir: Path, cfg,
                                 mask_root: Path = None) -> str:
    """
    Prueft vor GPU-Allokation ob alle Voraussetzungen fuer APMT/WSMT erfuellt sind.

    Gibt eval_mode ('quantitative' | 'qualitative') zurueck UND setzt cfg.eval_mode.
    Bricht mit SystemExit ab wenn source .mat fehlt (kein GPU-Speicher allokiert).

    Parameters
    ----------
    source_dir  : TIF-Ordner der gelabelten Aufnahme
    target_dir  : TIF-Ordner der ungelabelten Aufnahme
    cfg         : TrainConfig-Instanz (eval_mode wird in-place gesetzt)
    mask_root   : Wurzel fuer Masken-Check (Default: MASK_DIR aus paths.py)
    """
    if mask_root is None:
        mask_root = Path(MASK_DIR)

    print("\n  [T-APMT-12] Voraussetzungen pruefen ...")

    # ── 1. Source .mat ────────────────────────────────────────────────────────
    source_mat = find_mat_file(source_dir)
    if source_mat is None:
        print(f"\n  FEHLER: Keine .mat-Datei in {source_dir / 'Evaluation' / 'Data'}")
        print(f"  Holland-Grundwahrheit wird fuer die Masken-Erzeugung benoetigt.")
        print(f"  Bitte evalParam.mat in den Unterordner Evaluation/Data/ legen.")
        raise SystemExit(1)
    print(f"  [OK]   Source .mat: {source_mat.name}")

    # ── 2. Source-Masken ──────────────────────────────────────────────────────
    mask_dir = mask_root / source_dir.name / 'masks'
    masks_exist = mask_dir.exists() and any(mask_dir.glob('*.png'))
    if not masks_exist:
        print(f"  [WARN] Keine Masken in {mask_dir}")
        print(f"         Masken erzeugen: python Yang_Algorithmus/mask_generator.py")
        print(f"         Training kann erst nach Masken-Erzeugung starten.")
    else:
        n_masks = sum(1 for _ in mask_dir.glob('*.png'))
        print(f"  [OK]   Source-Masken: {n_masks} PNG(s) in {mask_dir.name}/")

    # ── 3. Target .mat (optional) ─────────────────────────────────────────────
    target_mat = find_mat_file(target_dir)
    if target_mat is not None:
        eval_mode = "quantitative"
        print(f"  [OK]   Target .mat gefunden ({target_mat.name}) "
              f"-> quantitative Auswertung aktiviert (K1/K3-Vergleich moeglich)")
    else:
        eval_mode = "qualitative"
        print(f"  [WARN] Keine Target .mat in "
              f"{target_dir / 'Evaluation' / 'Data'}")
        print(f"         Nur qualitative Auswertung (visuelle Inspektion) moeglich.")

    cfg.eval_mode = eval_mode
    print(f"  eval_mode = {eval_mode!r}\n")
    return eval_mode


# ===========================================================================
# SUPERVISED MODUS (training.py)
# ===========================================================================

def run_supervised(args, device, crop_config):
    """Supervised SAM-UNet Baseline (bisheriger Haupt-Modus)."""
    from Yang_Algorithmus.pipeline.training import TrainConfig, train
    from Yang_Algorithmus.pipeline.evaluate import evaluate_model, save_results_csv

    if not args.source_recording:
        print("FEHLER: --source_recording muss angegeben werden.")
        sys.exit(1)
    source_dir = Path(BASE_TIF_DIR) / args.source_recording

    cfg_kwargs = dict(
        batch_size     = args.batch_size,
        num_workers    = args.num_workers,
        init_seed      = args.init_seed,
        run_index      = args.run_index,
    )
    if args.epochs is not None:
        cfg_kwargs['epochs'] = args.epochs
    cfg = TrainConfig(**cfg_kwargs)

    print(f"\n{'='*55}")
    print(f"  Phase 3: Training (supervised)")
    print(f"  init_seed={cfg.init_seed}  split_seed={cfg.split_seed}  run_index={cfg.run_index}")
    print(f"  checkpoint_dir: {cfg.checkpoint_dir}")
    print(f"{'='*55}")
    model = train(
        tif_dir     = source_dir,
        cfg         = cfg,
        device      = device,
        resume_from = args.resume,
        crop_config = crop_config,
    )

    print(f"\n{'='*55}")
    print(f"  Phase 4+5: Evaluation")
    print(f"{'='*55}")

    from Yang_Algorithmus.pipeline.dataset import get_dataloaders
    _, _, test_dl = get_dataloaders(
        tif_dir     = source_dir,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
        crop_config = crop_config,
    )

    results = evaluate_model(
        model       = model,
        test_loader = test_dl,
        device      = device,
        pixel_to_mm = args.pixel_to_mm,
    )

    out_path = cfg.checkpoint_dir / 'eval_results.csv'
    save_results_csv(results, out_path)

    # ── CSV-Export: Mittelpunkte (Test-Split) nach Training ───────────────
    from Yang_Algorithmus.tools.mittelpunkt_csv import main as csv_main
    checkpoint = cfg.checkpoint_dir / 'best_model.pt'
    if checkpoint.exists():
        print(f"\n  CSV-Export: Mittelpunkte (Test-Split) ...")
        csv_main([
            '--checkpoint',     str(checkpoint),
            '--recording',      args.source_recording,
            '--method',         'sup',
            '--run_index',      str(args.run_index),
            '--eval_frame_set', '@test_split',
            '--skip-crop-confirm',
        ])


# ===========================================================================
# APMT / WSMT MODUS (training_apmt.py)
# ===========================================================================

def run_apmt(args, device, crop_config):
    """APMT oder WSMT Training via APMTTrainer."""
    from Yang_Algorithmus.config import TrainConfig
    from Yang_Algorithmus.pipeline.training_apmt import APMTTrainer

    if not args.source_recording:
        print("FEHLER: --source_recording muss angegeben werden.")
        sys.exit(1)
    source_dir = Path(BASE_TIF_DIR) / args.source_recording

    if args.target_recording is None:
        print(f"FEHLER: --mode {args.mode} erfordert --target_recording.")
        sys.exit(1)

    target_dir = Path(BASE_TIF_DIR) / args.target_recording

    # ── Config ───────────────────────────────────────────────────────────────
    apmt_flags = {
        'wsmt': dict(use_adaptive_threshold=False, use_kl_rectification=False),
        'apmt': dict(use_adaptive_threshold=True,  use_kl_rectification=True),
    }[args.mode]

    arch = 'sam_unet' if args.use_sam else 'unet'
    experiment_name = f"{arch}_{args.mode}"   # e.g. "sam_unet_apmt", "unet_wsmt"

    cfg_kwargs = dict(
        mode                = args.mode,
        use_sam             = args.use_sam,
        batch_size          = args.batch_size,
        num_workers         = args.num_workers,
        sigma_noise         = args.sigma_noise,
        temperature         = args.temperature,
        alpha_ema           = args.alpha_ema,
        source_recording    = args.source_recording or str(source_dir),
        target_recording    = args.target_recording,
        target_eval_mat     = args.target_eval_mat,
        init_seed           = args.init_seed,
        run_index           = args.run_index,
        experiment_name     = experiment_name,
        **apmt_flags,
    )
    if args.epochs is not None:
        cfg_kwargs['epochs'] = args.epochs
    if args.n_iter is not None:
        cfg_kwargs['n_iter'] = args.n_iter
    cfg = TrainConfig(**cfg_kwargs)

    # T-APMT-12: Voraussetzungen pruefen VOR GPU-Allokation
    validate_apmt_preconditions(source_dir, target_dir, cfg)

    print(f"\n{'='*55}")
    print(f"  APMT Training  (Modus: {args.mode})")
    print(f"  Source: {source_dir}")
    print(f"  Target: {target_dir}")
    print(f"  use_sam={cfg.use_sam}  epochs={cfg.epochs}  n_iter={cfg.n_iter}")
    print(f"{'='*55}")

    trainer = APMTTrainer(cfg, device)
    trainer.train(
        source_tif_dir = source_dir,
        target_tif_dir = target_dir,
        resume_from    = args.resume,
        crop_config    = crop_config,
    )


# ===========================================================================
# MAIN
# ===========================================================================

def main(args_list=None):
    parser = build_parser()
    args   = parser.parse_args(args_list)

    # ── Crop-Konfiguration (gemeinsam für alle Modi) ──────────────────────
    source_dir = Path(BASE_TIF_DIR) / args.source_recording if args.source_recording else None
    if source_dir is not None:
        output_dir = get_output_dir('yang', source_dir)
        crop_config, crop_source = load_crop_for_recording(source_dir, output_dir)

        if crop_config is not None:
            label = {'override': 'Override', 'default': 'Global Default',
                     'legacy': 'Legacy'}.get(crop_source, crop_source)
            print(f"  Crop: {label}  "
                  f"cx={crop_config['crop_center_x']} cy={crop_config['crop_center_y']}  "
                  f"{crop_config['crop_width']}x{crop_config['crop_height']} px")
            if not args.skip_crop_confirm:
                ok = confirm_crop(source_dir, crop_config)
                if not ok:
                    print("\n  Crop nicht bestaetigt. Abbruch.")
                    print("  Crop neu definieren: python Yang_Algorithmus/crop_selector.py")
                    sys.exit(0)
        else:
            print("  [INFO] Keine crop_config.json – Vollbild-Resize wird verwendet.")
    else:
        crop_config = None

    # ── Gerät ─────────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        args.num_workers = 0
        print("  Geraet: Apple MPS (num_workers=0)")
    else:
        device = torch.device('cpu')
        print("  Geraet: CPU")

    # ── Routing ───────────────────────────────────────────────────────────
    if args.mode == 'supervised':
        run_supervised(args, device, crop_config)
    else:
        run_apmt(args, device, crop_config)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        # CLI-Nutzung (z.B. python -m Yang_Algorithmus.run --mode apmt ...):
        # sys.argv hat Vorrang, main() parst es via argparse-Default (args_list=None).
        main()
    else:
        # Kein CLI-Arg übergeben → Fallback auf hartkodierten B3-Batch-Lauf.
        # B3: 3 Läufe from scratch. init_seed variiert (1/2/3), run_index = Laufnummer.
        # split_seed=42 ist in TrainConfig fest verdrahtet → identisches Testset.
        # DD#7: --resume WEGLASSEN beim Erststart. Nur bei Unterbrechung auf denselben
        #        Lauf-Ordner zeigen: experiments/sam_unet_supervised/run<k>_seed<s>/
        RUN_INDEX = 1      # ← für Lauf 2: 2, für Lauf 3: 3
        INIT_SEED = 1       # ← für Lauf 2: 2, für Lauf 3: 3
        main([
            '--source_recording', SOURCE_RECORDING,
            '--epochs',           '600',
            '--batch_size',       '4',
            '--num_workers',      '4',
            '--init_seed',        str(INIT_SEED),
            '--run_index',        str(RUN_INDEX),
            '--skip-crop-confirm',
            # Nur bei Fortsetzung nach Unterbrechung einkommentieren:
            #'--resume', f'Yang_Algorithmus/experiments/sam_unet_supervised/run{RUN_INDEX}_seed{INIT_SEED}/checkpoints/checkpoint_epoch_0120.pt',
        ])
