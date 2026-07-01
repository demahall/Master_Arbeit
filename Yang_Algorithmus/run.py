"""
run.py – Komplette Pipeline (Windows-kompatibel)
===========================================================

Startet Training + Evaluation für eine Aufnahme.
Muss auf Windows IMMER über dieses Skript gestartet werden
(nicht direkt train.py), da PyTorch DataLoader mit num_workers > 0
auf Windows den  if __name__ == '__main__': Guard benötigt.

Verwendung – supervised (bisheriger Modus):
    python run.py --tif_dir "D:\\Daten\\aufnahme_01" --epochs 600

Verwendung – APMT/WSMT (T-APMT-11):
    python run.py --mode apmt
                  --source_recording FAG_M_7.5krpm_203NPL_stable_noAir_001
                  --target_recording FAG_M_7.5krpm_203NPL_rattling_noAir_001
                  --epochs 100 --n_iter 50
                  [--target_eval_mat "D:\\...\\evalParam.mat"]
                  [--no-use_sam]
                  [--resume checkpoints/checkpoint_epoch_0030.pt]

Routing:
    --mode supervised  →  training.py  (SAM-UNet Baseline, wie bisher)
    --mode wsmt        →  training_apmt.py  APMTTrainer (keine KL/Threshold)
    --mode apmt        →  training_apmt.py  APMTTrainer (vollständiger Algorithm 1)
"""

import argparse
import sys
from pathlib import Path

import torch
from paths import (BASE_TIF_DIR, CHECK_POINT_PATH, MASK_DIR,
                   get_recording_dir, get_output_dir, find_mat_file)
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
        '--tif_dir',
        type=str,
        default=None,
        help='Absoluter Pfad zum TIF-Bildordner der Aufnahme (supervised, '
             'oder als Source-Pfad für APMT wenn --source_recording fehlt)',
    )
    parser.add_argument(
        '--source_recording',
        type=str,
        default=None,
        help='Ordnername der gelabelten Source-Aufnahme relativ zu BASE_TIF_DIR '
             '(z.B. FAG_M_7.5krpm_203NPL_stable_noAir_001). '
             'Überschreibt --tif_dir wenn beide angegeben.',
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
    parser.add_argument('--epochs',      type=int,   default=200)
    parser.add_argument('--batch_size',  type=int,   default=4,
                        help='RTX 3060: 4-8, Mac: 2')
    parser.add_argument('--num_workers', type=int,   default=4,
                        help='Windows/Linux: 4, Mac: 0')
    parser.add_argument('--pixel_to_mm', type=float, default=None,
                        help='Kalibrierungsfaktor [mm/px] (nur supervised eval)')

    # ── APMT-Hyperparameter ──────────────────────────────────────────────────
    parser.add_argument('--n_iter',      type=int,   default=100,
                        help='Iterationen pro Epoche (APMT, Yang N_iter)')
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
# PFAD-AUFLÖSUNG
# ===========================================================================

def resolve_source_dir(args) -> Path:
    """
    Bestimmt den TIF-Quellordner der gelabelten Aufnahme.

    Priorität:
        1. --source_recording <name>  → BASE_TIF_DIR / <name>
        2. --tif_dir <absoluter Pfad> → wird direkt verwendet
        3. Weder noch                 → None (Aufrufer muss behandeln)
    """
    if args.source_recording:
        return Path(BASE_TIF_DIR) / args.source_recording
    if args.tif_dir:
        return Path(args.tif_dir)
    return None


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

    source_dir = resolve_source_dir(args)
    if source_dir is None:
        print("FEHLER: --tif_dir oder --source_recording muss angegeben werden.")
        sys.exit(1)

    cfg = TrainConfig(
        epochs      = args.epochs,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
    )

    print(f"\n{'='*55}")
    print(f"  Phase 3: Training (supervised)")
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


# ===========================================================================
# APMT / WSMT MODUS (training_apmt.py)
# ===========================================================================

def run_apmt(args, device, crop_config):
    """APMT oder WSMT Training via APMTTrainer."""
    from Yang_Algorithmus.config import TrainConfig
    from Yang_Algorithmus.pipeline.training_apmt import APMTTrainer

    source_dir = resolve_source_dir(args)
    if source_dir is None:
        print("FEHLER: --tif_dir oder --source_recording muss angegeben werden.")
        sys.exit(1)

    if args.target_recording is None:
        print(f"FEHLER: --mode {args.mode} erfordert --target_recording.")
        sys.exit(1)

    target_dir = Path(BASE_TIF_DIR) / args.target_recording

    # ── Config ───────────────────────────────────────────────────────────────
    apmt_flags = {
        'wsmt': dict(use_adaptive_threshold=False, use_kl_rectification=False),
        'apmt': dict(use_adaptive_threshold=True,  use_kl_rectification=True),
    }[args.mode]

    cfg = TrainConfig(
        mode                = args.mode,
        use_sam             = args.use_sam,
        epochs              = args.epochs,
        batch_size          = args.batch_size,
        num_workers         = args.num_workers,
        n_iter              = args.n_iter,
        sigma_noise         = args.sigma_noise,
        temperature         = args.temperature,
        alpha_ema           = args.alpha_ema,
        source_recording    = args.source_recording or str(source_dir),
        target_recording    = args.target_recording,
        target_eval_mat     = args.target_eval_mat,
        **apmt_flags,
    )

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
    source_dir = resolve_source_dir(args)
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
    main([
        '--tif_dir',     str(get_recording_dir()),
        '--epochs',      '600',
        '--batch_size',  '4',
        '--num_workers', '4',
        '--resume',      str(CHECK_POINT_PATH),
        # Fuer APMT ergaenzen:
        # '--mode',           'apmt',
        # '--source_recording', 'FAG_M_7.5krpm_203NPL_stable_noAir_001',
        # '--target_recording', 'FAG_M_7.5krpm_203NPL_rattling_noAir_001',
        # '--n_iter',         '50',
    ])
