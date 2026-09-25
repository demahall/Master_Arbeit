"""Mixed-Ansatz Trainings-Launcher für den materialisierten Split-Kontrakt.

CLI mit drei Subkommandos (materialize/train/train-supervised), die auf dem
von datensplit.py materialisierten Split (--split_dir) arbeiten.

Subkommandos
------------
materialize
    Erzeugt den Mixed-Split EINMALIG (datensplit.split_mixed() +
    materialize()) unter --split_dir. frame_selection_seed bleibt FIX
    (Default 42) - identischer Split für alle Trainings-Seeds/Modi, die
    anschließend darauf trainieren.

    Pipeline step 4/8.

train
    APMT-Training: APMTTrainer.train(split_dir=...) auf einem bereits
    materialisierten --split_dir.

    Pipeline step 5/8.

train-supervised
    Supervised-Training: training.train(split_dir=...) auf DEMSELBEN Split -
    source/ als Training, val/ zur Checkpoint-Selektion via Val-IoU
    (Ablation-Fairness zu APMT). Nutzt training.py's TrainConfig (deutlich
    schlankere Parameter-Menge als APMT: kein n_iter/use_sam/target_recording).

    Pipeline step 6/8.

--init_seed variiert pro Lauf/Modus (Gewichts-Init + Batch-Shuffle) - der
Split selbst bleibt für alle Kombinationen gleich.

Usage
-----
    # Einmalig: Split materialisieren
    python run_mixed_apmt.py materialize --split_dir D:/Masterthesis/Output_Data/Yang_Algorithmus/Mixed_Ansatz/split_seed42

    # APMT-Training, mehrfach mit unterschiedlichem --init_seed/--run_index:
    python run_mixed_apmt.py train --split_dir D:/Masterthesis/Output_Data/Yang_Algorithmus/Mixed_Ansatz/split_seed42 --init_seed 1 --run_index 1 --epochs 600 --skip-crop-confirm
    python run_mixed_apmt.py train --split_dir D:/Masterthesis/Output_Data/Yang_Algorithmus/Mixed_Ansatz/split_seed42 --init_seed 2 --run_index 2 --epochs 600 --skip-crop-confirm

    # Supervised-Training (Ablation-Baseline), analog mit denselben Seeds:
    python run_mixed_apmt.py train-supervised --split_dir D:/Masterthesis/Output_Data/Yang_Algorithmus/Mixed_Ansatz/split_seed42 --init_seed 1 --run_index 1 --epochs 600 --skip-crop-confirm
    python run_mixed_apmt.py train-supervised --split_dir D:/Masterthesis/Output_Data/Yang_Algorithmus/Mixed_Ansatz/split_seed42 --init_seed 2 --run_index 2 --epochs 600 --skip-crop-confirm

Author: Danil Almahalli
Date: September 2026
"""
import argparse
import sys
from pathlib import Path

# Non-interaktive/umgeleitete Laeufe erben unter Windows sonst cp1252 statt
# UTF-8 - dieselbe Absicherung wie run.py.
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')


def cmd_materialize(args) -> None:
    """Subcommand 'materialize': erzeugt den Mixed-Split einmalig auf Platte.

    Ruft datensplit.split_mixed() (Frame-Auswahl) und datensplit.materialize()
    (Kopieren nach --split_dir) auf und druckt eine Zusammenfassung der
    Rollen-Verteilung (source/target/val/test).

    Parameters
    ----------
    args : argparse.Namespace
        --split_dir, --frame_selection_seed.
    """
    import kaefigdynamik.data.split as ds

    split_dir = Path(args.split_dir)
    print(f"Mixed-Split (frame_selection_seed={args.frame_selection_seed}) wird berechnet ...")
    entries = ds.split_mixed(seed=args.frame_selection_seed)
    manifest = ds.materialize(entries, split_dir)
    print(f"\nMaterialisiert: {manifest}")
    print(f"  source/: {sum(1 for e in entries if e.rolle == 'source')} Frames")
    print(f"  target/: {sum(1 for e in entries if e.rolle == 'target')} Frames")
    print(f"  val/:    {sum(1 for e in entries if e.rolle == 'val')} Frames")
    print(f"  test:    {sum(1 for e in entries if e.rolle == 'test')} Frames (Manifest-Referenz, nicht kopiert)")


def cmd_train(args) -> None:
    """Subcommand 'train': APMT-Training auf einem materialisierten Split.

    Baut TrainConfig, löst die globale Crop-Konfiguration auf, bestätigt sie
    optional interaktiv und startet APMTTrainer.train(split_dir=...).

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

    split_dir = Path(args.split_dir)
    manifest = split_dir / 'split_manifest.csv'
    if not manifest.exists():
        print(f"FEHLER: {manifest} nicht gefunden.")
        print(f"Zuerst materialisieren: python run_mixed_apmt.py materialize --split_dir {split_dir}")
        sys.exit(1)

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
        eval_mode='qualitative',           # quantitative Auswertung laeuft separat ueber run_apmt_eval.py
    )

    # ── Crop-Konfiguration: globaler Default (Mixed mischt Frames aus 9
    # Ordnern in einem Batch - EIN gemeinsamer Crop, keine Per-Ordner-Auswahl
    # moeglich). load_crop_for_recording() braucht formal einen recording_dir,
    # loest aber (ohne Override) auf denselben globalen Default auf,
    # unabhaengig davon welcher der 9 validen Ordner uebergeben wird.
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

    print(f"\n{'='*55}")
    print(f"  Mixed-Ansatz APMT Training")
    print(f"  Split:      {split_dir}")
    print(f"  init_seed={cfg.init_seed}  run_index={cfg.run_index}  "
          f"epochs={cfg.epochs}  n_iter={cfg.n_iter}  batch_size={cfg.batch_size}")
    print(f"  patience={cfg.patience}  min_delta={cfg.min_delta}  "
          f"(Early Stopping auf Target-Val Teacher-IoU)")
    print(f"  checkpoint_dir: {cfg.checkpoint_dir}")
    print(f"{'='*55}")

    trainer = APMTTrainer(cfg, device)
    trainer.train(split_dir=split_dir, resume_from=args.resume, crop_config=crop_config)


def cmd_train_supervised(args) -> None:
    """Subcommand 'train-supervised': Supervised-Training auf demselben Split.

    Baut TrainConfig (schlankere supervised-Variante), löst die globale
    Crop-Konfiguration auf, bestätigt sie optional interaktiv und startet
    training.train(split_dir=...) als Ablation-Baseline zu APMT.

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

    split_dir = Path(args.split_dir)
    manifest = split_dir / 'split_manifest.csv'
    if not manifest.exists():
        print(f"FEHLER: {manifest} nicht gefunden.")
        print(f"Zuerst materialisieren: python run_mixed_apmt.py materialize --split_dir {split_dir}")
        sys.exit(1)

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

    # Crop-Konfiguration: identische Logik zu cmd_train (globaler Default) -
    # Mixed mischt Frames aus 9 Ordnern in einem Batch.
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

    print(f"\n{'='*55}")
    print(f"  Mixed-Ansatz Supervised Training")
    print(f"  Split:      {split_dir}")
    print(f"  init_seed={cfg.init_seed}  run_index={cfg.run_index}  "
          f"epochs={cfg.epochs}  batch_size={cfg.batch_size}")
    print(f"  patience={cfg.patience}  min_delta={cfg.min_delta}  "
          f"(Early Stopping auf Val-IoU)")
    print(f"  checkpoint_dir: {cfg.checkpoint_dir}")
    print(f"{'='*55}")

    supervised_train(split_dir=split_dir, cfg=cfg, device=device,
                      resume_from=args.resume, crop_config=crop_config)


def build_parser() -> argparse.ArgumentParser:
    """Baut den CLI-Parser mit den drei Subkommandos materialize/train/train-supervised.

    Returns
    -------
    parser : argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    p_mat = sub.add_parser('materialize', help='Mixed-Split einmalig materialisieren')
    p_mat.add_argument('--split_dir', required=True, type=str)
    p_mat.add_argument('--frame_selection_seed', type=int, default=42)
    p_mat.set_defaults(func=cmd_materialize)

    p_train = sub.add_parser('train', help='APMT-Training auf einem materialisierten Split')
    p_train.add_argument('--split_dir', required=True, type=str)
    p_train.add_argument('--init_seed', type=int, required=True)
    p_train.add_argument('--run_index', type=int, required=True)
    p_train.add_argument('--epochs', type=int, default=600)
    p_train.add_argument('--n_iter', type=int, default=None)
    p_train.add_argument('--batch_size', type=int, default=2)
    p_train.add_argument('--num_workers', type=int, default=4)
    p_train.add_argument('--patience', type=int, default=30,
                          help='Early Stopping: Epochen ohne Val-IoU-Verbesserung > min_delta, '
                               'bevor abgebrochen wird (Default: 30; TrainConfig-eigener '
                               'Default waere 500, faktisch deaktiviert).')
    p_train.add_argument('--min_delta', type=float, default=1e-4,
                          help='Early Stopping: minimale Val-IoU-Verbesserung, die als '
                               '"Fortschritt" zaehlt (Default: 1e-4).')
    p_train.add_argument('--use_sam', action=argparse.BooleanOptionalAction, default=True)
    p_train.add_argument('--experiment_tag', type=str, default=None)
    p_train.add_argument('--resume', type=str, default=None)
    p_train.add_argument('--skip-crop-confirm', dest='skip_crop_confirm', action='store_true')
    p_train.set_defaults(func=cmd_train)

    p_train_sup = sub.add_parser('train-supervised',
                                  help='Supervised-Training auf einem materialisierten Split')
    p_train_sup.add_argument('--split_dir', required=True, type=str)
    p_train_sup.add_argument('--init_seed', type=int, required=True)
    p_train_sup.add_argument('--run_index', type=int, required=True)
    p_train_sup.add_argument('--epochs', type=int, default=600)
    p_train_sup.add_argument('--batch_size', type=int, default=2)
    p_train_sup.add_argument('--num_workers', type=int, default=4)
    p_train_sup.add_argument('--patience', type=int, default=30,
                              help='Early Stopping: Epochen ohne Val-IoU-Verbesserung > min_delta, '
                                   'bevor abgebrochen wird (Default: 30; TrainConfig-eigener '
                                   'Default waere 500, faktisch deaktiviert).')
    p_train_sup.add_argument('--min_delta', type=float, default=1e-4,
                              help='Early Stopping: minimale Val-IoU-Verbesserung, die als '
                                   '"Fortschritt" zaehlt (Default: 1e-4).')
    p_train_sup.add_argument('--experiment_tag', type=str, default=None)
    p_train_sup.add_argument('--resume', type=str, default=None)
    p_train_sup.add_argument('--skip-crop-confirm', dest='skip_crop_confirm', action='store_true')
    p_train_sup.set_defaults(func=cmd_train_supervised)

    return parser


def main(args_list=None) -> None:
    """Parst die CLI-Argumente und ruft das zugehörige Subkommando auf.

    Parameters
    ----------
    args_list : list of str or None, optional
        Argumentliste für Tests; None liest sys.argv.
    """
    parser = build_parser()
    args = parser.parse_args(args_list)
    args.func(args)


if __name__ == '__main__':
    main()
