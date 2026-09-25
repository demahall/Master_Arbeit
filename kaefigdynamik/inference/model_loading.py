"""Checkpoint-Lader für SAM-UNet: APMT-Teacher oder Supervised (T-APMT-13).

Extrahiert aus mittelpunkt_csv.py (Repo-Umbau U3, unveraendert) - der
einzige Konsument von Checkpoint-Dateien im Inferenz-Pfad, sowohl fuer
scripts/train/evaluate.py als auch fuer kaefigdynamik.inference.predict.run_inference().

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

from pathlib import Path

import torch

from kaefigdynamik.model.sam_unet import SAMUNet


def _load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple:
    """
    Laedt SAMUNet aus einem Checkpoint – unabhaengig davon ob es ein
    APMT-Checkpoint (Teacher) oder ein supervised-Checkpoint ist.

    APMT-Checkpoint (Schluessel 'teacher_state_dict' vorhanden):
        Laedt Teacher-Gewichte.  Modell-Hyperparameter (n_classes,
        base_channels, use_sam) werden aus dem gespeicherten Config-Dict
        wiederhergestellt - die Architektur ist damit unabhaengig von
        aktuellen TrainConfig()-Defaults reproduzierbar.

    Supervised-Checkpoint (kein 'teacher_state_dict'):
        Laedt 'model'-Gewichte (bisheriges Format) oder
        'student_state_dict' als Fallback.  Hyperparameter kommen
        AUSSCHLIESSLICH aus training.TrainConfig() Defaults, NICHT aus dem
        Checkpoint selbst (supervised-Checkpoints speichern keine
        Architektur-Config). Aendert sich einer dieser Defaults
        (n_classes/base_channels) kuenftig, werden bestehende Supervised-
        Checkpoints damit UNLADBAR - model.load_state_dict() bricht mit
        einem Size-Mismatch-Fehler ab (strict=True per Default), nicht mit
        einer verstaendlichen Fehlermeldung. Bei Aenderungen an
        TrainConfig() also pruefen, ob alte Supervised-Checkpoints noch
        geladen werden muessen.

    Gibt (model, info_str) zurueck.  model ist bereits .eval() und auf device.
    """
    ckpt = torch.load(str(checkpoint_path), map_location=device,
                      weights_only=False)

    if 'teacher_state_dict' in ckpt:
        # ── APMT-Checkpoint: Teacher-Gewichte laden ───────────────────────
        saved_cfg     = ckpt.get('config', {})
        n_classes     = int(saved_cfg.get('n_classes',     2))
        base_channels = int(saved_cfg.get('base_channels', 16))
        use_sam       = bool(saved_cfg.get('use_sam',      True))

        model = SAMUNet(
            in_channels = 3,
            n_classes   = n_classes,
            base        = base_channels,
            use_sam     = use_sam,
        ).to(device)
        model.load_state_dict(ckpt['teacher_state_dict'])

        epoch = ckpt.get('epoch', '?')
        iou   = ckpt.get('best_teacher_iou', float('nan'))
        info  = (f"APMT Teacher  Epoche={epoch}  "
                 f"best_teacher_iou={iou:.4f}  use_sam={use_sam}")
    else:
        # ── Supervised-Checkpoint: bisheriges Format ──────────────────────
        from kaefigdynamik.training.training import TrainConfig as SupervisedTrainConfig
        cfg = SupervisedTrainConfig()

        model = SAMUNet(
            in_channels = cfg.in_channels,
            n_classes   = cfg.n_classes,
            base        = cfg.base_channels,
        ).to(device)

        state_key = 'model' if 'model' in ckpt else 'student_state_dict'
        model.load_state_dict(ckpt[state_key])

        epoch    = ckpt.get('epoch', '?')
        val_loss = ckpt.get('val_loss', float('nan'))
        info     = f"Supervised    Epoche={epoch}  val_loss={val_loss:.4f}"

    model.eval()
    return model, info
