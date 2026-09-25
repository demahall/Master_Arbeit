"""Gemeinsame Utilities für supervised + APMT Training.

Extrahiert aus training.py. Wird von training.py (supervised) und
training_apmt.py (WSMT/APMT) importiert, um Code-Duplizierung zu vermeiden.

Enthält:
    compute_seg_loss  – L_seg = L_BCE + L_Dice (Gl. 8, ohne pos_weight)
    cosine_lr         – LR-Schedule (Gl. 11)
    save_checkpoint   – Flexibles Checkpoint-Speichern (dict of tensors)
    load_checkpoint   – Checkpoint laden → raw dict
    make_writer       – TensorBoard SummaryWriter erstellen
    write_run_config  – config.json im Run-Ordner schreiben
    check_config_compat – Architektur-Kompatibilität Checkpoint vs. aktuelle Config

Author: Danil Almahalli
Date: September 2026
"""

import dataclasses
import json
import math
import torch
from pathlib import Path
from typing import Optional
from torch.utils.tensorboard import SummaryWriter


# ===========================================================================
# LOSS FUNKTION (Gleichung 8)
# ===========================================================================

def compute_seg_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """L_seg = L_BCE + L_Dice – Gleichung (8), ohne pos_weight.

    Käfig-Kanal ist Index 1. BCE und Dice werden nur auf diesem Kanal berechnet,
    identisch zu Yang et al. Gl. (8).

    Parameters
    ----------
    pred : torch.Tensor, shape (B, 2, H, W)
        Sigmoid-Ausgabe des Modells (Werte in [0, 1]).
    target : torch.Tensor, shape (B, H, W)
        int64-Maske {0=Hintergrund, 1=Käfig}.

    Returns
    -------
    total_loss : torch.Tensor
    l_bce : torch.Tensor
    l_dice : torch.Tensor
        Alle drei als Skalar-Tensoren.
    """
    eps = 1e-7
    cage_pred = pred[:, 1, :, :]          # [B, H, W]  Käfig-Wahrscheinlichkeit
    cage_gt   = target.float()            # [B, H, W]  float32 {0.0, 1.0}

    # Binary Cross-Entropy (pos_weight = 1, symmetrisch)
    p = cage_pred.clamp(eps, 1.0 - eps)
    l_bce = -(cage_gt * torch.log(p) + (1.0 - cage_gt) * torch.log(1.0 - p)).mean()

    # Soft Dice Loss
    inter  = (p * cage_gt).sum(dim=(-2, -1))               # [B]
    union  = p.sum(dim=(-2, -1)) + cage_gt.sum(dim=(-2, -1))  # [B]
    l_dice = (1.0 - (2.0 * inter + eps) / (union + eps)).mean()

    return l_bce + l_dice, l_bce, l_dice


# ===========================================================================
# LR-SCHEDULE (Gleichung 11)
# ===========================================================================

def cosine_lr(initial_lr: float, current_epoch: int, total_epochs: int) -> float:
    """Cosine Annealing – Gleichung (11): lr(k) = lr_initial · cos(7πk / 16K).

    Hinweis: training.py verwendet LambdaLR, das den Multiplikator benötigt:
        lr_lambda = lambda k: cosine_lr(1.0, k, total_epochs)

    Parameters
    ----------
    initial_lr : float
        Startwert (Yang et al.: 0.05).
    current_epoch : int
        Aktuelle Epoche k (0-basiert).
    total_epochs : int
        Gesamtzahl Epochen K.

    Returns
    -------
    lr : float
    """
    return initial_lr * math.cos(7.0 * math.pi * current_epoch / (16.0 * total_epochs))


# ===========================================================================
# CHECKPOINT I/O
# ===========================================================================

def save_checkpoint(path: str | Path, **components) -> None:
    """Speichert beliebige Checkpoint-Komponenten als dict.

    Verwendung (supervised):
        save_checkpoint(path,
            epoch=epoch, val_loss=val_loss,
            model=model.state_dict(), optimizer=optimizer.state_dict())

    Verwendung (APMT):
        save_checkpoint(path,
            student_state_dict=..., teacher_state_dict=...,
            optimizer_state_dict=..., threshold_state=...,
            iteration=..., epoch=..., best_teacher_iou=..., config=...)

    Parameters
    ----------
    path : str or Path
        Zielpfad der Checkpoint-Datei.
    **components
        Beliebige Checkpoint-Komponenten; müssen torch.save-serialisierbar
        sein.
    """
    torch.save(components, Path(path))


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = torch.device('cpu'),
) -> dict:
    """Lädt Checkpoint und gibt raw dict zurück. Caller lädt state_dicts selbst.

    Verwendung (supervised):
        ckpt = load_checkpoint(path, device=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch']

    Verwendung (APMT):
        ckpt = load_checkpoint(path, device=device)
        student.load_state_dict(ckpt['student_state_dict'])
        teacher.load_state_dict(ckpt['teacher_state_dict'])

    Parameters
    ----------
    path : str or Path
        Pfad zur Checkpoint-Datei.
    device : torch.device or str, optional
        Zielgerät für torch.load (Default 'cpu').

    Returns
    -------
    checkpoint : dict
        Rohes, ungeladenes Checkpoint-dict.
    """
    return torch.load(Path(path), map_location=device, weights_only=False)


# ===========================================================================
# RUN-CONFIG
# ===========================================================================

def write_run_config(
    cfg,
    mode: str,
    extra: Optional[dict] = None,
    run_dir: Optional[str | Path] = None,
) -> Path:
    """Schreibt eine menschenlesbare config.json in den Run-Ordner.

    Problem: Config steckte bisher nur in .pt-Checkpoints (torch.load nötig,
    langsam); supervised-Checkpoints hatten gar keine Config. Kein schneller
    Überblick über einen Run ohne PyTorch-Import möglich.

    Serialisiert alle Felder der TrainConfig-Instanz (dataclasses.asdict –
    funktioniert für die supervised TrainConfig aus pipeline/training.py
    UND die APMT/WSMT-TrainConfig aus config.py). Path-Werte werden als
    String serialisiert (json.dump default=str).

    Parameters
    ----------
    cfg : TrainConfig
        Instanz (supervised ODER APMT/WSMT-Variante).
    mode : str
        'supervised' | 'wsmt' | 'apmt' – wird immer gesetzt/überschrieben, da
        die supervised-TrainConfig kein eigenes mode-Feld besitzt.
    extra : dict or None, optional
        Zusätzliche Felder, die nicht Teil der TrainConfig-Dataclass sind
        (z.B. source_recording für supervised, wo es kein Dataclass-Feld ist).
    run_dir : str or Path or None, optional
        Ziel-Ordner (Default: cfg.checkpoint_dir.parent – der Run-Ordner
        run<k>_seed<s>/, in dem checkpoints/ und runs/ liegen). Wird erzeugt,
        falls er noch nicht existiert.

    Returns
    -------
    out_path : Path
        Pfad zur geschriebenen config.json.
    """
    if run_dir is None:
        run_dir = Path(cfg.checkpoint_dir).parent
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    data = dataclasses.asdict(cfg)
    data['mode'] = mode
    if extra:
        data.update(extra)

    out_path = run_dir / 'config.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    return out_path


# ===========================================================================
# TENSORBOARD
# ===========================================================================

def make_writer(log_dir: str | Path) -> SummaryWriter:
    """Erstellt einen TensorBoard SummaryWriter für log_dir.

    Parameters
    ----------
    log_dir : str or Path

    Returns
    -------
    writer : SummaryWriter
    """
    return SummaryWriter(log_dir=str(log_dir))


# ===========================================================================
# CONFIG-KOMPATIBILITÄTSPRÜFUNG
# ===========================================================================

def check_config_compat(saved: dict, current) -> list:
    """Prüft architektonische Konsistenz zwischen gespeichertem und aktuellem Config.

    Geprüfte Felder (kritisch – Shape-Fehler beim Laden möglich):
        n_classes, base_channels, use_sam

    Nicht-kritische Felder (lr, epochs, patience, ...) werden ignoriert,
    da sie den Checkpoint nicht inkompatibel machen.

    Parameters
    ----------
    saved : dict
        Config-Dict aus dem Checkpoint (ckpt['config']).
    current : TrainConfig or duck-typing-kompatibel
        Aktuell instanziiertes Config-Objekt.

    Returns
    -------
    warnings : list of str
        Leere Liste wenn kompatibel, sonst Warnungs-Strings.
    """
    CRITICAL = ('n_classes', 'base_channels', 'use_sam')
    warnings_out = []
    for key in CRITICAL:
        saved_val   = saved.get(key)
        current_val = getattr(current, key, None)
        if saved_val is not None and saved_val != current_val:
            warnings_out.append(
                f"Config-Mismatch [{key}]: "
                f"Checkpoint={saved_val!r}, aktuell={current_val!r} "
                f"(kann Shape-Fehler verursachen)"
            )
    return warnings_out
