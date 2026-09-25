"""
train.py – Trainingsloop für SAM-UNet (Phase 3)
================================================

Exakte Implementierung nach Yang et al. (2026), Section 2.3 und Algorithm 1.

Phase 3 implementiert den SAM-UNet-Baseline-Trainingsloop:
    Nur L_seg (Gleichung 8) – ohne Mean-Teacher und Pseudo-Labels.
    Mean-Teacher (L_adapt, Gl. 9–10) kommt in Phase 7 (APMT-SAM-UNet).

Loss-Funktion (Gleichung 8):
    L_seg = L_BCE(ŷ, y) + L_Dice(ŷ, y)

Optimizer (Algorithm 1, Zeile 3):
    SGD, momentum=0.9, weight_decay=1e-4

LR-Scheduler (Gleichung 11):
    lr(k) = lr_initial · cos(7πk / 16K)
    lr_initial = 0.05

Ausgabe:
    checkpoints/best_model.pt
    checkpoints/checkpoint_epoch_N.pt
    runs/  (TensorBoard)
"""

import time
import numpy as np
import torch
import torch.optim as optim
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from kaefigdynamik.model.sam_unet import SAMUNet
from .training_utils import compute_seg_loss, cosine_lr, save_checkpoint, load_checkpoint, make_writer


# ===========================================================================
# KONFIGURATION
# ===========================================================================


@dataclass
class TrainConfig:
    """
    Trainingsparameter nach Yang et al. (2026), Section 2.3.
    Angepasst auf RTX 3060 (12 GB VRAM).
    """
    in_channels:      int            = 3
    n_classes:        int            = 2
    base_channels:    int            = 16
    epochs:           int            = 200        # Yang: 600 auf zwei RTX 3090
    batch_size:       int            = 2          # Yang: 2 auf zwei RTX 3090
    lr_initial:       float          = 0.05      # Yang et al. Section 2.3
    momentum:         float          = 0.9        # Algorithm 1, Zeile 3
    weight_decay:     float          = 1e-4       # Algorithm 1, Zeile 3
    patience:         int            = 500
    min_delta:        float          = 1e-4
    save_every_n:     int            = 10
    num_workers:      int            = 4          # Mac: 0

    # ── Reproduzierbarkeit (DD#3) ────────────
    split_seed:       int            = 42         # Dataset-Split – FIX über alle Läufe
    init_seed:        int            = 1          # Gewichts-Init + Batch-Shuffle – variiert

    # ── Experiment-Pfad (DD#20) ─────────────
    experiment_name:  str            = "sam_unet_supervised"
    run_index:        int            = 1
    checkpoint_dir:   Optional[Path] = field(default=None)
    log_dir:          Optional[Path] = field(default=None)

    def __post_init__(self):
        base = Path(__file__).parent.parent / 'experiments'
        run_name = f"run{self.run_index}_seed{self.init_seed}"
        if self.checkpoint_dir is None:
            self.checkpoint_dir = base / self.experiment_name / run_name / 'checkpoints'
        if self.log_dir is None:
            self.log_dir = base / self.experiment_name / run_name / 'runs'


# ===========================================================================
# EINE EPOCHE TRAINING
# ===========================================================================

def train_one_epoch(model, loader, optimizer, device):
    """Algorithm 1, Zeilen 9–23 (ohne Teacher/Pseudo-Labels)."""
    model.train()
    tot_loss = tot_bce = tot_dice = 0.0
    n = 0
    for batch in loader:
        images = batch['image'].to(device)
        masks  = batch['mask'].to(device)
        optimizer.zero_grad()
        pred = model(images)
        loss, l_bce, l_dice = compute_seg_loss(pred, masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # NEU
        optimizer.step()
        tot_loss += loss.item(); tot_bce += l_bce.item()
        tot_dice += l_dice.item(); n += 1
    n = max(n, 1)
    return {'loss': tot_loss/n, 'bce': tot_bce/n, 'dice': tot_dice/n}


# ===========================================================================
# EINE EPOCHE VALIDIERUNG
# ===========================================================================

@torch.no_grad()
def validate_one_epoch(model, loader, device):
    """Algorithm 1, Zeilen 5–7."""
    from kaefigdynamik.evaluation.metrics import batch_centroid_deviation

    model.eval()
    tot_loss = tot_bce = tot_dice = tot_iou = 0.0
    n = 0
    centroid_devs = []   # T16: Mittelpunktabweichung vs. Holland-Ringmaske
    for batch in loader:
        images = batch['image'].to(device)
        masks  = batch['mask'].to(device)
        pred = model(images)
        loss, l_bce, l_dice = compute_seg_loss(pred, masks)
        tot_loss += loss.item(); tot_bce += l_bce.item()
        tot_dice += l_dice.item()
        # IoU – Arg-max über die 2 Kanäle (Hintergrund/Käfig) statt festem Threshold
        # auf nur einem Kanal (äquivalent zu argmax auf Logits/Softmax, s. Algorithm 1).
        cage_pred = pred.argmax(dim=1).float()
        cage_gt   = masks.float()
        inter = (cage_pred * cage_gt).sum(dim=(-2,-1))
        union = (cage_pred + cage_gt).clamp(0,1).sum(dim=(-2,-1))
        tot_iou += (inter / (union + 1e-7)).mean().item()
        n += 1

        # T16: zweite Monitoring-Kurve (kein Einfluss auf Checkpoint-Kriterium
        # Val-Loss oben) – Divergenz zu IoU ist ein Befund, kein Bug.
        pred_np = pred.argmax(dim=1).cpu().numpy().astype('uint8')
        gt_np   = masks.cpu().numpy().astype('uint8')
        centroid_devs.extend(batch_centroid_deviation(pred_np, gt_np))

    n = max(n, 1)
    centroid_dev_px = float(np.mean(centroid_devs)) if centroid_devs else float('nan')
    return {
        'loss': tot_loss/n, 'bce': tot_bce/n, 'dice': tot_dice/n, 'iou': tot_iou/n,
        'centroid_dev_px': centroid_dev_px,
    }


# ===========================================================================
# HAUPT-TRAININGSLOOP
# ===========================================================================

def train(tif_dir=None, cfg=None, device=None, resume_from=None, crop_config=None, split_dir=None):
    """
    Vollständiger Trainingsloop – SAM-UNet Baseline (Phase 3).

    Zwei sich gegenseitig ausschließende Eingabe-Arten:

    split_dir : Pfad zu einem materialisierten Split-Ordner (T14/T15,
                datensplit.py::materialize()) mit source/, val/
                Unterordnern. Wenn gesetzt (T17, Ablation-Fairness zu
                APMT): source/ = Training, val/ = Checkpoint-Selektion via
                Val-IoU statt Val-Loss – identisches Kriterium zu
                training_apmt.py (Teacher-IoU, DD#51/56), damit Supervised
                vs. APMT auf denselben Daten UND derselben Selektionslogik
                verglichen werden.
    tif_dir   : Legacy-Pfad (bisheriges DD#3-Setup über get_dataloaders(),
                Checkpoint-Kriterium Val-Loss) – unverändert, sofern
                split_dir nicht gesetzt ist.

    Verwendung:
        from train import train, TrainConfig
        model = train("/pfad/zur/aufnahme", TrainConfig(epochs=200))
        model = train(split_dir="/pfad/zum/split", cfg=TrainConfig(...))
    """
    if cfg is None:
        cfg = TrainConfig()

    # Gerät
    if device is None:
        if torch.cuda.is_available():
            device = torch.device('cuda')
            print(f"  Gerät: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
            cfg.num_workers = 0
            print("  Gerät: Apple MPS (num_workers=0)")
        else:
            device = torch.device('cpu')
            print("  Gerät: CPU")

    torch.manual_seed(cfg.init_seed)   # Gewichts-Init + Batch-Shuffle (DD#3)

    use_split = split_dir is not None
    if use_split:
        # ── T17: materialisierter Split (Mixed-Ansatz, Ablation-Fairness) ────
        from kaefigdynamik.data.dataset import MaterializedSplitDataset
        from torch.utils.data import DataLoader

        split_dir = Path(split_dir)
        train_ds = MaterializedSplitDataset(
            split_dir / 'source', image_size=512,
            augment=True, crop_config=crop_config,
        )
        val_ds = MaterializedSplitDataset(
            split_dir / 'val', image_size=512,
            augment=False, crop_config=crop_config,
        )
        assert val_ds.crop_config == crop_config, (
            "train(): val_ds.crop_config weicht vom übergebenen crop_config "
            "ab (DD#29/51)."
        )
        train_dl = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True,
            num_workers=cfg.num_workers, drop_last=True,
            pin_memory=(device.type == 'cuda'),
        )
        val_dl = DataLoader(
            val_ds, batch_size=cfg.batch_size, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=(device.type == 'cuda'),
        )
    else:
        if tif_dir is None:
            raise ValueError("train() benötigt entweder split_dir ODER tif_dir.")
        # Daten – split_seed ist fix (DD#3: identisches Testset über alle Läufe)
        from kaefigdynamik.data.dataset import get_dataloaders
        train_dl, val_dl, _ = get_dataloaders(
            tif_dir=tif_dir, image_size=512,
            batch_size=cfg.batch_size, num_workers=cfg.num_workers, seed=cfg.split_seed,
            crop_config=crop_config,
        )

    # Modell
    model = SAMUNet(cfg.in_channels, cfg.n_classes, cfg.base_channels).to(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  SAM-UNet: {n_p:.3f}M Parameter (Referenz Yang et al.: 2.207M)")

    # Optimizer – Algorithm 1, Zeile 3
    optimizer = optim.SGD(
        model.parameters(),
        lr=cfg.lr_initial, momentum=cfg.momentum,
        weight_decay=cfg.weight_decay, nesterov=True,
    )

    # LR-Scheduler – Gleichung (11): Multiplikator = cosine_lr(1.0, k, K)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda k: cosine_lr(1.0, k, cfg.epochs),
    )

    # Checkpoint fortsetzen
    start_epoch = 0
    if resume_from:
        ckpt = load_checkpoint(Path(resume_from), device=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch']
        print(f"  Checkpoint: Epoche {ckpt['epoch']}, "
              f"Val-Loss {ckpt.get('val_loss', float('nan')):.6f}, "
              f"Val-IoU {ckpt.get('val_iou', float('nan')):.4f}")
        for _ in range(start_epoch):
            scheduler.step()

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    writer = make_writer(cfg.log_dir)

    best_val_loss = float('inf')
    best_val_iou  = -float('inf')
    patience_ctr  = 0
    best_epoch    = 0

    print(f"\n{'─'*60}")
    print(f"  Training: {cfg.epochs} Ep | Batch={cfg.batch_size} | lr={cfg.lr_initial}")
    print(f"  Loss: L_seg = L_BCE + L_Dice  (Yang et al. Gl. 8)")
    print(f"  LR:   Cosine Annealing        (Yang et al. Gl. 11)")
    if use_split:
        print(f"  Split-Ordner (T17): {split_dir}  |  Checkpoint-Kriterium: Val-IoU")
    print(f"{'─'*60}\n")

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        lr = optimizer.param_groups[0]['lr']

        tr = train_one_epoch(model, train_dl, optimizer, device)
        vl = validate_one_epoch(model, val_dl, device)
        scheduler.step()

        # TensorBoard
        writer.add_scalars('Loss', {'train': tr['loss'], 'val': vl['loss']}, epoch)
        writer.add_scalars('BCE',  {'train': tr['bce'],  'val': vl['bce']},  epoch)
        writer.add_scalars('Dice', {'train': tr['dice'], 'val': vl['dice']}, epoch)
        writer.add_scalar('IoU_val', vl['iou'], epoch)
        writer.add_scalar('CentroidDev_val', vl['centroid_dev_px'], epoch)   # T16
        writer.add_scalar('LR', lr, epoch)

        print(
            f"  Ep {epoch+1:4d}/{cfg.epochs} | "
            f"T={tr['loss']:.4f}(B={tr['bce']:.3f}+D={tr['dice']:.3f}) | "
            f"V={vl['loss']:.4f}(IoU={vl['iou']:.4f}) | "
            f"lr={lr:.5f} | {time.time()-t0:.1f}s"
        )

        # Bestes Modell – Kriterium hängt vom Datenpfad ab (T17: Val-IoU für
        # den Split-Kontrakt, identisch zu training_apmt.py/DD#51/56;
        # Legacy-Pfad bleibt Val-Loss, DD#20 unverändert).
        if use_split:
            is_best = vl['iou'] > best_val_iou + cfg.min_delta
        else:
            is_best = vl['loss'] < best_val_loss - cfg.min_delta

        if is_best:
            best_val_loss = vl['loss']
            best_val_iou  = vl['iou']
            best_epoch    = epoch + 1
            patience_ctr  = 0
            save_checkpoint(
                cfg.checkpoint_dir / 'best_model.pt',
                epoch=epoch + 1, val_loss=vl['loss'], val_iou=vl['iou'],
                model=model.state_dict(), optimizer=optimizer.state_dict(),
            )
            if use_split:
                print(f"    Best model saved (Val-IoU: {vl['iou']:.4f})")
            else:
                print(f"    Best model saved (Val-Loss: {vl['loss']:.6f})")
        else:
            patience_ctr += 1

        # Periodischer Checkpoint
        if (epoch + 1) % cfg.save_every_n == 0:
            save_checkpoint(
                cfg.checkpoint_dir / f'checkpoint_epoch_{epoch+1:04d}.pt',
                epoch=epoch + 1, val_loss=vl['loss'], val_iou=vl['iou'],
                model=model.state_dict(), optimizer=optimizer.state_dict(),
            )

        # Early Stopping
        if patience_ctr >= cfg.patience:
            print(f"\n  Early Stopping: Epoche {epoch+1} "
                  f"(keine Verbesserung seit {cfg.patience} Ep)")
            break

    writer.close()
    print(f"\n{'─'*60}")
    if use_split:
        print(f"  Bestes Modell: Epoche {best_epoch}, Val-IoU {best_val_iou:.4f}")
    else:
        print(f"  Bestes Modell: Epoche {best_epoch}, Val-Loss {best_val_loss:.6f}")
    print(f"  Gespeichert:   {cfg.checkpoint_dir / 'best_model.pt'}")
    print(f"{'─'*60}")

    ckpt = load_checkpoint(cfg.checkpoint_dir / 'best_model.pt', device=device)
    model.load_state_dict(ckpt['model'])
    return model


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Verwendung: python train.py <tif_dir> [epochs] [batch_size]")
        sys.exit(1)
    tif_dir    = sys.argv[1]
    epochs     = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    batch_size = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    model = train(tif_dir, TrainConfig(epochs=epochs, batch_size=batch_size))