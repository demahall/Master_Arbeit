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

import time, math
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from dataclasses import dataclass

from model import SAMUNet


# ===========================================================================
# LOSS FUNKTIONEN (Gleichung 8)
# ===========================================================================


def bce_loss(pred: torch.Tensor, target: torch.Tensor, pos_weight: float = 6.25) -> torch.Tensor:
    """
        Binary Cross-Entropy – erster Term Gl. (8).
        pred   : [B, H, W] float32 [0,1]
        target : [B, H, W] float32 {0,1}
        """

    eps = 1e-7
    pred = pred.clamp(eps, 1.0 - eps)
    return -(pos_weight * target * torch.log(pred) + (1 - target) * torch.log(1 - pred)).mean()

def dice_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Dice Loss – zweiter Term Gl. (8).
    L_Dice = 1 - 2·Σ(y·ŷ) / (Σy + Σŷ + ε)
    """
    eps = 1e-7
    inter = (pred * target).sum(dim=(-2, -1))
    union = pred.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    return (1.0 - (2.0 * inter + eps) / (union + eps)).mean()


def seg_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    L_seg = L_BCE + L_Dice  –  Gleichung (8).
    pred   : [B, 2, H, W] Sigmoid-Ausgabe
    target : [B, H, W] int64 {0,1}
    """
    cage_pred = pred[:, 1, :, :]    # Käfig-Kanal
    cage_gt   = target.float()
    l_bce  = bce_loss(cage_pred, cage_gt,pos_weight=6.25)
    l_dice = dice_loss(cage_pred, cage_gt)
    return l_bce + l_dice, l_bce, l_dice


# ===========================================================================
# KONFIGURATION
# ===========================================================================

def cosine_lr_schedule(k: int, K: int, lr_initial: float = 0.05) -> float:
    """
    Cosine Annealing – Gleichung (11):
        lr(k) = lr_initial · cos(7πk / 16K)
    """
    return lr_initial * math.cos(7.0 * math.pi * k / (16.0 * K))


@dataclass
class TrainConfig:
    """
    Trainingsparameter nach Yang et al. (2026), Section 2.3.
    Angepasst auf RTX 3060 (12 GB VRAM).
    """
    in_channels:    int   = 3
    n_classes:      int   = 2
    base_channels:  int   = 16
    epochs:         int   = 200        # Yang: 600 auf zwei RTX 3090
    batch_size:     int   = 4          # Yang: 2 auf zwei RTX 3090
    lr_initial:     float = 0.001       # Yang et al. Section 2.3
    momentum:       float = 0.9        # Algorithm 1, Zeile 3
    weight_decay:   float = 1e-4       # Algorithm 1, Zeile 3
    patience:       int   = 20
    min_delta:      float = 1e-4
    checkpoint_dir: Path  = Path(__file__).parent / 'checkpoints'
    log_dir:        Path  = Path(__file__).parent / 'runs'
    save_every_n:   int   = 10
    seed:           int   = 42
    num_workers:    int   = 4          # Mac: 0


# ===========================================================================
# CHECKPOINT
# ===========================================================================

def save_checkpoint(model, optimizer, epoch, val_loss, path, is_best=False):
    torch.save({
        'epoch': epoch, 'val_loss': val_loss,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }, path)
    if is_best:
        print(f"    ✓ Bestes Modell gespeichert (Val-Loss: {val_loss:.6f})")


def load_checkpoint(path, model, optimizer=None, device=torch.device('cpu')):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt['model'])
    if optimizer and 'optimizer' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer'])
    print(f"  Checkpoint: Epoche {ckpt['epoch']}, Val-Loss {ckpt['val_loss']:.6f}")
    return ckpt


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
        loss, l_bce, l_dice = seg_loss(pred, masks)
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
    model.eval()
    tot_loss = tot_bce = tot_dice = tot_iou = 0.0
    n = 0
    for batch in loader:
        images = batch['image'].to(device)
        masks  = batch['mask'].to(device)
        pred = model(images)
        loss, l_bce, l_dice = seg_loss(pred, masks)
        tot_loss += loss.item(); tot_bce += l_bce.item()
        tot_dice += l_dice.item()
        # IoU
        cage_pred = (pred[:, 1, :, :] > 0.5).float()
        cage_gt   = masks.float()
        inter = (cage_pred * cage_gt).sum(dim=(-2,-1))
        union = (cage_pred + cage_gt).clamp(0,1).sum(dim=(-2,-1))
        tot_iou += (inter / (union + 1e-7)).mean().item()
        n += 1
    n = max(n, 1)
    return {'loss': tot_loss/n, 'bce': tot_bce/n, 'dice': tot_dice/n, 'iou': tot_iou/n}


# ===========================================================================
# HAUPT-TRAININGSLOOP
# ===========================================================================

def train(tif_dir, cfg=None, device=None, resume_from=None):
    """
    Vollständiger Trainingsloop – SAM-UNet Baseline (Phase 3).

    Verwendung:
        from train import train, TrainConfig
        model = train("/pfad/zur/aufnahme", TrainConfig(epochs=200))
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

    torch.manual_seed(cfg.seed)

    # Daten
    from dataset import get_dataloaders
    train_dl, val_dl, _ = get_dataloaders(
        tif_dir=tif_dir, image_size=512,
        batch_size=cfg.batch_size, num_workers=cfg.num_workers, seed=cfg.seed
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

    # LR-Scheduler – Gleichung (11): lr(k) = lr_initial · cos(7πk / 16K)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda k: math.cos(7.0 * math.pi * k / (16.0 * cfg.epochs)),
    )

    # Checkpoint fortsetzen
    start_epoch = 0
    if resume_from:
        ckpt = load_checkpoint(Path(resume_from), model, optimizer, device)
        start_epoch = ckpt['epoch']
        for _ in range(start_epoch):
            scheduler.step()

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(cfg.log_dir))

    best_val_loss = float('inf')
    patience_ctr  = 0
    best_epoch    = 0

    print(f"\n{'─'*60}")
    print(f"  Training: {cfg.epochs} Ep | Batch={cfg.batch_size} | lr={cfg.lr_initial}")
    print(f"  Loss: L_seg = L_BCE + L_Dice  (Yang et al. Gl. 8)")
    print(f"  LR:   Cosine Annealing        (Yang et al. Gl. 11)")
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
        writer.add_scalar('LR', lr, epoch)

        print(
            f"  Ep {epoch+1:4d}/{cfg.epochs} | "
            f"T={tr['loss']:.4f}(B={tr['bce']:.3f}+D={tr['dice']:.3f}) | "
            f"V={vl['loss']:.4f}(IoU={vl['iou']:.4f}) | "
            f"lr={lr:.5f} | {time.time()-t0:.1f}s"
        )

        # Bestes Modell
        is_best = vl['loss'] < best_val_loss - cfg.min_delta
        if is_best:
            best_val_loss = vl['loss']
            best_epoch    = epoch + 1
            patience_ctr  = 0
            save_checkpoint(model, optimizer, epoch+1, vl['loss'],
                            cfg.checkpoint_dir / 'best_model.pt', is_best=True)
        else:
            patience_ctr += 1

        # Periodischer Checkpoint
        if (epoch + 1) % cfg.save_every_n == 0:
            save_checkpoint(model, optimizer, epoch+1, vl['loss'],
                            cfg.checkpoint_dir / f'checkpoint_epoch_{epoch+1:04d}.pt')

        # Early Stopping
        if patience_ctr >= cfg.patience:
            print(f"\n  Early Stopping: Epoche {epoch+1} "
                  f"(keine Verbesserung seit {cfg.patience} Ep)")
            break

    writer.close()
    print(f"\n{'─'*60}")
    print(f"  Bestes Modell: Epoche {best_epoch}, Val-Loss {best_val_loss:.6f}")
    print(f"  Gespeichert:   {cfg.checkpoint_dir / 'best_model.pt'}")
    print(f"{'─'*60}")

    load_checkpoint(cfg.checkpoint_dir / 'best_model.pt', model, device=device)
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