"""visualisierung.py – Checkpoint-Vorschau: Eingabebild, GT-Maske, Vorhersage.

Lädt einen Checkpoint (APMT-Teacher oder Supervised) und zeigt für ein paar
Testbilder Eingabebild, Ground-Truth-Maske und Modell-Vorhersage
nebeneinander (+ IoU pro Bild). Eigenständiges Diagnose-Skript, kein Teil
der scripts/train/train.py-Pipeline.

Nutzt den Legacy-Source-Split (get_dataloaders()/split_dataset(),
DD#3-Konvention) - für den aktuellen Mixed-Split-Kontrakt (materialisierter
split_dir) siehe stattdessen scripts/apply/check_contour.py (Einzelframe,
ohne GT) oder scripts/train/evaluate.py (mit GT, ganze Aufnahme).

Author: Danil Almahalli
Date: September 2026
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from kaefigdynamik.data.dataset import get_dataloaders
from kaefigdynamik.model.sam_unet import SAMUNet
from kaefigdynamik.training.training import TrainConfig


def _load_model(checkpoint_path: Path, device: torch.device):
    """Lädt SAMUNet aus einem APMT- oder Supervised-Checkpoint.

    Parameters
    ----------
    checkpoint_path : Path
        Pfad zur Checkpoint-Datei (.pt).
    device : torch.device
        Zielgerät für das Modell.

    Returns
    -------
    model : SAMUNet
        Geladenes Modell, bereits im eval()-Modus.
    ckpt : dict
        Rohes Checkpoint-Dict (für epoch/val_loss/best_teacher_iou).
    info : str
        Kurzbeschreibung des Checkpoint-Typs für die Konsolenausgabe.
    """
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)

    if 'teacher_state_dict' in ckpt:
        saved_cfg     = ckpt.get('config', {})
        n_classes     = int(saved_cfg.get('n_classes',     2))
        base_channels = int(saved_cfg.get('base_channels', 16))
        use_sam       = bool(saved_cfg.get('use_sam',      True))
        model = SAMUNet(in_channels=3, n_classes=n_classes, base=base_channels,
                        use_sam=use_sam).to(device)
        model.load_state_dict(ckpt['teacher_state_dict'])
        epoch = ckpt.get('epoch', '?')
        iou   = ckpt.get('best_teacher_iou', float('nan'))
        info  = f"APMT Teacher  Epoche={epoch}  best_teacher_iou={iou:.4f}"
    else:
        cfg = TrainConfig()
        model = SAMUNet(in_channels=cfg.in_channels, n_classes=cfg.n_classes,
                        base=cfg.base_channels).to(device)
        state_key = 'model' if 'model' in ckpt else 'student_state_dict'
        model.load_state_dict(ckpt[state_key])
        epoch    = ckpt.get('epoch', '?')
        val_loss = ckpt.get('val_loss', float('nan'))
        info  = f"Supervised    Epoche={epoch}  val_loss={val_loss:.4f}"

    model.eval()
    return model, ckpt, info


if __name__ == '__main__':
    from kaefigdynamik.paths import get_recording_dir, CHECK_POINT_PATH

    TIF_DIR    = get_recording_dir()
    CHECKPOINT = CHECK_POINT_PATH
    N_BILDER   = 3

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, ckpt, info = _load_model(CHECKPOINT, device)
    print(f"Checkpoint geladen: {info}")

    cfg = TrainConfig()
    _, _, test_dl = get_dataloaders(
        tif_dir=TIF_DIR, image_size=512,
        batch_size=1, num_workers=0, seed=cfg.split_seed,
    )

    epoch = ckpt.get('epoch', '?')
    fig, axes = plt.subplots(N_BILDER, 3, figsize=(12, 4 * N_BILDER))
    fig.suptitle(f'SAM-UNet Segmentierung – Epoche {epoch}', fontsize=14)

    col_titles = ['Eingabebild', 'Ground Truth Maske', 'Modell-Vorhersage']
    for ax, title in zip(axes[0], col_titles):
        ax.set_title(title, fontweight='bold')

    with torch.no_grad():
        for i, batch in enumerate(test_dl):
            if i >= N_BILDER:
                break
            image = batch['image'].to(device)
            mask  = batch['mask'].to(device)

            pred      = model(image)
            # Arg-max über die 2 Kanäle (Hintergrund/Käfig) statt festem Threshold
            # auf nur einem Kanal (äquivalent zu argmax auf Logits/Softmax, s. Algorithm 1).
            pred_mask = pred[0].argmax(dim=0).cpu().numpy()
            gt_mask   = mask[0].cpu().numpy()

            img_np = image[0].cpu().numpy().transpose(1, 2, 0)
            img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())

            iou = (pred_mask * gt_mask).sum() / \
                  np.clip((pred_mask + gt_mask), 0, 1).sum()

            axes[i, 0].imshow(img_np, cmap='gray')
            axes[i, 0].axis('off')

            axes[i, 1].imshow(gt_mask, cmap='gray')
            axes[i, 1].axis('off')

            axes[i, 2].imshow(pred_mask, cmap='gray')
            axes[i, 2].set_xlabel(f'IoU = {iou:.4f}', fontsize=10)
            axes[i, 2].axis('off')

    plt.tight_layout()
    svg_path = CHECKPOINT.parent / f"visualisierung_ep{epoch}.svg"
    plt.savefig(str(svg_path), dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Gespeichert: {svg_path}")
