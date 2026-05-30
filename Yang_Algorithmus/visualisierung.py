# visualize_predictions.py
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset import get_dataloaders
from model import SAMUNet
from training import TrainConfig

# ── Konfiguration ──────────────────────────────────────────
from paths import get_recording_dir
TIF_DIR = get_recording_dir()

CHECKPOINT = r"Yang_Algorithmus\checkpoints\best_model.pt"
N_BILDER   = 3
# ───────────────────────────────────────────────────────────

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
cfg    = TrainConfig()

# Modell laden
model = SAMUNet(cfg.in_channels, cfg.n_classes, cfg.base_channels).to(device)
ckpt  = torch.load(CHECKPOINT, map_location=device)
model.load_state_dict(ckpt['model'])
model.eval()
print(f"Checkpoint geladen: Epoche {ckpt['epoch']}, Val-Loss {ckpt['val_loss']:.4f}")

# Test-Daten laden
_, _, test_dl = get_dataloaders(
    tif_dir=TIF_DIR, image_size=512,
    batch_size=1, num_workers=0, seed=cfg.seed
)


# Visualisierung
fig, axes = plt.subplots(N_BILDER, 3, figsize=(12, 4 * N_BILDER))
fig.suptitle(f'SAM-UNet Segmentierung – Epoche {ckpt["epoch"]}', fontsize=14)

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
        pred_mask = (pred[0, 1] > 0.5).cpu().numpy() ##Wahrscheinlichkeitskarte?
        gt_mask   = mask[0].cpu().numpy()

        # Bild: von [C,H,W] zu [H,W,C], normalisiert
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
plt.savefig(f"Yang_Algorithmus/checkpoints/visualisierung_ep{ckpt['epoch']}.svg", dpi=150, bbox_inches='tight')
plt.show()
print(f"Gespeichert: Yang_Algorithmus/checkpoints/visualisierung_ep{ckpt['epoch']}.svg")