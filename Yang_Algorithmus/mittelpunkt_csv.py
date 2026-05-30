import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset import get_dataloaders
from model import SAMUNet
from training import TrainConfig
from evaluate import export_test_centroids_csv

# ── Konfiguration ──────────────────────────────────────────
from paths import get_recording_dir
TIF_DIR = get_recording_dir()

CHECKPOINT = r"checkpoints\best_model.pt"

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

#
export_test_centroids_csv(
    model          = model,
    test_loader    = test_dl,
    device         = device,
    checkpoint_dir = Path("checkpoints/run_01"),
)
