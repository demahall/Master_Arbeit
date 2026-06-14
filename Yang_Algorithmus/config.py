"""
Zentrale Konfiguration – cage_cv
================================
Alle Pfade, Hyperparameter und Geräteerkennung an einem Ort.
Wird von allen Modulen importiert.

Anpassung für dein Setup:
    1. DATA_ROOT → Pfad zu deinem Datenordner
    2. DEVICE wird automatisch erkannt (CUDA > MPS > CPU)
    3. Hyperparameter bei Bedarf ändern
"""

import torch
from pathlib import Path
from dataclasses import dataclass, field


# ──────────────────────────────────────────────
# Geräteerkennung (CUDA / MPS / CPU)
# ──────────────────────────────────────────────

def get_device() -> torch.device:
    """Erkennt die beste verfügbare Hardware."""
    if torch.cuda.is_available():
        dev = torch.device('cuda')
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_mem / 1e9
        print(f"  Device: {name} ({vram:.1f} GB VRAM)")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        dev = torch.device('mps')
        print(f"  Device: Apple MPS (Metal Performance Shaders)")
    else:
        dev = torch.device('cpu')
        print(f"  Device: CPU")
    return dev


# ──────────────────────────────────────────────
# Datenstruktur-Konvention
# ──────────────────────────────────────────────
#
# Erwartete Ordnerstruktur:
#
#   DATA_ROOT/
#   ├── images/
#   │   ├── config_A/          ← eine Lagerkonfiguration
#   │   │   ├── frame_0001.tif
#   │   │   ├── frame_0002.tif
#   │   │   └── ...
#   │   ├── config_B/
#   │   │   └── ...
#   │   └── ...
#   ├── masks/                 ← erzeugt von mask_generator.py
#   │   ├── config_A/
#   │   │   ├── frame_0001_mask.png
#   │   │   └── ...
#   │   └── ...
#   └── holland/               ← Christiane's CSV-Dateien
#       ├── config_A.csv
#       └── ...
#
# Falls deine Struktur anders aussieht, passe die Pfade unten an.


@dataclass
class DataConfig:
    """Konfiguration für Daten und Preprocessing."""

    # ── Pfade (ANPASSEN) ─────────────────────
    data_root:      Path = Path('./data')       # Wurzelverzeichnis
    image_subdir:   str  = 'images'             # Unterordner für Bilder
    mask_subdir:    str  = 'masks'              # Unterordner für Masken
    holland_subdir: str  = 'holland'            # Unterordner für CSV

    # ── Bildparameter ────────────────────────
    image_size_raw: int  = 1024                 # Originalgröße [Pixel]
    image_size_net: int  = 512                  # Netzwerk-Eingabegröße [Pixel]
    image_ext:      str  = '.tif'               # Dateiendung der Rohbilder
    n_channels:     int  = 3                    # RGB = 3

    # ── Split-Strategie ──────────────────────
    val_fraction:   float = 0.15                # 15% Validierung
    test_fraction:  float = 0.10                # 10% Test
    split_seed:     int   = 42                  # Reproduzierbarkeit

    # ── Augmentation ─────────────────────────
    aug_enabled:    bool  = True
    aug_hflip:      bool  = True                # Horizontaler Flip
    aug_vflip:      bool  = True                # Vertikaler Flip
    aug_rotate:     bool  = True                # Rotation (0°/90°/180°/270°)
    aug_noise_std:  float = 0.02                # Gauss-Rauschen (normalisiert)
    aug_brightness: float = 0.1                 # Helligkeitsvariation (±10%)

    @property
    def image_dir(self) -> Path:
        return self.data_root / self.image_subdir

    @property
    def mask_dir(self) -> Path:
        return self.data_root / self.mask_subdir

    @property
    def holland_dir(self) -> Path:
        return self.data_root / self.holland_subdir


@dataclass
class TrainConfig:
    """Konfiguration für das Training."""

    # ── Modell ───────────────────────────────
    n_classes:          int   = 2               # Käfig + Hintergrund
    base_channels:      int   = 16              # Erste Encoder-Stufe (wie Yang et al.)
    encoder_depths:     int   = 5               # Anzahl Encoder-Stufen

    # ── Training ─────────────────────────────
    batch_size:         int   = 4               # RTX 3060: 4-8 bei 512x512
    epochs:             int   = 100             # Startwert, Early Stopping entscheidet
    learning_rate:      float = 1e-3            # Adam default
    weight_decay:       float = 1e-4            # L2-Regularisierung
    lr_scheduler:       str   = 'cosine'        # 'cosine' | 'step' | 'none'

    # ── Loss ─────────────────────────────────
    loss_fn:            str   = 'dice_ce'       # 'dice_ce' | 'dice' | 'ce'
    dice_weight:        float = 0.5             # Gewicht Dice-Loss in Kombination
    ce_weight:          float = 0.5             # Gewicht CrossEntropy-Loss

    # ── Early Stopping ───────────────────────
    patience:           int   = 15              # Epochen ohne Verbesserung
    min_delta:          float = 1e-4            # Minimale Verbesserung

    # ── Checkpoints ──────────────────────────
    checkpoint_dir:     Path  = Path(__file__).parent / 'checkpoints'
    save_every_n:       int   = 10              # Alle N Epochen speichern

    # ── Reproduzierbarkeit ───────────────────
    seed:               int   = 42
    num_workers:        int   = 4               # DataLoader Worker
                                                # Mac: 0 (MPS-Kompatibilität)


@dataclass
class EvalConfig:
    """Konfiguration für die Evaluation."""

    # ── Metriken ─────────────────────────────
    compute_iou:        bool  = True
    compute_dice:       bool  = True
    compute_centroid:   bool  = True            # Centroid Deviation vs. Holland

    # ── Centroid-Vergleich ───────────────────
    pixel_to_mm:        float = 0.02            # Pixelgröße [mm/px] – ANPASSEN
    target_deviation_mm: float = 0.02           # F3: ≤ 0.02 ± 0.01 mm

    # ── Ausgabe ──────────────────────────────
    results_dir:        Path  = Path('./results')


# ──────────────────────────────────────────────
# Convenience: Alles auf einmal laden
# ──────────────────────────────────────────────

def load_config(
    data_root: str | Path = './data',
    batch_size: int = 4,
    epochs: int = 100,
    lr: float = 1e-3,
) -> tuple[DataConfig, TrainConfig, EvalConfig, torch.device]:
    """
    Lädt alle Konfigurationen und erkennt das Gerät.

    Beispiel:
        data_cfg, train_cfg, eval_cfg, device = load_config('./mein_daten_ordner')
    """
    print("─" * 50)
    print("  cage_cv – Konfiguration")
    print("─" * 50)

    device = get_device()

    data_cfg = DataConfig(data_root=Path(data_root))
    train_cfg = TrainConfig(
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=lr,
    )
    eval_cfg = EvalConfig()

    # Mac-spezifisch: num_workers=0 für MPS
    if device.type == 'mps':
        train_cfg.num_workers = 0
        print("  Info: num_workers=0 für MPS-Kompatibilität")

    print(f"  Batch Size: {train_cfg.batch_size}")
    print(f"  Bild: {data_cfg.image_size_raw}→{data_cfg.image_size_net} px")
    print(f"  Daten: {data_cfg.data_root}")
    print("─" * 50)

    return data_cfg, train_cfg, eval_cfg, device