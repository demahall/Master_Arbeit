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
from typing import Optional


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
    """Konfiguration für das Training (supervised + WSMT/APMT via mode-Flag)."""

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
    patience:           int   = 500              # Epochen ohne Verbesserung
    min_delta:          float = 1e-4            # Minimale Verbesserung

    # ── Checkpoints ──────────────────────────
    checkpoint_dir:     Optional[Path] = field(default=None)
    log_dir:            Optional[Path] = field(default=None)
    save_every_n:       int   = 10              # Alle N Epochen speichern

    # ── Reproduzierbarkeit (DD#3) ────────────
    split_seed:         int   = 42              # Dataset-Split – FIX über alle Läufe
    init_seed:          int   = 1               # Gewichts-Init + Batch-Shuffle – variiert
    num_workers:        int   = 4               # DataLoader Worker
                                                # Mac: 0 (MPS-Kompatibilität)

    # ── Experiment-Pfad (DD#20) ─────────────
    # checkpoint_dir / log_dir = experiments/<experiment_name>/run<run_index>_seed<init_seed>/
    experiment_name:    str   = "sam_unet_supervised"
    run_index:          int   = 1

    # ── Trainings-Modus (T-APMT-04) ─────────
    # "supervised" → training.py (Standard, kein target_recording nötig)
    # "wsmt"       → training_apmt.py ohne adaptive Threshold / KL-Rectification
    # "apmt"       → training_apmt.py mit vollem Algorithm 1
    mode:               str   = "supervised"

    # ── Modell-Variante ───────────────────────
    # True = SAM-UNet (Yang et al.), False = plain U-Net (Ablation-Baseline)
    use_sam:            bool  = True

    # ── Aufnahme-Referenzen ──────────────────
    # Ordnername relativ zu BASE_TIF_DIR (paths.py)
    source_recording:   Optional[str] = None    # labeled Source-Domain (für wsmt/apmt)
    target_recording:   Optional[str] = None    # unlabeled Target-Domain (Pflicht für wsmt/apmt)
    target_eval_mat:    Optional[str] = None    # Pfad zur target .mat (None → nur qualitativ)

    # ── APMT-Hyperparameter ──────────────────
    # Werden bei mode="supervised" ignoriert.
    alpha_ema:          float = 0.999   # EMA-Decay Teacher (Algorithm 1 Line 26)
    alpha_threshold_1:  float = 0.999   # Globale Threshold-EMA (Gl. 5)
    alpha_threshold_2:  float = 0.999   # Kategorie-Threshold-EMA (Gl. 6)
    temperature:        float = 1.0     # Pseudo-Label Softmax-Temperatur
    sigma_noise:        float = 0.05    # Gauss-Rauschen Std für Strong-Augmentation
    n_iter:             int   = 100     # Iterationen pro Epoche (Yang's N_iter)

    # ── WSMT / APMT Ablations-Flags ──────────
    # WSMT:  use_adaptive_threshold=False, use_kl_rectification=False
    # APMT:  beide True (voller Algorithm 1)
    use_adaptive_threshold: bool = True
    use_kl_rectification:   bool = True

    # ── Auswertungsmodus (T-APMT-12) ─────────
    # Gesetzt von run.validate_apmt_preconditions() nach .mat-Prüfung.
    # "quantitative" → target .mat gefunden, K1/K3-Vergleich möglich
    # "qualitative"  → kein target .mat, nur visuelle Inspektion
    eval_mode:           str  = "qualitative"

    def __post_init__(self):
        valid_modes = ("supervised", "wsmt", "apmt")
        if self.mode not in valid_modes:
            raise ValueError(
                f"mode={self.mode!r} ungueltig. Erlaubt: {valid_modes}"
            )
        if self.mode in ("wsmt", "apmt") and self.target_recording is None:
            raise ValueError(
                f"mode={self.mode!r} benoetigt target_recording (aktuell None). "
                "Bitte --target_recording setzen."
            )
        valid_eval_modes = ("qualitative", "quantitative")
        if self.eval_mode not in valid_eval_modes:
            raise ValueError(
                f"eval_mode={self.eval_mode!r} ungueltig. Erlaubt: {valid_eval_modes}"
            )
        base = Path(__file__).parent / 'experiments'
        run_name = f"run{self.run_index}_seed{self.init_seed}"
        if self.checkpoint_dir is None:
            self.checkpoint_dir = base / self.experiment_name / run_name / 'checkpoints'
        if self.log_dir is None:
            self.log_dir = base / self.experiment_name / run_name / 'runs'


@dataclass
class EvalConfig:
    """Konfiguration für die Evaluation."""

    # ── Metriken ─────────────────────────────
    compute_iou:        bool  = True
    compute_dice:       bool  = True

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