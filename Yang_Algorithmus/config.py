"""Zentrale Trainings-Konfiguration für supervised- und WSMT/APMT-Training.

Definiert TrainConfig, die einzige Hyperparameter-Dataclass für Training über
mode-Flag ("supervised" | "wsmt" | "apmt"). __post_init__() validiert
mode/eval_mode und leitet checkpoint_dir/log_dir automatisch aus
experiment_name/run_index/init_seed ab, falls nicht explizit gesetzt.

Importiert von run.py, training_apmt.py, run_mixed_apmt.py sowie den
zugehörigen Tests.

Author: Danil Almahalli
Date: September 2026
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainConfig:
    """Konfiguration für das Training (supervised + WSMT/APMT via mode-Flag).

    Felder sind in Abschnitten organisiert (Modell, Training, Loss, Early
    Stopping, Checkpoints, Reproduzierbarkeit, Experiment-Pfad,
    Trainings-Modus, Modell-Variante, Aufnahme-Referenzen,
    APMT-Hyperparameter, Auswertungsmodus) - siehe Inline-Kommentare je Feld
    für Details.
    """

    # ── Modell ───────────────────────────────
    n_classes:          int   = 2               # Käfig + Hintergrund
    base_channels:      int   = 16              # Erste Encoder-Stufe (wie Yang et al.)
    encoder_depths:     int   = 5               # Anzahl Encoder-Stufen

    # ── Training ─────────────────────────────
    batch_size:         int   = 4               # RTX 3060: 4-8 bei 512x512
    epochs:             int   = 80              # 1:1 Yang: n_iter=225 x epochs=80 = 18000 Iter.
                                                 # (= Yangs n_iter=30 x epochs=600 bei n_labeled=60)
    learning_rate:      float = 0.05            # Yang et al. §2.3 (SGD, nicht Adam)
    weight_decay:       float = 1e-4            # L2-Regularisierung
    lr_scheduler:       str   = 'cosine'        # 'cosine' | 'step' | 'none'

    # ── Loss ─────────────────────────────────
    loss_fn:            str   = 'dice_ce'       # 'dice_ce' | 'dice' | 'ce'
    dice_weight:        float = 0.5             # Gewicht Dice-Loss in Kombination
    ce_weight:          float = 0.5             # Gewicht CrossEntropy-Loss

    # ── Early Stopping ───────────────────────
    patience:           int   = 500              # Epochen ohne Verbesserung
    min_delta:          float = 1e-4            # Minimale Verbesserung

    # ── Checkpoints ────────────────────────────
    checkpoint_dir:     Optional[Path] = field(default=None)
    log_dir:            Optional[Path] = field(default=None)
    # Alle N Epochen einen periodischen Checkpoint speichern
    # ("checkpoint_every"). Default 10, kalibriert auf den
    # Yang-Reproduktions-Umfang mit 600 Epochen (60 statt 16 Snapshots bei
    # 600 Ep., verglichen mit den alten 80-Epochen-APMT-Läufen).
    save_every_n:       int   = 10

    # ── Reproduzierbarkeit ────────────────────
    split_seed:         int   = 42              # Dataset-Split – FIX über alle Läufe
    init_seed:          int   = 1               # Gewichts-Init + Batch-Shuffle – variiert
    num_workers:        int   = 4               # DataLoader Worker
                                                # Mac: 0 (MPS-Kompatibilität)

    # ── Experiment-Pfad ────────────────────
    # checkpoint_dir / log_dir = experiments/<experiment_name>/run<run_index>_seed<init_seed>/
    experiment_name:    str   = "sam_unet_supervised"
    run_index:          int   = 1

    # ── Trainings-Modus ──────────────────────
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

    # ── Yang-Reproduktion ──────────────────────
    # None (Default) → alle verfügbaren Source-Frames (bisheriges Legacy-
    # Verhalten, train_count=900). Gesetzt (z.B. 60 = Yang-Vorgabe) → exakt N
    # Frames werden nach Frame-Listing per Selection-Seed gezogen, kein
    # Val/Test-Split auf Source-Seite (Validation läuft ausschließlich auf
    # Target).
    n_source_frames:    Optional[int] = None

    # ── Yang-Reproduktion ──────────────────────
    # Anzahl gelabelter Target-Frames, die für die Best-Model-Selection in
    # _run_loop() abgezweigt werden (build_target_val_loader). Default 30 =
    # Yang-Vorgabe.
    n_target_val_frames: int = 30

    # ── Yang-Reproduktion ──────────────────────
    # Eigener Seed für die Frame-Auswahl (select_frames/select_target_split,
    # training_apmt.py) – bewusst getrennt von split_seed (Legacy-Split) und
    # init_seed (Gewichts-Init/Shuffle), damit die 60 Source- bzw. 1000+30
    # Target-Frames reproduzierbar und unabhängig vom Training-Seed
    # ausgewählt werden. Default 42 (identisch zu split_seed, aber eigenes
    # Feld – ändert man split_seed künftig, bleibt die Frame-Auswahl stabil).
    frame_selection_seed: int = 42

    # ── APMT-Hyperparameter ──────────────────
    # Werden bei mode="supervised" ignoriert.
    alpha_ema:          float = 0.999   # EMA-Decay Teacher (Algorithm 1 Line 26)
    alpha_threshold_1:  float = 0.999   # Globale Threshold-EMA (Gl. 5)
    alpha_threshold_2:  float = 0.999   # Kategorie-Threshold-EMA (Gl. 6)
    temperature:        float = 1.0     # Pseudo-Label Softmax-Temperatur
    sigma_noise:        float = 0.05    # Gauss-Rauschen Std für Strong-Augmentation
    n_iter:             int   = 225     # Iterationen pro Epoche = n_labeled_train/batch_size (900/4),
                                         # damit 1 Epoch = 1 exakter Pass durch alle Trainingsdaten (1:1 Yang)

    # ── WSMT / APMT Ablations-Flags ──────────
    # WSMT:  use_adaptive_threshold=False, use_kl_rectification=False
    # APMT:  beide True (voller Algorithm 1)
    use_adaptive_threshold: bool = True
    use_kl_rectification:   bool = True

    # ── Auswertungsmodus ──────────────────────
    # Gesetzt von run.validate_apmt_preconditions() nach .mat-Prüfung.
    # "quantitative" → target .mat gefunden, K1/K3-Vergleich möglich
    # "qualitative"  → kein target .mat, nur visuelle Inspektion
    eval_mode:           str  = "quantitative"

    def __post_init__(self):
        """Validiert mode/eval_mode und leitet checkpoint_dir/log_dir ab.

        Raises
        ------
        ValueError
            Wenn mode/eval_mode ungültig ist, oder wsmt/apmt ohne
            target_recording aufgerufen wird.
        """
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