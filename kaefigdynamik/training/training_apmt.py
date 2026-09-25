"""
training_apmt.py – APMT / WSMT Trainingsloop (T-APMT-06 ff.)
=============================================================

Implementiert den Adaptive Pseudo-label Mean Teacher (APMT) Trainingsloop
nach Yang et al. (2026), Algorithm 1.

Aufbau (nach Implementierungs-Reihenfolge):
    T-APMT-06  strong_augment, weak_augment, inverse_transform
    T-APMT-07  APMTTrainer.update_thresholds  (Gl. 5–7)
    T-APMT-08  generate_pseudo_labels, compute_rectified_loss
    T-APMT-09  APMTTrainer.train  (vollständiger Algorithm 1)
    T-APMT-10  Checkpoint-Logik für Student + Teacher + Threshold + iteration

Abhängigkeiten:
    model.py          → SAMUNet, MeanTeacherWrapper
    training_utils.py → compute_seg_loss, cosine_lr, save_checkpoint,
                        load_checkpoint, make_writer
    dataset.py        → get_dataloaders, CageBearingDataset, split_dataset, UnlabeledCageDataset
    config.py         → TrainConfig (mode, APMT-Felder)
"""

import dataclasses
import itertools
import time
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
from typing import List, Tuple
from torch.utils.data import DataLoader, Subset


# ===========================================================================
# T-APMT-10: CONFIG SERIALISIERUNG
# ===========================================================================

def _config_to_dict(cfg) -> dict:
    """
    Konvertiert ein Config-Objekt in ein JSON-serialisierbares Dict.

    Unterstützt:
    - dataclasses (TrainConfig aus config.py / training.py)
    - Beliebige Objekte mit __dict__ oder öffentlichen Attributen (Mock-Configs)

    Path-Objekte werden in Strings konvertiert (nicht JSON-serialisierbar).
    Optional[str] = None bleibt None.
    """
    if dataclasses.is_dataclass(cfg):
        raw = dataclasses.asdict(cfg)
    else:
        # Works for both instance-level (__dict__) and class-level attributes.
        # dir() traverses the MRO so class attrs defined without __init__ are found.
        raw = {k: getattr(cfg, k) for k in dir(cfg)
               if not k.startswith('_') and not callable(getattr(cfg, k))}
    return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}


# ===========================================================================
# T-APMT-06: WEAK / STRONG AUGMENTATION + INVERSE TRANSFORM
# ===========================================================================

def strong_augment(batch: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Strong Augmentation: Pro Sample unabhängiges Gauss-Rauschen N(0, σ²).

    Algorithm 1 (implizit): Strong-augmented Samples gehen in den Student.

    Parameter
    ---------
    batch : [B, C, H, W] float32, Wertebereich [0, 1]
    sigma : Standardabweichung des Gauss-Rauschens (TrainConfig.sigma_noise)

    Rückgabe
    --------
    [B, C, H, W] float32, geclampt auf [0, 1]
    """
    noise = torch.randn_like(batch) * sigma
    return (batch + noise).clamp(0.0, 1.0)


def weak_augment(batch: torch.Tensor) -> Tuple[torch.Tensor, List[int]]:
    """
    Weak Augmentation: Pro Sample zufällige 90°-Rotation.

    Algorithm 1 (implizit): Weak-augmented unlabeled Samples gehen in den Teacher.
    Die Rotations-Anzahl k wird zurückgegeben, damit inverse_transform die
    Teacher-Prediction in den Original-Bildraum zurückrotieren kann.

    Parameter
    ---------
    batch : [B, C, H, W] float32

    Rückgabe
    --------
    rotated_batch : [B, C, H, W]  – jedes Sample um k×90° rotiert
    k_list        : List[int]     – k_list[i] ∈ {0, 1, 2, 3} für Sample i
    """
    B = batch.shape[0]
    k_list = [int(torch.randint(0, 4, (1,)).item()) for _ in range(B)]
    rotated = torch.stack([
        torch.rot90(batch[i], k_list[i], dims=[-2, -1])
        for i in range(B)
    ])
    return rotated, k_list


def inverse_transform(prediction: torch.Tensor, k_list: List[int]) -> torch.Tensor:
    """
    Inverse von weak_augment: rotiert jedes Sample um -k (mod 4) zurück.

    Wird auf die Teacher-Prediction angewendet, um sie in den Original-Bildraum
    zu bringen (vor dem Vergleich mit Student-Prediction und Pseudo-Label-Erzeugung).

    Algorithm 1, Line 13:  p_t = inv_rotate(Teacher(x_u_rot), k)

    Parameter
    ---------
    prediction : [B, C, H, W]  – Teacher-Ausgabe im rotierten Raum
    k_list     : List[int]     – Rotations-Anzahlen aus weak_augment

    Rückgabe
    --------
    [B, C, H, W]  – Prediction im Original-Bildraum (bit-exakt, keine Interpolation)
    """
    B = prediction.shape[0]
    restored = torch.stack([
        torch.rot90(prediction[i], (-k_list[i]) % 4, dims=[-2, -1])
        for i in range(B)
    ])
    return restored


# ===========================================================================
# T5: FRAME-SELECTION-LOGIK (eigener Selection-Seed, unabhängig vom split_seed)
# ===========================================================================

def select_frames(n_total: int, n_select: int, seed: int) -> list[int]:
    """
    Reproduzierbare Frame-Auswahl per Selection-Seed (T5).

    np.random.default_rng(seed).choice(n_total, size=n_select, replace=False),
    aufsteigend sortiert (deterministische, gut vergleichbare Frame-Listen –
    Sortierung erfolgt NACH der zufälligen Auswahl, beeinflusst also nicht
    welche Frames gezogen werden, nur ihre Reihenfolge in der Rückgabe).

    Gleicher seed -> identische Frame-Liste, unabhängig vom Training-Seed
    (init_seed) oder split_seed (DD#3-Split).

    Rückgabe
    --------
    Liste von n_select Indizes ∈ [0, n_total), aufsteigend sortiert.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_total, size=n_select, replace=False)
    return sorted(int(i) for i in idx)


def select_target_split(
    n_total: int, train_count: int, val_count: int, seed: int,
) -> tuple[list[int], list[int], list[int]]:
    """
    Target-Split (Train/Val/Test) per Selection-Seed, disjunkt (T5).

    Aus allen verfügbaren Target-Frames wird zunächst eine zufällige
    Permutation gezogen (np.random.default_rng(seed).choice(n_total,
    size=n_total, replace=False) – äquivalent zu rng.permutation, aber
    explizit über choice() wie in Selection-Seed-Vorgabe beschrieben),
    dann in `train_count` Train + `val_count` Val + Rest Test geschnitten.
    Jede Gruppe wird für sich aufsteigend sortiert zurückgegeben.

    Da alle drei Gruppen aus derselben Permutation disjunkter Positionen
    stammen, sind sie garantiert überlappungsfrei (Vorgriff T6).

    Rückgabe
    --------
    (train_idx, val_idx, test_idx) – je eine aufsteigend sortierte Liste.
    """
    rng = np.random.default_rng(seed)
    perm = rng.choice(n_total, size=n_total, replace=False)
    train_idx = sorted(int(i) for i in perm[:train_count])
    val_idx   = sorted(int(i) for i in perm[train_count:train_count + val_count])
    test_idx  = sorted(int(i) for i in perm[train_count + val_count:])
    return train_idx, val_idx, test_idx


# ===========================================================================
# T6: DISJOINTNESS-GUARD (Data-Leakage-Schutz Target-Train/Val)
# ===========================================================================

def assert_disjoint_train_val(train_idx, val_idx) -> None:
    """
    Data-Leakage-Guard (T6): set(target_train_frames) ∩ set(target_val_frames) == ∅.

    select_target_split() (T5) garantiert Disjunktheit bereits strukturell
    (beide Gruppen entstammen disjunkten Positionen derselben Permutation) –
    diese Assertion ist ein expliziter Schutz gegen zukünftige Refactorings,
    die diese Invariante versehentlich brechen könnten (Best-Model-Selection
    dürfte sonst auf teilweise bereits trainierten Frames laufen).

    Wirft AssertionError mit den überlappenden Indizes, falls vorhanden.
    """
    overlap = set(train_idx) & set(val_idx)
    assert not overlap, (
        f"Data Leakage: Target-Train und Target-Val überlappen in "
        f"{len(overlap)} Frame(s): {sorted(overlap)[:10]}"
        f"{'...' if len(overlap) > 10 else ''}"
    )


# ===========================================================================
# T2: TARGET-VAL-LOADER (Yang-Reproduktion)
# ===========================================================================

def build_target_val_loader(
    target_ds,
    crop_config: dict | None,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    frame_selection_seed: int,
    train_count: int = 1000,
    val_count: int = 30,
):
    """
    Separater Target-Val-DataLoader (gelabelt, CageBearingDataset, T2).

    UnlabeledCageDataset liefert keine Masken – für die Teacher/Student-
    Evaluation auf Target-Domain (T1) braucht es die Holland-GT-Masken aus
    CageBearingDataset. Train/Val/Test-Frames werden über select_target_split()
    (T5) aus einer einzigen Permutation von target_ds geschnitten und sind
    dadurch strukturell garantiert disjunkt; assert_disjoint_train_val() (T6)
    prüft dies zusätzlich explizit als Data-Leakage-Guard.

    crop_config wird explizit gegen target_ds.crop_config geprüft, damit der
    Val-Loader nie mit einem anderen Crop als die übrigen Loader (Source-
    Train, Target-Train/Unlabeled) gebaut werden kann – sonst wäre die
    räumliche Zuordnung Bild↔Maske falsch kalibriert.

    Parameter
    ---------
    target_ds   : CageBearingDataset auf der Target-Aufnahme (augment=False,
                  dieselbe Instanz wie für den Target-Train-Split, DD#4)
    crop_config : Crop-Dict, muss identisch zu target_ds.crop_config sein
    device      : für pin_memory-Entscheidung
    frame_selection_seed : Selection-Seed (T5) für select_target_split(),
                  unabhängig vom split_seed/init_seed. TrainConfig-Default 42.
    train_count : Größe des Target-Train-Splits (Default 1000, DD#3)
    val_count   : Anzahl Target-Val-Frames (Default 30, Yang-Vorgabe; via
                  TrainConfig.n_target_val_frames konfigurierbar, T4)

    Rückgabe
    --------
    (val_loader, train_sub, val_sub, test_sub) – val_loader für _run_loop(),
    train_sub/test_sub für Stem-/Frame-Auflösung in train() (Unlabeled-
    Filterung bzw. self.target_test_image_ids).
    """
    assert target_ds.crop_config == crop_config, (
        "build_target_val_loader: target_ds.crop_config weicht vom "
        "übergebenen crop_config ab – crop_config muss identisch zu allen "
        "anderen Loadern sein (T2)."
    )

    train_idx, val_idx, test_idx = select_target_split(
        len(target_ds), train_count, val_count, frame_selection_seed,
    )
    assert_disjoint_train_val(train_idx, val_idx)   # T6: Data-Leakage-Guard

    train_sub = Subset(target_ds, train_idx)
    val_sub   = Subset(target_ds, val_idx)
    test_sub  = Subset(target_ds, test_idx)

    val_loader = DataLoader(
        val_sub,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = (device.type == 'cuda'),
    )
    return val_loader, train_sub, val_sub, test_sub


# ===========================================================================
# T3: SOURCE-TRAIN-LOADER (Yang-Reproduktion – n_source_frames)
# ===========================================================================

def build_source_train_loader(
    source_tif_dir,
    crop_config: dict | None,
    aug_config: dict | None,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    split_seed: int,
    n_source_frames: int | None = None,
    frame_selection_seed: int = 42,
):
    """
    Source-Train-DataLoader (T3).

    n_source_frames=None (Default): bisheriges Verhalten – DD#3-Split
    (train_count=900, val_fraction=0.15, test_fraction=0.10) über
    get_dataloaders(); nur der Train-Loader wird zurückgegeben. Der
    Source-Val/Test-Split wird seit T1 nicht mehr fürs Training benötigt
    (Validation läuft auf Target, siehe build_target_val_loader). Nutzt
    split_seed (DD#3-Konvention, FIX über alle Läufe).

    n_source_frames=N (Yang-Setup, z.B. 60): exakt N Frames werden nach
    Frame-Listing mit select_frames() (T5) über frame_selection_seed
    gezogen – unabhängig von split_seed. Kein Val/Test-Split auf
    Source-Seite – Validation läuft ausschließlich auf Target (T1/T2).

    Parameter
    ---------
    split_seed : Seed für den legacy DD#3-Split (nur n_source_frames=None).
    frame_selection_seed : Selection-Seed (T5) für select_frames(), nur
                  bei gesetztem n_source_frames verwendet. TrainConfig-Default 42.

    Rückgabe
    --------
    train_loader : DataLoader auf den (augmentierten) Source-Train-Frames
    """
    from kaefigdynamik.data.dataset import get_dataloaders, CageBearingDataset

    if n_source_frames is None:
        train_loader, _, _ = get_dataloaders(
            tif_dir     = source_tif_dir,
            image_size  = 512,
            batch_size  = batch_size,
            num_workers = num_workers,
            seed        = split_seed,
            crop_config = crop_config,
            aug_config  = aug_config,
        )
        return train_loader

    base_ds = CageBearingDataset(
        tif_dir=source_tif_dir, image_size=512,
        augment=False, crop_config=crop_config,
    )
    train_idx = select_frames(len(base_ds), n_source_frames, frame_selection_seed)

    train_ds_aug = CageBearingDataset(
        tif_dir=source_tif_dir, image_size=512,
        augment=True, aug_config=aug_config, crop_config=crop_config,
    )
    train_sub_aug = Subset(train_ds_aug, train_idx)

    train_loader = DataLoader(
        train_sub_aug,
        batch_size  = batch_size,
        shuffle     = True,
        num_workers = num_workers,
        drop_last   = True,
        pin_memory  = (device.type == 'cuda'),
    )
    return train_loader


# ===========================================================================
# T-APMT-07: APMT TRAINER – ADAPTIVE THRESHOLD (Gl. 5–7)
# ===========================================================================

class APMTTrainer:
    """
    APMT Trainer – vollständiger Algorithm 1 (Yang et al. 2026).

    Wird schrittweise aufgebaut:
        T-APMT-07  __init__ + update_thresholds (Gl. 5–7)
        T-APMT-08  generate_pseudo_labels, compute_rectified_loss
        T-APMT-09  train() Haupt-Loop
        T-APMT-10  Checkpoint-Logik

    Parameter
    ---------
    config : TrainConfig oder duck-typing-kompatibles Objekt mit:
             n_classes, alpha_threshold_1, alpha_threshold_2,
             use_adaptive_threshold, use_kl_rectification
    device : torch.device für GPU/CPU-Routing
    """

    def __init__(self, config, device: torch.device):
        self.config = config
        self.device = device

        C = config.n_classes   # 2: Käfig + Hintergrund

        # ── Threshold-Zustand (Gl. 5–7) ─────────────────────────────────────
        # Initialisierung: τ_t = 1/C = 0.5,  p^c_t = [1/C, ..., 1/C]
        # Gespeichert als Python-float bzw. CPU-Tensor für einfaches Checkpointing.
        self.tau_t: float         = 1.0 / C
        self.p_c_t: torch.Tensor  = torch.full((C,), 1.0 / C)   # CPU

    # ── Threshold-Update ─────────────────────────────────────────────────────

    def update_thresholds(self, teacher_probs: torch.Tensor) -> torch.Tensor:
        """
        EMA-Update des globalen und per-Klassen Thresholds (Gl. 5–7).

        Gl. 5 – Globaler Threshold:
            τ_t = α₁·τ_{t-1} + (1-α₁) · mean_{b,p}( max_c q^b_p )

            Interpretation: mittlere Konfidenz der stärksten Klasse pro Pixel,
            gemittelt über Batch und räumliche Positionen.

        Gl. 6 – Per-Klassen EMA:
            p^c_t = α₂·p^c_{t-1} + (1-α₂) · mean_{b,p}( q^c_b_p )

            Interpretation: mittlere Vorhersage-Wahrscheinlichkeit je Klasse.

        Gl. 7 – Adaptive per-Klassen Thresholds:
            τ^c_t = ( p^c_t / max_c(p^c_t) ) · τ_t

            Interpretation: Klasse mit höchster mittlerer Konfidenz bekommt
            τ^c_t = τ_t; schwächere Klassen bekommen proportional weniger.

        Parameter
        ---------
        teacher_probs : (B, C, H, W) – Softmax-Ausgabe des Teachers auf dem
                        unlabeled Teil des Batches (Werte in [0,1], Summe = 1 je Pixel)

        Rückgabe
        --------
        tau_c : Tensor[C] auf CPU – adaptive per-Klassen Thresholds
        """
        alpha_1 = self.config.alpha_threshold_1
        alpha_2 = self.config.alpha_threshold_2

        # Gl. 5: max über Klassen → (B, H, W), Mittelwert über Batch + Raum → Skalar
        max_probs      = teacher_probs.max(dim=1).values          # (B, H, W)
        batch_mean_max = max_probs.mean().item()                   # Python float
        self.tau_t     = alpha_1 * self.tau_t + (1.0 - alpha_1) * batch_mean_max

        # Gl. 6: Mittelwert über Batch + Raum pro Klasse → (C,), auf CPU
        class_mean = teacher_probs.mean(dim=(0, 2, 3)).detach().cpu()   # (C,)
        self.p_c_t = alpha_2 * self.p_c_t + (1.0 - alpha_2) * class_mean

        # Gl. 7: Normalisierung durch Klassen-Maximum, Skalierung durch globalen Threshold
        tau_c = (self.p_c_t / self.p_c_t.max()) * self.tau_t          # (C,)
        return tau_c

    # ── Checkpoint-Helfer (Vorgriff T-APMT-10) ────────────────────────────────

    @property
    def threshold_state(self) -> dict:
        """Serialisierbarer Threshold-Zustand für Checkpoint-Dict (T-APMT-10)."""
        return {'tau_t': self.tau_t, 'p_c_t': self.p_c_t.clone()}

    def load_threshold_state(self, state: dict) -> None:
        """Threshold-Zustand aus geladenem Checkpoint wiederherstellen."""
        self.tau_t = float(state['tau_t'])
        self.p_c_t = state['p_c_t'].clone()

    # ── Modell + Optimizer Setup (T-APMT-09) ─────────────────────────────────

    def _setup_training(self) -> None:
        """
        Instantiiert MeanTeacherWrapper + SGD-Optimizer + Cosine-LR-Scheduler.

        Speichert Ergebnis als self.mt, self.optimizer, self.scheduler.
        Muss vor _run_loop() aufgerufen werden.
        """
        from kaefigdynamik.model.sam_unet import SAMUNet, MeanTeacherWrapper
        from .training_utils import cosine_lr

        cfg = self.config

        self.mt = MeanTeacherWrapper(
            SAMUNet,
            in_channels=3,
            n_classes=cfg.n_classes,
            base=cfg.base_channels,   # TrainConfig.base_channels → SAMUNet.__init__ param 'base'
            use_sam=cfg.use_sam,
        ).to(self.device)

        # Algorithm 1, Line 3: SGD nur auf Student-Parametern
        self.optimizer = optim.SGD(
            self.mt.student.parameters(),
            lr=cfg.learning_rate,
            momentum=0.9,
            weight_decay=cfg.weight_decay,
            nesterov=True,
        )

        # Gl. 11 – Cosine Annealing
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda k: cosine_lr(1.0, k, cfg.epochs),
        )

    # ── Validation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _validate_model(self, model, loader) -> dict:
        """
        Evaluiert model auf val_loader.

        Rückgabe: {'loss': float, 'iou': float, 'centroid_dev_px': float}
        (centroid_dev_px: T16, zweite Monitoring-Kurve, kein Einfluss auf die
        Best-Model-Selection weiter unten in _run_loop() – die bleibt
        ausschließlich Teacher-IoU-basiert, DD#51/56).
        """
        from .training_utils import compute_seg_loss
        from kaefigdynamik.evaluation.metrics import batch_centroid_deviation

        model.eval()
        tot_loss = tot_iou = 0.0
        n = 0
        centroid_devs = []
        for batch in loader:
            images = batch['image'].to(self.device)
            masks  = batch['mask'].to(self.device)
            pred   = model(images)                           # sigmoid (B,2,H,W)
            loss, _, _ = compute_seg_loss(pred, masks)
            # Arg-max über die 2 Kanäle (Hintergrund/Käfig) statt festem Threshold
            # auf nur einem Kanal (äquivalent zu argmax auf Logits/Softmax, s. Algorithm 1).
            cage_pred = pred.argmax(dim=1).float()
            cage_gt   = masks.float()
            inter = (cage_pred * cage_gt).sum(dim=(-2, -1))
            union = (cage_pred + cage_gt).clamp(0, 1).sum(dim=(-2, -1))
            tot_iou  += (inter / (union + 1e-7)).mean().item()
            tot_loss += loss.item()
            n += 1

            pred_np = pred.argmax(dim=1).cpu().numpy().astype('uint8')
            gt_np   = masks.cpu().numpy().astype('uint8')
            centroid_devs.extend(batch_centroid_deviation(pred_np, gt_np))

        n = max(n, 1)
        centroid_dev_px = float(np.mean(centroid_devs)) if centroid_devs else float('nan')
        return {'loss': tot_loss / n, 'iou': tot_iou / n, 'centroid_dev_px': centroid_dev_px}

    # ── Core training loop (Algorithm 1) ─────────────────────────────────────

    def _run_loop(
        self,
        train_dl_l,
        train_dl_u,
        val_dl,
        start_epoch: int = 0,
        start_iteration: int = 0,
        best_teacher_iou: float = 0.0,
        writer=None,
    ) -> None:
        """
        Vollständiger APMT-Trainingsloop (Algorithm 1, Lines 4–31).

        Setzt voraus, dass self.mt, self.optimizer, self.scheduler existieren
        (d.h. _setup_training() wurde bereits aufgerufen).

        Parameter
        ---------
        train_dl_l       : DataLoader auf gelabelten Source-Daten
                           Batches: {'image': (B,3,H,W), 'mask': (B,H,W)}
        train_dl_u       : DataLoader auf ungelabelten Target-Daten
                           Batches: Tensor (B,3,H,W)
        val_dl           : DataLoader für Validierung – seit T1 auf Target-Domain
                           (30 gelabelte Target-Val-Frames, disjunkt zu Train)
                           Batches: {'image': ..., 'mask': ...}
        start_epoch      : Startepoche (0 oder Resume-Wert)
        start_iteration  : Globaler Iterations-Counter (für EMA-Warmup)
        best_teacher_iou : Bisher bester Teacher-IoU (für Best-Model-Selektion)
        writer           : TensorBoard SummaryWriter oder None
        """
        from .training_utils import compute_seg_loss, save_checkpoint

        cfg       = self.config
        device    = self.device
        iteration = start_iteration
        patience_ctr = 0   # Epochen seit letzter Verbesserung > cfg.min_delta (Early Stopping)

        labeled_iter = itertools.cycle(train_dl_l)   # Zyklischer Iterator

        for epoch in range(start_epoch, cfg.epochs):
            t0 = time.time()
            lr = self.optimizer.param_groups[0]['lr']

            # ── Validation (Algorithm 1, Lines 5–8) ──────────────────────────
            s_m = self._validate_model(self.mt.student, val_dl)
            t_m = self._validate_model(self.mt.teacher, val_dl)

            if writer is not None:
                writer.add_scalars('Loss_val',
                    {'student': s_m['loss'], 'teacher': t_m['loss']}, epoch)
                writer.add_scalars('IoU_val',
                    {'student': s_m['iou'],  'teacher': t_m['iou']}, epoch)
                writer.add_scalars('CentroidDev_val',   # T16
                    {'student': s_m['centroid_dev_px'], 'teacher': t_m['centroid_dev_px']}, epoch)
                writer.add_scalar('LR', lr, epoch)
                writer.add_scalar('tau_t', self.tau_t, epoch)

            # ── Mini-batch loop (Algorithm 1, Lines 9–29) ────────────────────
            self.mt.train()   # Teacher bleibt in eval() via MeanTeacherWrapper.train()
            tot_seg = tot_adapt = tot_total = 0.0
            n_iter = 0

            for batch_u in train_dl_u:
                if n_iter >= cfg.n_iter:
                    break

                # Labeled batch (zyklisch)
                batch_l = next(labeled_iter)
                x_l = batch_l['image'].to(device)   # (B_l, 3, H, W)
                y_l = batch_l['mask'].to(device)     # (B_l, H, W) int64

                # Unlabeled batch – UnlabeledCageDataset liefert Tensor direkt
                if isinstance(batch_u, dict):
                    x_u = batch_u['image'].to(device)
                else:
                    x_u = batch_u.to(device)        # (B_u, 3, H, W)

                B_l = x_l.shape[0]

                # Line 10 – Strong augmentation (beide Quellen)
                x_l_tilde = strong_augment(x_l, cfg.sigma_noise)
                x_u_tilde = strong_augment(x_u, cfg.sigma_noise)

                # Line 11 – Concat
                x_s = torch.cat([x_l_tilde, x_u_tilde], dim=0)  # (B_l+B_u,3,H,W)

                # Line 12 – Student forward → split
                p_s   = self.mt.forward_student(x_s)  # sigmoid (B_l+B_u,2,H,W)
                p_s_l = p_s[:B_l]                     # labeled portion
                p_s_u = p_s[B_l:]                     # unlabeled portion

                # Line 13 – Teacher forward auf weak-augmented unlabeled
                x_u_weak, k_list = weak_augment(x_u)
                p_t_rot = self.mt.forward_teacher(x_u_weak.to(device))
                p_t     = inverse_transform(p_t_rot, k_list)    # (B_u,2,H,W) sigmoid

                # Line 14 – L_seg auf gelabeltem Anteil
                L_seg, _, _ = compute_seg_loss(p_s_l, y_l)

                # Threshold-Update (Gl. 5–7)
                # Model gibt Sigmoid aus → Softmax normalisiert zu echter Wahrsch.
                p_t_probs = F.softmax(p_t, dim=1)   # (B_u,2,H,W), sum=1 per pixel

                if cfg.use_adaptive_threshold:
                    tau_c = self.update_thresholds(p_t_probs)
                else:
                    tau_c = torch.full((cfg.n_classes,), self.tau_t)

                # Lines 15–20 – Pseudo-Labels + rectified loss
                # generate_pseudo_labels wendet intern softmax auf p_t an → äquivalent zu p_t_probs bei T=1
                yhat, q, mask_valid = self.generate_pseudo_labels(
                    p_t, tau_c, cfg.temperature,
                )
                L_adapt = self.compute_rectified_loss(p_s_u, q, yhat, mask_valid)

                # Line 21 – Gesamt-Loss
                L_total = L_seg + L_adapt

                # Lines 22–23 – Backprop + Optimizer (nur Student)
                self.optimizer.zero_grad()
                L_total.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.mt.student.parameters(), max_norm=1.0
                )
                self.optimizer.step()

                # Lines 24–28 – EMA Teacher update
                self.mt.ema_update(step=iteration, alpha_ema=cfg.alpha_ema)
                iteration += 1

                tot_seg   += L_seg.item()
                tot_adapt += L_adapt.item()
                tot_total += L_total.item()
                n_iter    += 1

            n_log = max(n_iter, 1)
            if writer is not None:
                writer.add_scalars('Loss_train', {
                    'total': tot_total / n_log,
                    'seg':   tot_seg   / n_log,
                    'adapt': tot_adapt / n_log,
                }, epoch)

            print(
                f"  Ep {epoch+1:4d}/{cfg.epochs} | "
                f"T_iou={t_m['iou']:.4f} S_iou={s_m['iou']:.4f} | "
                f"L_tot={tot_total/n_log:.4f}"
                f"(seg={tot_seg/n_log:.3f}+ada={tot_adapt/n_log:.3f}) | "
                f"tau={self.tau_t:.3f} | lr={lr:.5f} | {time.time()-t0:.1f}s"
            )

            self.scheduler.step()

            # ── Best model (Teacher IoU, T8) ──────────────────────────────────
            # Wird JEDE Epoche geprueft/gespeichert (nicht nur an save_every_n-
            # Vielfachen) – unabhaengig von der periodischen Checkpoint-Frequenz
            # (T7), damit ein Verbesserungs-Peak zwischen zwei regulaeren
            # Checkpoints nicht verloren geht.
            prev_best_iou = best_teacher_iou
            if t_m['iou'] > best_teacher_iou:
                best_teacher_iou = t_m['iou']
                save_checkpoint(
                    cfg.checkpoint_dir / 'best_model.pt',
                    student_state_dict   = self.mt.student.state_dict(),
                    teacher_state_dict   = self.mt.teacher.state_dict(),
                    optimizer_state_dict = self.optimizer.state_dict(),
                    threshold_state      = self.threshold_state,
                    iteration            = iteration,
                    epoch                = epoch + 1,
                    best_teacher_iou     = best_teacher_iou,
                    config               = _config_to_dict(cfg),
                )
                print(f"    Best Teacher saved (IoU={best_teacher_iou:.4f})")

            # ── Early Stopping (Target-Val Teacher-IoU, cfg.patience/min_delta) ──
            # Bisher nur in training.py (supervised) verdrahtet, obwohl
            # TrainConfig.patience/min_delta (Default 500/1e-4) auch fuer
            # APMT/WSMT existierten (gefunden 28.07.2026, T10-Praxisanpassung).
            # "Verbesserung" = t_m['iou'] schlaegt den VORHERIGEN besten Wert um
            # mehr als min_delta (nicht dieselbe Schwelle wie die Best-Model-
            # Speicherung oben, die jede noch so kleine Verbesserung sichert).
            if t_m['iou'] > prev_best_iou + cfg.min_delta:
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= cfg.patience:
                    print(
                        f"    Early Stopping: keine Verbesserung > {cfg.min_delta} "
                        f"seit {cfg.patience} Epochen (Ep {epoch+1}/{cfg.epochs}, "
                        f"bester Teacher-IoU={best_teacher_iou:.4f}) – Training abgebrochen."
                    )
                    break

            # ── Periodischer Checkpoint (T7: "checkpoint_every" = cfg.save_every_n) ──
            # Kein separates Feld eingeführt – save_every_n existierte bereits
            # (DD#40) und steuert exakt die hier geforderte Checkpoint-Frequenz.
            # Default revidiert 5 -> 10 (T7), da der Yang-Repro-Umfang (T10,
            # 600 Epochen) jetzt der relevante Referenzfall ist.
            if (epoch + 1) % cfg.save_every_n == 0:
                save_checkpoint(
                    cfg.checkpoint_dir / f'checkpoint_epoch_{epoch+1:04d}.pt',
                    student_state_dict   = self.mt.student.state_dict(),
                    teacher_state_dict   = self.mt.teacher.state_dict(),
                    optimizer_state_dict = self.optimizer.state_dict(),
                    threshold_state      = self.threshold_state,
                    iteration            = iteration,
                    epoch                = epoch + 1,
                    best_teacher_iou     = best_teacher_iou,
                    config               = _config_to_dict(cfg),
                )

    # ── Public entry point ────────────────────────────────────────────────────

    def _build_loaders_from_split(self, split_dir: Path, crop_config, device: torch.device):
        """
        DataLoader-Aufbau aus einem materialisierten Split-Ordner (T15,
        datensplit.py::materialize(), T14). KEINE zweite Selektionsstufe:
        source/, target/, val/ werden 1:1 gelesen - die Split-Entscheidung
        wurde bereits in datensplit.py getroffen. cfg.n_source_frames/
        frame_selection_seed/n_target_val_frames werden hier nicht
        konsultiert (obsolet fuer diesen Pfad).

        crop_config-Assert (DD#29/51 beibehalten): source/val muessen
        denselben crop_config verwenden wie an train() uebergeben - Schutz
        gegen versehentlich abweichenden Crop zwischen Sub-Datasets.

        Rueckgabe: (train_dl_l, train_dl_u, val_dl) - test/ bleibt
        Manifest-Referenz (T14), nicht Teil dieses Trainingslaufs;
        self.target_test_image_ids wird nicht gesetzt (kein Aequivalent
        im Split-Kontrakt - Test-Frames leben nur im split_manifest.csv).
        """
        from kaefigdynamik.data.dataset import MaterializedSplitDataset, UnlabeledCageDataset

        cfg = self.config

        source_ds = MaterializedSplitDataset(
            split_dir / 'source', image_size=512,
            augment=True, crop_config=crop_config,
        )
        val_ds = MaterializedSplitDataset(
            split_dir / 'val', image_size=512,
            augment=False, crop_config=crop_config,
        )
        assert val_ds.crop_config == crop_config, (
            "_build_loaders_from_split: val_ds.crop_config weicht vom "
            "übergebenen crop_config ab (DD#29/51)."
        )
        unlabeled_ds = UnlabeledCageDataset(
            split_dir / 'target', image_size=512, crop_config=crop_config,
        )

        train_dl_l = DataLoader(
            source_ds, batch_size=cfg.batch_size, shuffle=True,
            num_workers=cfg.num_workers, drop_last=True,
            pin_memory=(device.type == 'cuda'),
        )
        val_dl = DataLoader(
            val_ds, batch_size=cfg.batch_size, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=(device.type == 'cuda'),
        )
        train_dl_u = DataLoader(
            unlabeled_ds, batch_size=cfg.batch_size, shuffle=True,
            num_workers=cfg.num_workers, drop_last=True,
            pin_memory=(device.type == 'cuda'),
        )
        return train_dl_l, train_dl_u, val_dl

    def train(
        self,
        source_tif_dir=None,
        target_tif_dir=None,
        split_dir=None,
        resume_from=None,
        crop_config=None,
    ) -> None:
        """
        APMT/WSMT Trainingsloop – Entry Point.

        Baut DataLoaders auf und ruft _run_loop() auf. Zwei sich
        gegenseitig ausschliessende Eingabe-Arten:

        split_dir : Pfad zu einem materialisierten Split-Ordner (T15,
                    datensplit.py::materialize(), T14) mit source/, target/,
                    val/ Unterordnern. Wenn gesetzt: KEINE zweite
                    Selektionsstufe, cfg.n_source_frames/frame_selection_seed/
                    n_target_val_frames werden ignoriert (obsolet fuer
                    diesen Pfad). self.target_test_image_ids wird NICHT
                    gesetzt (Test bleibt Manifest-Referenz, T14).
        source_tif_dir/target_tif_dir : Legacy-Pfad (Transfer-Task-CLI,
                    run.py::run_apmt(), T10) - unveraendert, sofern split_dir
                    nicht gesetzt ist.
        resume_from : Pfad zu bestehendem APMT-Checkpoint oder None
        crop_config : Crop-Parameter dict (aus crop_selector) oder None
        """
        from kaefigdynamik.model.sam_unet import SAMUNet, MeanTeacherWrapper
        from .training_utils import load_checkpoint, make_writer

        cfg    = self.config
        device = self.device

        torch.manual_seed(cfg.init_seed)

        if split_dir is not None:
            # ── T15: materialisierter Split (Mixed-Ansatz) ──────────────────────
            train_dl_l, train_dl_u, val_dl = self._build_loaders_from_split(
                Path(split_dir), crop_config, device,
            )
            self.target_test_image_ids = None
        else:
            if source_tif_dir is None or target_tif_dir is None:
                raise ValueError(
                    "train() benoetigt entweder split_dir ODER "
                    "source_tif_dir+target_tif_dir."
                )
            from kaefigdynamik.data.dataset import CageBearingDataset, UnlabeledCageDataset

            # ── Source-DataLoader (nur Train, T3) ───────────────────────────────
            # split_seed bleibt FIX (DD#3) – init_seed variiert nur Gewichts-Init/Shuffle.
            # Val kommt seit T1 aus der Target-Domain (Yang validiert Teacher/Student
            # auf Target, nicht auf Source) – der Source-Val/Test-Split wird hier nicht
            # mehr verwendet (Source-Test bleibt für K1-Auswertung @test_split reserviert,
            # DD#38, unabhaengig von diesem Trainingslauf berechnet).
            # cfg.n_source_frames=None -> bisheriges DD#3-Verhalten (train_count=900);
            # gesetzt (z.B. 60, Yang-Vorgabe) -> exakt N Frames per frame_selection_seed
            # (T5, unabhängig von split_seed), kein Val/Test auf Source.
            train_dl_l = build_source_train_loader(
                source_tif_dir, crop_config=crop_config, aug_config=None,
                device=device, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                split_seed=cfg.split_seed, n_source_frames=cfg.n_source_frames,
                frame_selection_seed=cfg.frame_selection_seed,
            )

            # ── Target-Split (T1: 1000 Train / 30 Val / Rest Test) ─────────────────
            # Alle Target-Frames haben GT-Masken (Holland). Train/Val/Test werden per
            # frame_selection_seed (T5) aus einer Permutation geschnitten und sind
            # dadurch disjunkt. Val dient der Best-Model-Selection in _run_loop()
            # (Teacher-IoU auf Target-Domain, analog Yang et al. statt bisher Source).
            target_ds = CageBearingDataset(
                tif_dir=target_tif_dir, image_size=512,
                augment=False, crop_config=crop_config,
            )
            val_dl, target_train_sub, target_val_sub, target_test_sub = build_target_val_loader(
                target_ds, crop_config=crop_config, device=device,
                batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                frame_selection_seed=cfg.frame_selection_seed,
                train_count=1000, val_count=cfg.n_target_val_frames,
            )
            target_train_stems = {target_ds.samples[i]['image_id'] for i in target_train_sub.indices}
            # image_ids (Dateinamen-Stems) des Target-Testsets – fuer spaetere quantitative
            # Auswertung (evaluate_recording_cross_domain via eval_frame_set), hier NICHT
            # ins Training einbezogen. Frame_nr-Aufloesung erfolgt downstream ueber metadata.csv.
            self.target_test_image_ids = sorted(
                target_ds.samples[i]['image_id'] for i in target_test_sub.indices
            )

            unlabeled_ds = UnlabeledCageDataset(
                target_tif_dir, image_size=512, crop_config=crop_config,
                allowed_stems=target_train_stems,
            )
            train_dl_u = DataLoader(
                unlabeled_ds,
                batch_size  = cfg.batch_size,
                shuffle     = True,
                num_workers = cfg.num_workers,
                drop_last   = True,
                pin_memory  = (device.type == 'cuda'),
            )

        # ── Modell + Optimizer ────────────────────────────────────────────────
        self._setup_training()

        # ── Resume ────────────────────────────────────────────────────────────
        start_epoch      = 0
        start_iteration  = 0
        best_teacher_iou = 0.0
        if resume_from:
            from .training_utils import check_config_compat
            ckpt = load_checkpoint(resume_from, device=device)

            if 'teacher_state_dict' in ckpt:
                # ── APMT-Checkpoint (vollständiger Zustand, T-APMT-10) ─────────
                self.mt.student.load_state_dict(ckpt['student_state_dict'])
                self.mt.teacher.load_state_dict(ckpt['teacher_state_dict'])
                self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                self.load_threshold_state(ckpt['threshold_state'])
                start_epoch      = ckpt['epoch']
                start_iteration  = ckpt['iteration']
                best_teacher_iou = ckpt.get('best_teacher_iou', 0.0)
                # Architektur-Kompatibilitätsprüfung
                if 'config' in ckpt:
                    for warning in check_config_compat(ckpt['config'], cfg):
                        print(f"  WARNING: {warning}")
                print(f"  Resume APMT: Ep {start_epoch}, Iter {start_iteration}, "
                      f"Best IoU {best_teacher_iou:.4f}")
            else:
                # ── Supervised-Checkpoint (Backward-Compat, T-APMT-10) ────────
                # training.py speichert unter Schlüssel 'model'; ältere Formate
                # könnten auch 'student_state_dict' ohne 'teacher_state_dict' haben.
                student_sd = ckpt.get('model') or ckpt.get('student_state_dict')
                if student_sd is None:
                    raise KeyError(
                        f"Checkpoint {resume_from!r} enthält weder 'model' noch "
                        "'student_state_dict'. Unbekanntes Checkpoint-Format."
                    )
                self.mt.student.load_state_dict(student_sd)
                self.mt.teacher.load_state_dict(student_sd)   # Teacher aus Student init
                if 'optimizer' in ckpt:
                    self.optimizer.load_state_dict(ckpt['optimizer'])
                start_epoch      = ckpt.get('epoch', 0)
                start_iteration  = 0
                best_teacher_iou = 0.0
                print(f"  Resume (supervised Checkpoint, backward-compat): "
                      f"Ep {start_epoch}")

            for _ in range(start_epoch):
                self.scheduler.step()

        cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        writer = make_writer(cfg.log_dir)

        print(f"\n{'─'*60}")
        print(f"  APMT Training | Modus={cfg.mode} | use_sam={cfg.use_sam}")
        print(f"  {cfg.epochs} Ep | Batch={cfg.batch_size} | lr={cfg.learning_rate}")
        if split_dir is not None:
            print(f"  Split-Ordner (T15): {split_dir}")
        else:
            print(f"  Source: {source_tif_dir}")
            print(f"  Target: {target_tif_dir}")
            print(f"  n_source_frames={cfg.n_source_frames} | n_target_val_frames={cfg.n_target_val_frames} "
                  f"| frame_selection_seed={cfg.frame_selection_seed} (T5)")
        print(f"{'─'*60}\n")

        self._run_loop(
            train_dl_l, train_dl_u, val_dl,
            start_epoch      = start_epoch,
            start_iteration  = start_iteration,
            best_teacher_iou = best_teacher_iou,
            writer           = writer,
        )

        writer.close()
        print(f"\n{'─'*60}")
        print(f"  APMT Training abgeschlossen.")
        print(f"  Checkpoint: {cfg.checkpoint_dir / 'best_model.pt'}")
        print(f"{'─'*60}")

    # ── Pseudo-Label-Erzeugung (Algorithm 1, Lines 15–16) ────────────────────

    def generate_pseudo_labels(
        self,
        teacher_logits: torch.Tensor,
        threshold_per_class: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple:
        """
        Pseudo-Labels aus Teacher-Logits (Algorithm 1, Lines 15–16).

        Schritte:
            1. q = softmax(teacher_logits / T)             [Line 16]
            2. yhat = argmax(q, dim=1)                     [Line 16]
            3. mask_valid = max_class_prob(q) > tau^c_t    [Threshold-Filter]

        Pixel, deren maximale Klassenwahrscheinlichkeit unter dem adaptiven
        Per-Klassen-Threshold der vorhergesagten Klasse liegt, werden als
        "nicht sicher genug" markiert und aus L_adapt ausgeschlossen.

        Parameter
        ---------
        teacher_logits     : (B, C, H, W) – rohe Logits des Teachers (vor Sigmoid/Softmax)
        threshold_per_class: Tensor[C] auf CPU  – tau^c_t aus update_thresholds
        temperature        : Softmax-Temperatur T (TrainConfig.temperature)

        Rückgabe
        --------
        yhat       : (B, H, W) int64  – Hard Pseudo-Labels {0, 1}
        q          : (B, C, H, W) float32 – Soft Teacher-Probs nach Softmax(·/T)
        mask_valid : (B, H, W) bool – True = Pixel ist über Threshold
        """
        q = F.softmax(teacher_logits / temperature, dim=1)   # (B, C, H, W)

        # Hard argmax
        yhat = q.argmax(dim=1)                               # (B, H, W) int64

        # Max-Konfidenz pro Pixel
        max_q, pred_class = q.max(dim=1)                     # (B, H, W) jeweils

        # Per-Klassen-Threshold: tau^c_t[predicted_class] pro Pixel
        tau_c = threshold_per_class.to(q.device)             # (C,)
        pixel_tau = tau_c[pred_class]                        # (B, H, W)

        mask_valid = max_q > pixel_tau                       # (B, H, W) bool

        return yhat, q, mask_valid

    # ── KL-Rectification + L_adapt (Algorithm 1, Lines 17–20) ───────────────

    def compute_rectified_loss(
        self,
        student_logits_u: torch.Tensor,
        teacher_probs_q: torch.Tensor,
        pseudo_labels: torch.Tensor,
        mask_valid: torch.Tensor,
    ) -> torch.Tensor:
        """
        KL-rectified Pseudo-Label Loss (Algorithm 1, Lines 17–20).

        Schritte:
            1. p_s = softmax(student_logits_u)              [Student-Probs]
            2. KL = sum_c( p_t * log(p_t / p_s) )          [KL(p_t || p_s) per Pixel]
            3. w = exp(-KL)                                 [Line 19: Gewicht ∈ (0,1]]
            4. L_adapt = mean( w * CE(p_s, yhat) )          [Line 20, nur valid pixels]

        Wenn use_kl_rectification=False (WSMT-Modus):
            - KL wird nicht berechnet, w = 1 für alle Pixel

        Wenn use_adaptive_threshold=False (WSMT-Modus):
            - mask_valid wird ignoriert (alle Pixel als gültig behandelt)

        Parameter
        ---------
        student_logits_u : (B, C, H, W) – rohe Logits des Students auf unlabeled Daten
        teacher_probs_q  : (B, C, H, W) – Softmax-Ausgabe des Teachers (q aus generate_pseudo_labels)
        pseudo_labels    : (B, H, W) int64 – Hard Pseudo-Labels (yhat)
        mask_valid       : (B, H, W) bool – Gültigkeitsmaske aus generate_pseudo_labels

        Rückgabe
        --------
        L_adapt : Skalar-Tensor – gewichteter CE-Loss auf ungelabelten Daten
        """
        eps = 1e-7

        # Student-Probs aus Logits
        p_s = F.softmax(student_logits_u, dim=1)             # (B, C, H, W)

        # WSMT-Modus: keine KL-Gewichtung, alle Pixel gültig
        if not self.config.use_kl_rectification:
            w = torch.ones(student_logits_u.shape[0],
                           student_logits_u.shape[2],
                           student_logits_u.shape[3],
                           device=student_logits_u.device)   # (B, H, W)
        else:
            # KL(p_t || p_s) per Pixel: sum_c p_t * log(p_t / p_s)   [Line 18]
            p_t = teacher_probs_q.clamp(eps, 1.0)
            p_s_clamped = p_s.clamp(eps, 1.0)
            kl = (p_t * torch.log(p_t / p_s_clamped)).sum(dim=1)    # (B, H, W)
            w = torch.exp(-kl)                                        # (B, H, W)

        # WSMT-Modus: Threshold-Maske ignorieren → alle Pixel gültig
        if not self.config.use_adaptive_threshold:
            mask = torch.ones_like(mask_valid)
        else:
            mask = mask_valid                                         # (B, H, W) bool

        # CE(p_s, yhat) per Pixel: -log(p_s[predicted_class])
        p_s_clamped = p_s.clamp(eps, 1.0)
        # gather: Wahrscheinlichkeit der Pseudo-Label-Klasse pro Pixel
        pseudo_labels_idx = pseudo_labels.unsqueeze(1)                # (B, 1, H, W)
        p_s_yl = p_s_clamped.gather(1, pseudo_labels_idx).squeeze(1) # (B, H, W)
        ce_per_pixel = -torch.log(p_s_yl)                            # (B, H, W)

        # Gewichteter Loss, nur über gültige Pixel mitteln
        weighted = w * ce_per_pixel                                   # (B, H, W)

        n_valid = mask.float().sum().clamp(min=1.0)
        L_adapt = (weighted * mask.float()).sum() / n_valid

        return L_adapt
