"""
verify_dataflow.py - T-APMT-15: Data Flow End-to-End Verifikation
==================================================================
Prueft den vollstaendigen Datenfluss des APMT-Pipelines von DataLoader
bis zum Inferenz-CSV, ohne echte Bearing-Bilder oder Holland .mat zu benoetigen.

Abgedeckte Pfade :
  [S1] Source DataLoader: CageBearingDataset -> DataLoader_l (labeled)
  [S2] Target DataLoader: UnlabeledCageDataset -> DataLoader_u (unlabeled)
  [S3] Training-Schritt: Algorithm 1 Mini-Batch (Student + Teacher + Loss + Backprop)
  [S4] EMA Teacher-Update: Teacher-Parameter aendern sich korrekt
  [S5] Checkpoint: APMT save/reload + supervised Backward-Compat
  [S6] Inferenz: Teacher-Checkpoint -> _load_model_from_checkpoint -> Centroid-CSV
  [S7] eval_mode: validate_apmt_preconditions mit/ohne target .mat

Aufruf:
    python Yang_Algorithmus/verify_dataflow.py

Exit-Code: 0 wenn alle Checks bestanden, 1 bei mindestens einem FAIL.
"""

import csv
import sys
import tempfile
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# Stub GUI module (OpenCV-Fenster beim Crop-Confirm)
for _name in ('Yang_Algorithmus.tools.crop_selector',):
    if _name not in sys.modules:
        m = types.ModuleType(_name)
        m.confirm_crop            = lambda *a, **kw: True
        m.load_crop_for_recording = lambda *a, **kw: (None, None)
        sys.modules[_name] = m

from Yang_Algorithmus.pipeline.model import SAMUNet, MeanTeacherWrapper
from Yang_Algorithmus.config import TrainConfig
from Yang_Algorithmus.pipeline.training_apmt import (APMTTrainer, strong_augment,
                                                      weak_augment, inverse_transform)
from Yang_Algorithmus.pipeline.training_utils import compute_seg_loss, save_checkpoint, load_checkpoint
from Yang_Algorithmus.tools.mittelpunkt_csv import _load_model_from_checkpoint

# ── Konstanten ────────────────────────────────────────────────────────────────
IMG_SIZE = 64     # Klein fuer Speed; echte Pipeline nutzt 512
BASE     = 4      # SAMUNet base-Kanaele (klein fuer Speed)
C        = 2
B_L      = 2      # Labeled-Batch-Groesse
B_U      = 2      # Unlabeled-Batch-Groesse
DEVICE   = torch.device('cpu')

torch.manual_seed(0)
np.random.seed(0)

N_PASS = 0
N_FAIL = 0


def check(label: str, ok: bool, detail: str = '') -> None:
    global N_PASS, N_FAIL
    marker = '[OK]  ' if ok else '[FAIL]'
    print(f"  {marker} {label}")
    if detail:
        print(f"         {detail}")
    if ok:
        N_PASS += 1
    else:
        N_FAIL += 1


# ── Hilfsfunktionen fuer synthetische Testdaten ───────────────────────────────

def _write_tif(path: Path, size: int = IMG_SIZE) -> None:
    """Schreibt ein synthetisches RGB-Bild als TIF-Datei."""
    img = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    ok = cv2.imwrite(str(path), img)
    if not ok:
        raise RuntimeError(f"cv2.imwrite fehlgeschlagen: {path}")


def _write_mask_png(path: Path, size: int = IMG_SIZE) -> None:
    """Schreibt eine binare Ringmaske als PNG."""
    mask = np.zeros((size, size), dtype=np.uint8)
    # Kaefig als Ring-Annulus (weiss)
    cx, cy, r_out, r_in = size // 2, size // 2, size // 3, size // 6
    for y in range(size):
        for x in range(size):
            d = ((x - cx)**2 + (y - cy)**2) ** 0.5
            if r_in <= d <= r_out:
                mask[y, x] = 255
    cv2.imwrite(str(path), mask)


def _write_metadata_csv(path: Path, stems: list) -> None:
    """Schreibt eine minimale metadata.csv mit flag='OK' fuer alle Frames."""
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['filename', 'frame_nr',
                    'cx_inner', 'cy_inner', 'a_inner', 'b_inner', 'alpha_inner',
                    'cx_outer', 'cy_outer', 'a_outer', 'b_outer', 'alpha_outer',
                    'flag', 'problem'])
        for i, stem in enumerate(stems):
            cx, cy = IMG_SIZE // 2, IMG_SIZE // 2
            w.writerow([stem, i + 1,
                        cx, cy, 10, 8, 0.0,
                        cx, cy, 20, 16, 0.0,
                        'OK', ''])


def _create_recording(base: Path, name: str,
                       n_frames: int = 4) -> tuple:
    """
    Erstellt eine synthetische Aufnahme-Verzeichnisstruktur:
      base/tif/<name>/frame_NNN.tif
      base/masks/<name>/masks/frame_NNN_mask.png
      base/masks/<name>/metadata.csv

    Gibt (tif_dir, mask_root) zurueck.
    """
    tif_dir  = base / 'tif'  / name
    mask_root = base / 'masks'
    mask_dir  = mask_root / name / 'masks'

    tif_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    stems = [f'frame_{i+1:03d}' for i in range(n_frames)]

    for stem in stems:
        _write_tif(tif_dir / f'{stem}.tif')
        _write_mask_png(mask_dir / f'{stem}_mask.png')

    _write_metadata_csv(mask_root / name / 'metadata.csv', stems)
    return tif_dir, mask_root


# ============================================================================
print("=" * 70)
print("  T-APMT-15: Data Flow End-to-End Verifikation")
print("=" * 70)

# ============================================================================
print("\n[S1] Source DataLoader: CageBearingDataset -> DataLoader_l")
# ============================================================================

import Yang_Algorithmus.pipeline.dataset as dataset_mod

with tempfile.TemporaryDirectory() as _tmp:
    tmp = Path(_tmp)
    REC_SRC = 'test_src_apmt15'
    tif_dir_src, mask_root_src = _create_recording(tmp, REC_SRC, n_frames=6)

    # Patch MASK_DIR im dataset-Modul damit die Dataset-Klasse temp-Pfad nutzt
    _orig_mask_dir      = dataset_mod.MASK_DIR
    _orig_base_tif_dir  = dataset_mod.BASE_TIF_DIR
    dataset_mod.MASK_DIR     = mask_root_src
    dataset_mod.BASE_TIF_DIR = tmp / 'tif'

    try:
        from Yang_Algorithmus.pipeline.dataset import CageBearingDataset
        from torch.utils.data import DataLoader

        ds_src = CageBearingDataset(tif_dir_src, image_size=IMG_SIZE, augment=False)

        check(
            "S1.1: CageBearingDataset laed alle OK-Frames",
            len(ds_src) == 6,
            f"len(ds_src) = {len(ds_src)}  (erwartet 6)",
        )

        sample = ds_src[0]
        check(
            "S1.2: Sample enthaelt 'image', 'mask', 'centroid', 'meta'",
            all(k in sample for k in ('image', 'mask', 'centroid', 'meta')),
            f"keys = {list(sample.keys())}",
        )
        check(
            "S1.3: image shape == (3, IMG_SIZE, IMG_SIZE)",
            tuple(sample['image'].shape) == (3, IMG_SIZE, IMG_SIZE),
            f"got {tuple(sample['image'].shape)}",
        )
        check(
            "S1.4: image Werte in [0, 1]",
            sample['image'].min() >= 0 and sample['image'].max() <= 1.0,
            f"min={sample['image'].min():.3f}  max={sample['image'].max():.3f}",
        )
        check(
            "S1.5: mask shape == (IMG_SIZE, IMG_SIZE)  dtype=int64",
            tuple(sample['mask'].shape) == (IMG_SIZE, IMG_SIZE)
            and sample['mask'].dtype == torch.int64,
            f"shape={tuple(sample['mask'].shape)}  dtype={sample['mask'].dtype}",
        )
        check(
            "S1.6: mask Werte in {0, 1}",
            set(sample['mask'].unique().tolist()).issubset({0, 1}),
            f"unique={sample['mask'].unique().tolist()}",
        )

        dl_l = DataLoader(ds_src, batch_size=B_L, shuffle=False, num_workers=0)
        batch_l = next(iter(dl_l))
        check(
            "S1.7: DataLoader_l Batch-Format {'image': [B,3,H,W], 'mask': [B,H,W]}",
            tuple(batch_l['image'].shape) == (B_L, 3, IMG_SIZE, IMG_SIZE)
            and tuple(batch_l['mask'].shape) == (B_L, IMG_SIZE, IMG_SIZE),
            f"image={tuple(batch_l['image'].shape)}  "
            f"mask={tuple(batch_l['mask'].shape)}",
        )

    finally:
        dataset_mod.MASK_DIR     = _orig_mask_dir
        dataset_mod.BASE_TIF_DIR = _orig_base_tif_dir

# ============================================================================
print("\n[S2] Target DataLoader: UnlabeledCageDataset -> DataLoader_u")
# ============================================================================

with tempfile.TemporaryDirectory() as _tmp:
    tmp = Path(_tmp)
    REC_TGT = 'test_tgt_apmt15'
    tif_dir_tgt = tmp / 'tif' / REC_TGT
    tif_dir_tgt.mkdir(parents=True)
    for i in range(5):
        _write_tif(tif_dir_tgt / f'frame_{i+1:03d}.tif')

    from Yang_Algorithmus.pipeline.dataset import UnlabeledCageDataset

    ds_tgt = UnlabeledCageDataset(tif_dir_tgt, image_size=IMG_SIZE)

    check(
        "S2.1: UnlabeledCageDataset laed alle TIF-Dateien",
        len(ds_tgt) == 5,
        f"len(ds_tgt) = {len(ds_tgt)}  (erwartet 5)",
    )

    item = ds_tgt[0]
    check(
        "S2.2: __getitem__ gibt Tensor [3, IMG_SIZE, IMG_SIZE] zurueck (kein dict)",
        isinstance(item, torch.Tensor) and tuple(item.shape) == (3, IMG_SIZE, IMG_SIZE),
        f"type={type(item).__name__}  shape={tuple(item.shape)}",
    )

    dl_u = DataLoader(ds_tgt, batch_size=B_U, shuffle=False, num_workers=0)
    batch_u = next(iter(dl_u))
    check(
        "S2.3: DataLoader_u Batch ist Tensor [B, 3, IMG_SIZE, IMG_SIZE]",
        isinstance(batch_u, torch.Tensor)
        and tuple(batch_u.shape) == (B_U, 3, IMG_SIZE, IMG_SIZE),
        f"type={type(batch_u).__name__}  shape={tuple(batch_u.shape)}",
    )
    check(
        "S2.4: Unlabeled-Batch Werte in [0, 1]",
        batch_u.min() >= 0 and batch_u.max() <= 1.0,
        f"min={batch_u.min():.3f}  max={batch_u.max():.3f}",
    )

# ============================================================================
print("\n[S3] Training-Schritt: Algorithm 1 Mini-Batch")
# ============================================================================
# Synthetische Daten (vermeidet 512x512 File-IO fuer den Loop-Test)

cfg_apmt = TrainConfig(
    mode='apmt', source_recording='dummy', target_recording='dummy',
    use_adaptive_threshold=True, use_kl_rectification=True,
    temperature=1.0, alpha_ema=0.999,
    alpha_threshold_1=0.999, alpha_threshold_2=0.999,
    base_channels=BASE, n_classes=C,
)
trainer = APMTTrainer(cfg_apmt, DEVICE)
mt = MeanTeacherWrapper(SAMUNet, in_channels=3, n_classes=C,
                         base=BASE, use_sam=True)

x_l = torch.rand(B_L, 3, IMG_SIZE, IMG_SIZE, requires_grad=False)
y_l = torch.zeros(B_L, IMG_SIZE, IMG_SIZE, dtype=torch.long)
y_l[:, IMG_SIZE//4:3*IMG_SIZE//4, IMG_SIZE//4:3*IMG_SIZE//4] = 1
x_u = torch.rand(B_U, 3, IMG_SIZE, IMG_SIZE)

# Line 10: Strong augment
x_l_s = strong_augment(x_l, sigma=cfg_apmt.sigma_noise)
x_u_s = strong_augment(x_u, sigma=cfg_apmt.sigma_noise)

check(
    "S3.1: strong_augment Ausgabe-Wertebereich in [0, 1]",
    x_l_s.min() >= 0 and x_l_s.max() <= 1.0
    and x_u_s.min() >= 0 and x_u_s.max() <= 1.0,
    f"x_l_s [{x_l_s.min():.3f},{x_l_s.max():.3f}]  "
    f"x_u_s [{x_u_s.min():.3f},{x_u_s.max():.3f}]",
)

# Line 11: Concat
x_s = torch.cat([x_l_s, x_u_s], dim=0)   # [B_L+B_U, 3, H, W]

# Line 12: Student forward + split
mt.student.train()
p_s   = mt.forward_student(x_s)   # sigmoid
p_s_l = p_s[:B_L]
p_s_u = p_s[B_L:]

check(
    "S3.2: Student-Split korrekt: p_s_l=[B_L,C,H,W]  p_s_u=[B_U,C,H,W]",
    tuple(p_s_l.shape) == (B_L, C, IMG_SIZE, IMG_SIZE)
    and tuple(p_s_u.shape) == (B_U, C, IMG_SIZE, IMG_SIZE),
    f"p_s_l={tuple(p_s_l.shape)}  p_s_u={tuple(p_s_u.shape)}",
)

# Line 13: Weak augment x_u -> Teacher -> inverse_transform
x_u_rot, k_list = weak_augment(x_u)
with torch.no_grad():
    p_t_rot = mt.forward_teacher(x_u_rot)
p_t = inverse_transform(p_t_rot, k_list)

check(
    "S3.3: Weak-Augment Roundtrip: inverse_transform(weak_augment(x_u)) == x_u",
    torch.allclose(inverse_transform(x_u_rot, k_list), x_u, atol=1e-5),
    f"max_diff = {(inverse_transform(x_u_rot, k_list) - x_u).abs().max().item():.2e}",
)
check(
    "S3.4: Teacher-Output p_t hat Form [B_U, C, H, W]",
    tuple(p_t.shape) == (B_U, C, IMG_SIZE, IMG_SIZE),
    f"got {tuple(p_t.shape)}",
)

# Line 14: L_seg auf gelabeltem Anteil
L_seg, l_bce, l_dice = compute_seg_loss(p_s_l, y_l)

check(
    "S3.5: L_seg ist endlicher Skalar (labeled path only)",
    L_seg.ndim == 0 and L_seg.isfinite().item() and L_seg.item() >= 0,
    f"L_seg={L_seg.item():.4f}  (BCE={l_bce.item():.4f} + Dice={l_dice.item():.4f})",
)

# Lines 15-20: Pseudo-Labels + L_adapt
p_t_probs = F.softmax(p_t, dim=1)
tau_c = trainer.update_thresholds(p_t_probs)
yhat, q, mask_valid = trainer.generate_pseudo_labels(p_t, tau_c, cfg_apmt.temperature)
L_adapt = trainer.compute_rectified_loss(p_s_u, q, yhat, mask_valid)

check(
    "S3.6: L_adapt ist endlicher Skalar (unlabeled path)",
    L_adapt.ndim == 0 and L_adapt.isfinite().item() and L_adapt.item() >= 0,
    f"L_adapt={L_adapt.item():.4f}",
)

# Line 21: L_total
L_total = L_seg + L_adapt

check(
    "S3.7: L_total = L_seg + L_adapt ist endlich und positiv",
    L_total.isfinite().item() and L_total.item() >= 0,
    f"L_total={L_total.item():.4f}",
)

# Lines 22-23: Backprop (Student only)
import torch.optim as optim
optimizer = optim.SGD(mt.student.parameters(), lr=1e-3, momentum=0.9)
optimizer.zero_grad()
L_total.backward()

student_has_grad = all(
    p.grad is not None for p in mt.student.parameters() if p.requires_grad
)
teacher_has_grad = any(
    p.grad is not None and p.grad.abs().sum() > 0
    for p in mt.teacher.parameters()
)
check(
    "S3.8: Student-Gradienten fliessen nach backward()",
    student_has_grad,
    "Alle Student-Parameter haben Gradienten",
)
check(
    "S3.9: Teacher-Gradienten sind Null (requires_grad=False)",
    not teacher_has_grad,
    "Teacher hat keine Gradienten",
)

optimizer.step()

# ============================================================================
print("\n[S4] EMA Teacher-Update")
# ============================================================================

# Teacher absichtlich weit vom Student entfernen
for p in mt.teacher.parameters():
    p.data.fill_(99.0)

teacher_snap = {n: p.data.clone() for n, p in mt.teacher.named_parameters()}

# Step 0: voller Copy
mt.ema_update(step=0, alpha_ema=0.999)
max_diff_step0 = max(
    (tp - sp).abs().max().item()
    for tp, sp in zip(mt.teacher.parameters(), mt.student.parameters())
)
check(
    "S4.1: ema_update(step=0): Teacher == Student (alpha=0 -> voller Copy)",
    max_diff_step0 < 1e-5,
    f"max |Teacher - Student| = {max_diff_step0:.2e}",
)

# Student etwas veraendern, dann step=100 EMA
for p in mt.student.parameters():
    p.data.add_(torch.randn_like(p) * 0.1)
teacher_before = {n: p.data.clone() for n, p in mt.teacher.named_parameters()}
mt.ema_update(step=100, alpha_ema=0.999)
any_changed = any(
    not torch.equal(teacher_before[n], p.data)
    for n, p in mt.teacher.named_parameters()
)
teacher_not_student = any(
    not torch.allclose(tp, sp, atol=1e-3)
    for tp, sp in zip(mt.teacher.parameters(), mt.student.parameters())
)
check(
    "S4.2: ema_update(step=100): Teacher-Parameter haben sich geaendert",
    any_changed,
    "EMA-Update (alpha=0.99) verschiebt Teacher Richtung Student",
)
check(
    "S4.3: ema_update(step=100): Teacher != Student (noch nicht voll kopiert)",
    teacher_not_student,
    "alpha=0.99 -> partielle Verschiebung, kein voller Copy",
)

# ============================================================================
print("\n[S5] Checkpoint: APMT save/reload + supervised backward-compat")
# ============================================================================

with tempfile.TemporaryDirectory() as _tmp:
    tmp = Path(_tmp)

    # ── APMT Checkpoint ────────────────────────────────────────────────────
    ckpt_path = tmp / 'best_model_apmt.pt'
    save_checkpoint(
        ckpt_path,
        student_state_dict   = mt.student.state_dict(),
        teacher_state_dict   = mt.teacher.state_dict(),
        optimizer_state_dict = optimizer.state_dict(),
        threshold_state      = trainer.threshold_state,
        iteration            = 42,
        epoch                = 5,
        best_teacher_iou     = 0.75,
        config               = {'n_classes': C, 'base_channels': BASE,
                                 'use_sam': True, 'mode': 'apmt'},
    )

    ckpt_loaded = load_checkpoint(ckpt_path, device=DEVICE)
    check(
        "S5.1: APMT Checkpoint enthaelt alle 8 Pflicht-Schluessel",
        all(k in ckpt_loaded for k in (
            'student_state_dict', 'teacher_state_dict', 'optimizer_state_dict',
            'threshold_state', 'iteration', 'epoch', 'best_teacher_iou', 'config',
        )),
        f"keys = {sorted(ckpt_loaded.keys())}",
    )

    # Teacher-Gewichte nach Reload
    mt2 = MeanTeacherWrapper(SAMUNet, in_channels=3, n_classes=C,
                              base=BASE, use_sam=True)
    mt2.teacher.load_state_dict(ckpt_loaded['teacher_state_dict'])
    teacher_match = all(
        torch.equal(tp, ref)
        for tp, ref in zip(mt2.teacher.parameters(), mt.teacher.parameters())
    )
    check(
        "S5.2: Nach Reload: Teacher-Gewichte identisch zum Original",
        teacher_match,
        "load_state_dict('teacher_state_dict') reproduziert Teacher exakt",
    )

    # threshold_state runden-trip
    trainer2 = APMTTrainer(cfg_apmt, DEVICE)
    trainer2.load_threshold_state(ckpt_loaded['threshold_state'])
    tau_match  = abs(trainer2.tau_t - trainer.tau_t) < 1e-7
    p_c_match  = torch.allclose(trainer2.p_c_t, trainer.p_c_t)
    check(
        "S5.3: threshold_state (tau_t, p_c_t) identisch nach Reload",
        tau_match and p_c_match,
        f"tau_t: {trainer.tau_t:.6f} vs {trainer2.tau_t:.6f}  "
        f"p_c_t: {trainer.p_c_t.tolist()} vs {trainer2.p_c_t.tolist()}",
    )

    # ── Supervised Checkpoint (backward-compat) ────────────────────────────
    # Muss mit denselben Defaults wie _load_model_from_checkpoint erstellt werden:
    # SupervisedTrainConfig().in_channels=3, n_classes=2, base_channels=16
    from Yang_Algorithmus.pipeline.training import TrainConfig as SupervisedTrainConfig
    sup_cfg   = SupervisedTrainConfig()
    model_sup = SAMUNet(in_channels=sup_cfg.in_channels,
                        n_classes=sup_cfg.n_classes,
                        base=sup_cfg.base_channels)
    sup_ckpt_path = tmp / 'best_model_supervised.pt'
    save_checkpoint(
        sup_ckpt_path,
        model    = model_sup.state_dict(),
        epoch    = 99,
        val_loss = 0.0456,
    )

    loaded_model, info = _load_model_from_checkpoint(sup_ckpt_path, DEVICE)
    sup_weights_match = all(
        torch.equal(lp, rp)
        for lp, rp in zip(loaded_model.parameters(), model_sup.parameters())
    )
    check(
        "S5.4: Supervised Checkpoint: Gewichte korrekt geladen (backward-compat)",
        sup_weights_match and 'Supervised' in info,
        f"weights_match={sup_weights_match}  info={info!r}",
    )

    # ── APMT Checkpoint via _load_model_from_checkpoint ───────────────────
    loaded_teacher, info_apmt = _load_model_from_checkpoint(ckpt_path, DEVICE)
    apmt_weights_match = all(
        torch.equal(lp, rp)
        for lp, rp in zip(loaded_teacher.parameters(), mt.teacher.parameters())
    )
    check(
        "S5.5: APMT Checkpoint: Teacher-Gewichte via _load_model korrekt",
        apmt_weights_match and 'APMT' in info_apmt,
        f"weights_match={apmt_weights_match}  info={info_apmt!r}",
    )
    check(
        "S5.6: Geladenes Modell ist in eval()-Modus",
        not loaded_teacher.training,
        f"training={loaded_teacher.training}",
    )

# ============================================================================
print("\n[S6] Inferenz: Teacher-Checkpoint -> _load_model -> centroid CSV")
# ============================================================================

with tempfile.TemporaryDirectory() as _tmp:
    tmp = Path(_tmp)

    # Checkpoint speichern
    inf_ckpt = tmp / 'inference_ckpt.pt'
    inf_model = SAMUNet(in_channels=3, n_classes=C, base=BASE, use_sam=True)
    save_checkpoint(
        inf_ckpt,
        teacher_state_dict = inf_model.state_dict(),
        student_state_dict = inf_model.state_dict(),
        epoch=1, best_teacher_iou=0.5, iteration=0,
        threshold_state={'tau_t': 0.5, 'p_c_t': [0.5, 0.5]},
        config={'n_classes': C, 'base_channels': BASE, 'use_sam': True},
    )

    # TIF-Dateien fuer Inferenz
    inf_tif_dir = tmp / 'tif' / 'inference_rec'
    inf_tif_dir.mkdir(parents=True)
    for i in range(3):
        _write_tif(inf_tif_dir / f'frame_{i+1:03d}.tif')

    # Modell laden und vorwaerts-Pass
    inf_loaded, inf_info = _load_model_from_checkpoint(inf_ckpt, DEVICE)
    x_inf = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        out = inf_loaded(x_inf)
    check(
        "S6.1: Teacher-Checkpoint -> Modell in eval() + forward-Pass erfolgreich",
        not inf_loaded.training and tuple(out.shape) == (1, C, IMG_SIZE, IMG_SIZE),
        f"training={inf_loaded.training}  out={tuple(out.shape)}",
    )
    check(
        "S6.2: Modell-Ausgabe ist Sigmoid (Werte in [0, 1])",
        out.min() >= 0 and out.max() <= 1.0,
        f"min={out.min():.4f}  max={out.max():.4f}",
    )

    # Vollstaendige run_inference Pipeline (kleines image_size=64)
    from Yang_Algorithmus.tools.mittelpunkt_csv import run_inference
    out_csv = tmp / 'inference_results.csv'
    n_ok, n_empty = run_inference(
        recording_dir   = inf_tif_dir,
        checkpoint_path = inf_ckpt,
        output_csv      = out_csv,
        image_size      = IMG_SIZE,
        batch_size      = 2,
        num_workers     = 0,    # Windows: num_workers=0 in Tests
        crop_config     = None,
    )
    check(
        "S6.3: run_inference schreibt Centroid-CSV",
        out_csv.exists(),
        f"CSV: {out_csv}",
    )
    check(
        "S6.4: CSV enthaelt korrekte Spalten (filename, frame_nr, x_center, y_center)",
        out_csv.exists() and all(
            col in out_csv.read_text(encoding='utf-8').splitlines()[0]
            for col in ('filename', 'frame_nr', 'x_center', 'y_center')
        ),
        f"Header: {out_csv.read_text(encoding='utf-8').splitlines()[0] if out_csv.exists() else 'FEHLT'}",
    )
    check(
        "S6.5: CSV enthaelt 3 Daten-Zeilen (3 TIF-Dateien)",
        out_csv.exists()
        and len(out_csv.read_text(encoding='utf-8').strip().splitlines()) == 4,  # 1 Header + 3 Daten
        f"Zeilen (inkl. Header): "
        f"{len(out_csv.read_text(encoding='utf-8').strip().splitlines()) if out_csv.exists() else 0}",
    )

# ============================================================================
print("\n[S7] eval_mode: validate_apmt_preconditions")
# ============================================================================

from Yang_Algorithmus.run import validate_apmt_preconditions

with tempfile.TemporaryDirectory() as _tmp:
    tmp = Path(_tmp)

    def _make_rec_with_mat(base, name):
        d = base / name
        eval_dir = d / 'Evaluation' / 'Data'
        eval_dir.mkdir(parents=True)
        (eval_dir / 'evalParam.mat').write_bytes(b'')
        return d

    src_dir = _make_rec_with_mat(tmp, 'src_rec')
    tgt_with_mat = _make_rec_with_mat(tmp, 'tgt_with_mat')
    tgt_no_mat   = tmp / 'tgt_no_mat'
    tgt_no_mat.mkdir()

    # Test A: Source .mat fehlt -> SystemExit
    src_no_mat = tmp / 'src_no_mat'
    src_no_mat.mkdir()
    cfg_v = TrainConfig(mode='apmt', source_recording='s', target_recording='t')
    exited = False
    try:
        validate_apmt_preconditions(src_no_mat, tgt_no_mat, cfg_v,
                                    mask_root=tmp / 'masks')
    except SystemExit:
        exited = True
    check(
        "S7.1: Fehlendes source .mat -> SystemExit (kein GPU-Zugriff)",
        exited,
        "SystemExit korrekt ausgeloest",
    )

    # Test B: Source .mat vorhanden, Target .mat fehlt -> qualitative
    cfg_b = TrainConfig(mode='apmt', source_recording='s', target_recording='t')
    result_b = validate_apmt_preconditions(
        src_dir, tgt_no_mat, cfg_b, mask_root=tmp / 'masks')
    check(
        "S7.2: Source .mat OK + fehlendes target .mat -> eval_mode='qualitative'",
        result_b == 'qualitative' and cfg_b.eval_mode == 'qualitative',
        f"result={result_b!r}  cfg.eval_mode={cfg_b.eval_mode!r}",
    )

    # Test C: Beide .mat vorhanden -> quantitative
    cfg_c = TrainConfig(mode='apmt', source_recording='s', target_recording='t')
    result_c = validate_apmt_preconditions(
        src_dir, tgt_with_mat, cfg_c, mask_root=tmp / 'masks')
    check(
        "S7.3: Beide .mat vorhanden -> eval_mode='quantitative'",
        result_c == 'quantitative' and cfg_c.eval_mode == 'quantitative',
        f"result={result_c!r}  cfg.eval_mode={cfg_c.eval_mode!r}",
    )

# ============================================================================
print()
print("=" * 70)
n_total = N_PASS + N_FAIL
print(f"  Ergebnis: {N_PASS} PASS  /  {N_FAIL} FAIL  (von {n_total} Checks)")
print("=" * 70)

if N_FAIL > 0:
    sys.exit(1)
