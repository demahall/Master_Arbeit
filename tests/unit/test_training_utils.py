"""
T-APMT-05: training_utils Unit-Tests
======================================
Testet compute_seg_loss, cosine_lr, save_checkpoint, load_checkpoint.
Regression-Test: compute_seg_loss muss identische Werte liefern wie die
ursprüngliche seg_loss-Implementierung aus training.py.
"""

import math
import tempfile
import torch
from pathlib import Path

from Yang_Algorithmus.pipeline.training_utils import compute_seg_loss, cosine_lr, save_checkpoint, load_checkpoint


# ===========================================================================
# Referenz-Implementierung (original aus training.py vor Refaktor)
# ===========================================================================

def _ref_bce(pred, target):
    eps = 1e-7
    pred = pred.clamp(eps, 1.0 - eps)
    return -(target * torch.log(pred) + (1 - target) * torch.log(1 - pred)).mean()

def _ref_dice(pred, target):
    eps = 1e-7
    inter = (pred * target).sum(dim=(-2, -1))
    union = pred.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    return (1.0 - (2.0 * inter + eps) / (union + eps)).mean()

def _ref_seg_loss(pred, target):
    cage_pred = pred[:, 1, :, :]
    cage_gt   = target.float()
    l_bce  = _ref_bce(cage_pred, cage_gt)
    l_dice = _ref_dice(cage_pred, cage_gt)
    return l_bce + l_dice, l_bce, l_dice


# ===========================================================================
# T-APMT-05 Tests
# ===========================================================================

def test_compute_seg_loss_matches_manual():
    """T-APMT-05 Test 1: compute_seg_loss stimmt mit manueller BCE + Dice überein."""
    print("=" * 60)
    print("  T-APMT-05 Test 1: compute_seg_loss == manuelle Berechnung")
    print("=" * 60)

    torch.manual_seed(42)
    B, H, W = 2, 64, 64
    pred   = torch.sigmoid(torch.randn(B, 2, H, W))   # [B,2,H,W] in [0,1]
    target = torch.randint(0, 2, (B, H, W))            # [B,H,W] {0,1}

    total, l_bce, l_dice = compute_seg_loss(pred, target)

    # Manuell
    cage_pred = pred[:, 1, :, :]
    cage_gt   = target.float()

    eps = 1e-7
    p = cage_pred.clamp(eps, 1.0 - eps)
    manual_bce  = -(cage_gt * torch.log(p) + (1 - cage_gt) * torch.log(1 - p)).mean()
    inter       = (p * cage_gt).sum(dim=(-2, -1))
    union       = p.sum(dim=(-2, -1)) + cage_gt.sum(dim=(-2, -1))
    manual_dice = (1.0 - (2.0 * inter + eps) / (union + eps)).mean()
    manual_total = manual_bce + manual_dice

    print(f"  compute_seg_loss:  total={total:.6f}  bce={l_bce:.6f}  dice={l_dice:.6f}")
    print(f"  manual:            total={manual_total:.6f}  bce={manual_bce:.6f}  dice={manual_dice:.6f}")

    assert torch.allclose(l_bce,  manual_bce,  atol=1e-6), f"BCE mismatch: {l_bce:.8f} vs {manual_bce:.8f}"
    assert torch.allclose(l_dice, manual_dice, atol=1e-6), f"Dice mismatch: {l_dice:.8f} vs {manual_dice:.8f}"
    assert torch.allclose(total,  manual_total, atol=1e-6), f"Total mismatch"
    print("  -> PASS\n")


def test_compute_seg_loss_regression():
    """T-APMT-05 Test 2: Regressions-Test – identische Werte wie Original seg_loss."""
    print("=" * 60)
    print("  T-APMT-05 Test 2: Regressions-Test vs. Original seg_loss")
    print("=" * 60)

    torch.manual_seed(7)
    B, H, W = 3, 128, 128
    pred   = torch.sigmoid(torch.randn(B, 2, H, W))
    target = torch.randint(0, 2, (B, H, W))

    new_total, new_bce, new_dice = compute_seg_loss(pred, target)
    ref_total, ref_bce, ref_dice = _ref_seg_loss(pred, target)

    print(f"  compute_seg_loss: total={new_total:.8f}  bce={new_bce:.8f}  dice={new_dice:.8f}")
    print(f"  original seg_loss:  total={ref_total:.8f}  bce={ref_bce:.8f}  dice={ref_dice:.8f}")

    assert torch.allclose(new_total, ref_total, atol=1e-6), f"Regressions-Fehler total: {new_total} vs {ref_total}"
    assert torch.allclose(new_bce,   ref_bce,   atol=1e-6), f"Regressions-Fehler BCE"
    assert torch.allclose(new_dice,  ref_dice,  atol=1e-6), f"Regressions-Fehler Dice"
    print("  Numerisch identisch OK")
    print("  -> PASS\n")


def test_cosine_lr_formula():
    """T-APMT-05 Test 3: cosine_lr entspricht Gl. 11 – lr(k)=lr0*cos(7πk/16K)."""
    print("=" * 60)
    print("  T-APMT-05 Test 3: cosine_lr == Gl. 11")
    print("=" * 60)

    lr0, K = 0.001, 600

    for k in [0, 1, 100, 300, 599]:
        expected = lr0 * math.cos(7.0 * math.pi * k / (16.0 * K))
        got      = cosine_lr(lr0, k, K)
        print(f"  k={k:3d}: erwartet={expected:.8f}  got={got:.8f}")
        assert abs(got - expected) < 1e-12, f"Abweichung bei k={k}: {got} vs {expected}"

    # k=0: cos(0)=1 → lr = lr0
    assert abs(cosine_lr(lr0, 0, K) - lr0) < 1e-12, "k=0 muss lr0 ergeben"
    print("  -> PASS\n")


def test_save_load_checkpoint_roundtrip():
    """T-APMT-05 Test 4: save_checkpoint / load_checkpoint – Roundtrip."""
    print("=" * 60)
    print("  T-APMT-05 Test 4: save/load Checkpoint Roundtrip")
    print("=" * 60)

    payload = {
        'epoch':     42,
        'val_loss':  0.1234,
        'model':     {'weight': torch.tensor([1.0, 2.0, 3.0])},
        'optimizer': {'lr': 0.001},
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / 'test.pt'
        save_checkpoint(path, **payload)
        assert path.exists(), "Checkpoint-Datei nicht erstellt"

        ckpt = load_checkpoint(path, device=torch.device('cpu'))

        assert ckpt['epoch'] == 42
        assert abs(ckpt['val_loss'] - 0.1234) < 1e-6
        assert torch.allclose(ckpt['model']['weight'], torch.tensor([1.0, 2.0, 3.0]))
        print(f"  epoch:    {ckpt['epoch']} OK")
        print(f"  val_loss: {ckpt['val_loss']:.4f} OK")
        print(f"  model:    {ckpt['model']['weight'].tolist()} OK")

    print("  -> PASS\n")


def test_save_checkpoint_flexible_keys():
    """T-APMT-05 Test 5: save_checkpoint akzeptiert beliebige Keys (APMT-Erweiterung)."""
    print("=" * 60)
    print("  T-APMT-05 Test 5: Flexible Keys fuer APMT-Checkpoint")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / 'apmt.pt'
        save_checkpoint(
            path,
            student_state_dict={'w': torch.zeros(3)},
            teacher_state_dict={'w': torch.ones(3)},
            optimizer_state_dict={'lr': 0.001},
            threshold_state={'tau_t': 0.5, 'p_c_t': torch.tensor([0.5, 0.5])},
            iteration=100,
            epoch=5,
            best_teacher_iou=0.82,
        )
        ckpt = load_checkpoint(path)

        assert ckpt['iteration'] == 100
        assert ckpt['epoch'] == 5
        assert abs(ckpt['best_teacher_iou'] - 0.82) < 1e-6
        assert torch.allclose(ckpt['teacher_state_dict']['w'], torch.ones(3))
        print(f"  APMT-Checkpoint: {list(ckpt.keys())}")

    print("  -> PASS\n")


if __name__ == '__main__':
    print("=" * 60)
    print("  T-APMT-05: training_utils Tests")
    print("=" * 60)

    test_compute_seg_loss_matches_manual()
    test_compute_seg_loss_regression()
    test_cosine_lr_formula()
    test_save_load_checkpoint_roundtrip()
    test_save_checkpoint_flexible_keys()

    print("=" * 60)
    print("  Alle T-APMT-05 Tests bestanden.")
    print("=" * 60)
