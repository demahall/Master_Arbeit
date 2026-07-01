"""
T-APMT-13: mittelpunkt_csv._load_model_from_checkpoint Tests
=============================================================
Prueft backward-kompatibles Laden von supervised-Checkpoints
und korrektes Laden von APMT Teacher-Gewichten.

Keine echten .tif-Bilder oder GUI-Aufrufe noetig.
"""

import sys
import types
import tempfile
from pathlib import Path

import torch
import numpy as np

# Stub GUI-abhaengige Module (OpenCV-Fenster beim Crop-Confirm)
for _name in ('Yang_Algorithmus.tools.crop_selector',):
    if _name not in sys.modules:
        m = types.ModuleType(_name)
        m.confirm_crop            = lambda *a, **kw: True
        m.load_crop_for_recording = lambda *a, **kw: (None, None)
        sys.modules[_name] = m

from Yang_Algorithmus.tools.mittelpunkt_csv import _load_model_from_checkpoint
from Yang_Algorithmus.pipeline.model import SAMUNet, MeanTeacherWrapper


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------

def _save_supervised_checkpoint(path: Path, n_classes: int = 2,
                                 base: int = 16) -> SAMUNet:
    """Speichert einen synthetischen supervised-Checkpoint (Schluessel 'model')."""
    model = SAMUNet(in_channels=3, n_classes=n_classes, base=base, use_sam=True)
    torch.save({
        'model':    model.state_dict(),
        'epoch':    42,
        'val_loss': 0.1234,
    }, str(path))
    return model


def _save_apmt_checkpoint(path: Path, n_classes: int = 2,
                           base: int = 16, use_sam: bool = True) -> MeanTeacherWrapper:
    """Speichert einen synthetischen APMT-Checkpoint mit Teacher-Gewichten."""
    mt = MeanTeacherWrapper(SAMUNet, in_channels=3, n_classes=n_classes,
                            base=base, use_sam=use_sam)
    cfg_dict = {
        'n_classes':     n_classes,
        'base_channels': base,
        'use_sam':       use_sam,
        'mode':          'apmt',
    }
    torch.save({
        'student_state_dict':  mt.student.state_dict(),
        'teacher_state_dict':  mt.teacher.state_dict(),
        'optimizer_state_dict': {},
        'threshold_state':     {'tau_t': 0.5, 'p_c_t': [0.5, 0.5]},
        'iteration':           500,
        'epoch':               10,
        'best_teacher_iou':    0.8765,
        'config':              cfg_dict,
    }, str(path))
    return mt


def _params_equal(model_a: torch.nn.Module,
                  model_b: torch.nn.Module) -> bool:
    """True wenn alle Parameter identisch sind."""
    for (na, pa), (nb, pb) in zip(
            model_a.named_parameters(), model_b.named_parameters()):
        if not torch.equal(pa, pb):
            return False
    return True


# ===========================================================================
# T-APMT-13 Tests
# ===========================================================================

def test_loads_supervised_checkpoint_backward_compat():
    """T-APMT-13 Test 1: supervised Checkpoint ('model') wird korrekt geladen."""
    print("=" * 60)
    print("  T-APMT-13 Test 1: supervised Checkpoint backward compat")
    print("=" * 60)

    device = torch.device('cpu')

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / 'best_model.pt'
        ref_model = _save_supervised_checkpoint(ckpt_path, n_classes=2, base=16)

        model, info = _load_model_from_checkpoint(ckpt_path, device)

    # Modell-Typ und Eval-Modus
    assert isinstance(model, SAMUNet), f"Erwartet SAMUNet, got {type(model)}"
    assert not model.training, "Modell sollte in eval()-Modus sein"

    # Gewichte identisch mit Original
    assert _params_equal(model, ref_model), \
        "Geladene Gewichte stimmen nicht mit Original ueberein"

    # Info-String enthaelt 'Supervised' und Epochenzahl
    assert 'Supervised' in info, f"Info-String falsch: {info!r}"
    assert '42' in info,         f"Epoche fehlt im Info-String: {info!r}"

    print(f"  model type : {type(model).__name__}")
    print(f"  training   : {model.training}")
    print(f"  info       : {info}")
    print("  -> PASS\n")


def test_loads_apmt_checkpoint_teacher_weights():
    """T-APMT-13 Test 2: APMT Checkpoint laedt Teacher-Gewichte korrekt."""
    print("=" * 60)
    print("  T-APMT-13 Test 2: APMT Checkpoint laedt Teacher-Gewichte")
    print("=" * 60)

    device = torch.device('cpu')

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / 'best_model.pt'
        ref_mt    = _save_apmt_checkpoint(ckpt_path, n_classes=2, base=16,
                                          use_sam=True)

        model, info = _load_model_from_checkpoint(ckpt_path, device)

    # Modell-Typ und Eval-Modus
    assert isinstance(model, SAMUNet), f"Erwartet SAMUNet, got {type(model)}"
    assert not model.training, "Modell sollte in eval()-Modus sein"

    # Gewichte identisch mit Teacher (nicht Student)
    assert _params_equal(model, ref_mt.teacher), \
        "Geladene Gewichte stimmen nicht mit Teacher ueberein"

    # Info-String enthaelt 'APMT' und IoU-Wert
    assert 'APMT' in info,   f"Info-String falsch: {info!r}"
    assert '0.8765' in info, f"best_teacher_iou fehlt: {info!r}"

    print(f"  model type : {type(model).__name__}")
    print(f"  training   : {model.training}")
    print(f"  info       : {info}")
    print("  -> PASS\n")


def test_apmt_checkpoint_use_sam_false():
    """T-APMT-13 Test 3: APMT Checkpoint mit use_sam=False erzeugt korrektes Modell."""
    print("=" * 60)
    print("  T-APMT-13 Test 3: APMT Checkpoint use_sam=False")
    print("=" * 60)

    device = torch.device('cpu')

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / 'best_model_nosam.pt'
        _save_apmt_checkpoint(ckpt_path, n_classes=2, base=16, use_sam=False)

        model, info = _load_model_from_checkpoint(ckpt_path, device)

    assert isinstance(model, SAMUNet)
    assert not model.use_sam, \
        f"Erwartet use_sam=False, got use_sam={model.use_sam}"

    # Parameterzahl: use_sam=False < use_sam=True
    n_nosam = sum(p.numel() for p in model.parameters())
    ref_sam = SAMUNet(in_channels=3, n_classes=2, base=16, use_sam=True)
    n_sam   = sum(p.numel() for p in ref_sam.parameters())
    assert n_nosam < n_sam, \
        f"use_sam=False sollte weniger Parameter haben ({n_nosam} vs {n_sam})"

    print(f"  use_sam=False params: {n_nosam:,}")
    print(f"  use_sam=True  params: {n_sam:,}")
    print(f"  info: {info}")
    print("  -> PASS\n")


if __name__ == '__main__':
    print("=" * 60)
    print("  T-APMT-13: mittelpunkt_csv Checkpoint-Lade Tests")
    print("=" * 60)

    test_loads_supervised_checkpoint_backward_compat()
    test_loads_apmt_checkpoint_teacher_weights()
    test_apmt_checkpoint_use_sam_false()

    print("=" * 60)
    print("  Alle T-APMT-13 Tests bestanden.")
    print("=" * 60)
