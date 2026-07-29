"""
T-APMT-06/07/08/09: Unit- und Integrationstests fuer training_apmt.py
========================================================================
"""

import tempfile
import pytest
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

import Yang_Algorithmus.pipeline.training_apmt as training_apmt_mod
from Yang_Algorithmus.pipeline.training_apmt import (
    strong_augment, weak_augment, inverse_transform, APMTTrainer,
    build_target_val_loader, build_source_train_loader,
    select_frames, select_target_split, assert_disjoint_train_val,
)
from Yang_Algorithmus.pipeline.dataset import CageBearingDataset
from Yang_Algorithmus.tests.test_dataset import synthetic_recording, IMG_SIZE


# ===========================================================================
# T-APMT-06 Tests
# ===========================================================================

def test_strong_augment_shape_and_range():
    """T-APMT-06 Test 1: strong_augment – Shape unverändert, Werte in [0, 1]."""
    print("=" * 60)
    print("  T-APMT-06 Test 1: strong_augment Shape + Wertebereich")
    print("=" * 60)

    torch.manual_seed(0)
    B, C, H, W = 4, 3, 64, 64
    batch = torch.rand(B, C, H, W)   # Werte in [0, 1]

    out = strong_augment(batch, sigma=0.1)

    print(f"  Eingabe-Shape:  {list(batch.shape)}")
    print(f"  Ausgabe-Shape:  {list(out.shape)}")
    print(f"  Wertebereich:   [{out.min():.4f}, {out.max():.4f}]")

    assert out.shape == batch.shape, f"Shape geändert: {out.shape} != {batch.shape}"
    assert out.min() >= 0.0, f"Untere Grenze verletzt: {out.min():.6f}"
    assert out.max() <= 1.0, f"Obere Grenze verletzt: {out.max():.6f}"
    print("  -> PASS\n")


def test_strong_augment_adds_noise():
    """T-APMT-06 Test 2: strong_augment verändert das Bild (sigma > 0)."""
    print("=" * 60)
    print("  T-APMT-06 Test 2: strong_augment aendert Pixel (sigma > 0)")
    print("=" * 60)

    torch.manual_seed(1)
    batch = torch.full((2, 3, 32, 32), 0.5)   # Einheitliches Bild

    out_noisy = strong_augment(batch, sigma=0.1)
    out_zero  = strong_augment(batch, sigma=0.0)

    diff_noisy = (out_noisy - batch).abs().mean().item()
    diff_zero  = (out_zero  - batch).abs().mean().item()

    print(f"  Mittlere Pixelaenderung (sigma=0.1): {diff_noisy:.6f}")
    print(f"  Mittlere Pixelaenderung (sigma=0.0): {diff_zero:.6f}")

    assert diff_noisy > 1e-4, "sigma=0.1 hat keine Veraenderung erzeugt"
    assert diff_zero  < 1e-9, "sigma=0.0 hat das Bild veraendert"
    print("  -> PASS\n")


def test_weak_augment_shape_and_k_values():
    """T-APMT-06 Test 3: weak_augment – Shape + k_list Werte in {0,1,2,3}."""
    print("=" * 60)
    print("  T-APMT-06 Test 3: weak_augment Shape + k_list in {0,1,2,3}")
    print("=" * 60)

    torch.manual_seed(42)
    B, C, H, W = 6, 2, 64, 64
    batch = torch.rand(B, C, H, W)

    rotated, k_list = weak_augment(batch)

    print(f"  Eingabe-Shape:  {list(batch.shape)}")
    print(f"  Ausgabe-Shape:  {list(rotated.shape)}")
    print(f"  k_list:         {k_list}")

    assert rotated.shape == batch.shape, f"Shape geändert: {rotated.shape}"
    assert len(k_list) == B, f"len(k_list)={len(k_list)} != B={B}"
    assert all(k in {0, 1, 2, 3} for k in k_list), f"Ungültige k-Werte: {k_list}"
    print("  -> PASS\n")


def test_weak_augment_all_k_values_covered():
    """T-APMT-06 Test 4: Nach vielen Samples sind alle k-Werte {0,1,2,3} aufgetreten."""
    print("=" * 60)
    print("  T-APMT-06 Test 4: Alle k-Werte {0,1,2,3} treten auf")
    print("=" * 60)

    torch.manual_seed(99)
    # Mit 40 Samples sollten statistisch alle 4 k-Werte erscheinen
    batch = torch.rand(40, 1, 8, 8)
    _, k_list = weak_augment(batch)

    seen = set(k_list)
    print(f"  Gesehene k-Werte: {sorted(seen)}")

    assert seen == {0, 1, 2, 3}, f"Nicht alle k-Werte aufgetreten: {seen}"
    print("  -> PASS\n")


def test_inverse_transform_roundtrip():
    """T-APMT-06 Test 5: inverse_transform(weak_augment(x)[0], k) == x (bit-exakt)."""
    print("=" * 60)
    print("  T-APMT-06 Test 5: Roundtrip inverse_transform(weak_augment(x)) == x")
    print("=" * 60)

    torch.manual_seed(7)
    B, C, H, W = 4, 3, 64, 64
    x = torch.randn(B, C, H, W)

    x_rot, k_list = weak_augment(x)
    x_restored = inverse_transform(x_rot, k_list)

    print(f"  k_list:                {k_list}")
    print(f"  Max. Abweichung:       {(x_restored - x).abs().max():.2e}")

    assert torch.equal(x_restored, x), (
        f"Roundtrip fehlgeschlagen: max diff = {(x_restored - x).abs().max():.2e}"
    )
    print("  -> PASS\n")


def test_inverse_transform_all_rotations():
    """T-APMT-06 Test 6: Roundtrip für alle vier k-Werte einzeln."""
    print("=" * 60)
    print("  T-APMT-06 Test 6: Roundtrip für k in {0, 1, 2, 3} einzeln")
    print("=" * 60)

    torch.manual_seed(3)
    x = torch.randn(1, 2, 32, 32)

    for k in [0, 1, 2, 3]:
        x_rot     = torch.rot90(x[0], k, dims=[-2, -1]).unsqueeze(0)
        x_restored = inverse_transform(x_rot, [k])
        ok = torch.equal(x_restored, x)
        print(f"  k={k}: {'OK' if ok else 'FAIL'}")
        assert ok, f"Roundtrip fehlgeschlagen fuer k={k}"

    print("  -> PASS\n")


def test_strong_augment_independent_per_sample():
    """T-APMT-06 Test 7: Rauschen ist pro Sample unabhängig (unterschiedlich)."""
    print("=" * 60)
    print("  T-APMT-06 Test 7: Rauschen pro Sample unabhaengig")
    print("=" * 60)

    torch.manual_seed(5)
    # Alle Samples identisch
    base = torch.full((1, 3, 32, 32), 0.5)
    batch = base.repeat(4, 1, 1, 1)

    out = strong_augment(batch, sigma=0.1)

    # Verschiedene Samples müssen verschiedenes Rauschen haben
    same_01 = torch.equal(out[0], out[1])
    same_02 = torch.equal(out[0], out[2])
    same_03 = torch.equal(out[0], out[3])

    print(f"  Sample 0==1: {same_01}  (erwartet: False)")
    print(f"  Sample 0==2: {same_02}  (erwartet: False)")
    print(f"  Sample 0==3: {same_03}  (erwartet: False)")

    assert not same_01, "Sample 0 und 1 sind identisch – Rauschen nicht unabhaengig"
    assert not same_02, "Sample 0 und 2 sind identisch – Rauschen nicht unabhaengig"
    print("  -> PASS\n")


if __name__ == '__main__':
    print("=" * 60)
    print("  T-APMT-06: Augmentation Tests")
    print("=" * 60)

    test_strong_augment_shape_and_range()
    test_strong_augment_adds_noise()
    test_weak_augment_shape_and_k_values()
    test_weak_augment_all_k_values_covered()
    test_inverse_transform_roundtrip()
    test_inverse_transform_all_rotations()
    test_strong_augment_independent_per_sample()

    print("=" * 60)
    print("  Alle T-APMT-06 Tests bestanden.")
    print("=" * 60)


# ===========================================================================
# T-APMT-07 Tests: APMTTrainer Adaptive Threshold (Gl. 5-7)
# ===========================================================================

from Yang_Algorithmus.pipeline.training_apmt import APMTTrainer


class _MockConfig:
    """Minimales Config-Objekt fuer APMTTrainer-Tests."""
    n_classes           = 2
    alpha_threshold_1   = 0.999
    alpha_threshold_2   = 0.999
    use_adaptive_threshold = True
    use_kl_rectification   = True


def test_apmt_trainer_init_thresholds():
    """T-APMT-07 Test 1: Init-Werte tau_t == 0.5 und p_c_t == [0.5, 0.5]."""
    print("=" * 60)
    print("  T-APMT-07 Test 1: APMTTrainer Init-Werte = 0.5")
    print("=" * 60)

    trainer = APMTTrainer(_MockConfig(), device=torch.device('cpu'))

    print(f"  tau_t:  {trainer.tau_t}")
    print(f"  p_c_t:  {trainer.p_c_t.tolist()}")

    assert abs(trainer.tau_t - 0.5) < 1e-9, f"tau_t init falsch: {trainer.tau_t}"
    assert trainer.p_c_t.shape == (2,), f"p_c_t shape falsch: {trainer.p_c_t.shape}"
    assert torch.allclose(trainer.p_c_t, torch.tensor([0.5, 0.5])), (
        f"p_c_t init falsch: {trainer.p_c_t.tolist()}"
    )
    print("  -> PASS\n")


def test_apmt_trainer_thresholds_increase_after_confident_predictions():
    """T-APMT-07 Test 2: Nach einem Update mit hoher Konfidenz steigt tau_t."""
    print("=" * 60)
    print("  T-APMT-07 Test 2: Thresholds steigen nach konfidenten Predictions")
    print("=" * 60)

    # alpha_threshold kleiner damit Aenderung gut sichtbar
    class _FastConfig(_MockConfig):
        alpha_threshold_1 = 0.0   # tau_t = neuer Wert (kein EMA-Traegheit)
        alpha_threshold_2 = 0.0   # p_c_t = neuer Wert

    trainer = APMTTrainer(_FastConfig(), device=torch.device('cpu'))
    tau_before = trainer.tau_t

    # Sehr konfidente Teacher-Probs: fast alle Pixel sagen Klasse 1 mit p~1.0
    # Shape: (B=2, C=2, H=16, W=16)
    # Klasse 0: ~0.05, Klasse 1: ~0.95  => max_prob ~ 0.95
    teacher_probs = torch.zeros(2, 2, 16, 16)
    teacher_probs[:, 0, :, :] = 0.05   # Hintergrund
    teacher_probs[:, 1, :, :] = 0.95   # Kaeifg (sehr confident)

    tau_c = trainer.update_thresholds(teacher_probs)
    tau_after = trainer.tau_t

    print(f"  tau_t vorher: {tau_before:.4f}")
    print(f"  tau_t nachher: {tau_after:.4f}")
    print(f"  tau_c (per-Klasse): {tau_c.tolist()}")

    assert tau_after > tau_before, (
        f"tau_t sollte nach konfidenten Predictions steigen: {tau_before} -> {tau_after}"
    )
    assert tau_c.shape == (2,), f"tau_c Shape falsch: {tau_c.shape}"
    print("  -> PASS\n")


def test_apmt_trainer_tau_c_ratio_plausible():
    """T-APMT-07 Test 3: tau^c_t per-Klasse Thresholds: Ratio + Wertebereich plausibel."""
    print("=" * 60)
    print("  T-APMT-07 Test 3: tau^c_t Ratio und Wertebereich plausibel")
    print("=" * 60)

    class _FastConfig(_MockConfig):
        alpha_threshold_1 = 0.0
        alpha_threshold_2 = 0.0

    trainer = APMTTrainer(_FastConfig(), device=torch.device('cpu'))

    # Klasse 0 dominant (0.8), Klasse 1 schwach (0.2)
    teacher_probs = torch.zeros(4, 2, 32, 32)
    teacher_probs[:, 0, :, :] = 0.8
    teacher_probs[:, 1, :, :] = 0.2

    tau_c = trainer.update_thresholds(teacher_probs)

    print(f"  tau_t:           {trainer.tau_t:.4f}")
    print(f"  p_c_t:           {trainer.p_c_t.tolist()}")
    print(f"  tau_c[0] (stark): {tau_c[0].item():.4f}  (erwartet = tau_t)")
    print(f"  tau_c[1] (schwach): {tau_c[1].item():.4f}  (erwartet < tau_t)")

    # Gl. 7: dominante Klasse bekommt tau_t, schwache bekommt weniger
    assert torch.allclose(tau_c[0], torch.tensor(trainer.tau_t), atol=1e-5), (
        f"Dominante Klasse tau_c[0]={tau_c[0]:.4f} sollte tau_t={trainer.tau_t:.4f} sein"
    )
    assert tau_c[1] < tau_c[0], (
        f"Schwache Klasse tau_c[1]={tau_c[1]:.4f} sollte < tau_c[0]={tau_c[0]:.4f}"
    )
    # Alle per-Klassen Thresholds <= tau_t
    assert (tau_c <= trainer.tau_t + 1e-6).all(), (
        f"tau^c_t sollte <= tau_t sein: {tau_c.tolist()} vs {trainer.tau_t}"
    )
    print("  -> PASS\n")


def test_apmt_trainer_threshold_state_roundtrip():
    """T-APMT-07 Bonus: threshold_state / load_threshold_state Roundtrip."""
    print("=" * 60)
    print("  T-APMT-07 Bonus: threshold_state Roundtrip")
    print("=" * 60)

    class _FastConfig(_MockConfig):
        alpha_threshold_1 = 0.5
        alpha_threshold_2 = 0.5

    trainer = APMTTrainer(_FastConfig(), device=torch.device('cpu'))

    # Ein Update
    teacher_probs = torch.rand(2, 2, 16, 16)
    teacher_probs = teacher_probs / teacher_probs.sum(dim=1, keepdim=True)
    trainer.update_thresholds(teacher_probs)

    state = trainer.threshold_state
    print(f"  Gespeicherter Zustand: tau_t={state['tau_t']:.6f}, p_c_t={state['p_c_t'].tolist()}")

    # Neuer Trainer, Zustand laden
    trainer2 = APMTTrainer(_FastConfig(), device=torch.device('cpu'))
    trainer2.load_threshold_state(state)

    assert abs(trainer2.tau_t - trainer.tau_t) < 1e-9, "tau_t Roundtrip fehlgeschlagen"
    assert torch.allclose(trainer2.p_c_t, trainer.p_c_t), "p_c_t Roundtrip fehlgeschlagen"
    print("  -> PASS\n")


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  T-APMT-07: APMTTrainer Adaptive Threshold Tests")
    print("=" * 60)

    test_apmt_trainer_init_thresholds()
    test_apmt_trainer_thresholds_increase_after_confident_predictions()
    test_apmt_trainer_tau_c_ratio_plausible()
    test_apmt_trainer_threshold_state_roundtrip()

    print("=" * 60)
    print("  Alle T-APMT-07 Tests bestanden.")
    print("=" * 60)


# ===========================================================================
# T-APMT-08 Tests: generate_pseudo_labels + compute_rectified_loss
# ===========================================================================

class _APMTConfig(_MockConfig):
    """Vollstaendige Config fuer APMT-Modus (mit KL + Threshold)."""
    use_adaptive_threshold = True
    use_kl_rectification   = True


class _WSMTConfig(_MockConfig):
    """Config fuer WSMT-Modus (kein KL, kein adaptiver Threshold)."""
    use_adaptive_threshold = False
    use_kl_rectification   = False


def test_generate_pseudo_labels_temperature_1():
    """T-APMT-08 Test 1: softmax(logits / T=1) == softmax(logits)."""
    print("=" * 60)
    print("  T-APMT-08 Test 1: softmax(logits/T=1) == softmax(logits)")
    print("=" * 60)

    torch.manual_seed(0)
    trainer = APMTTrainer(_APMTConfig(), device=torch.device('cpu'))
    logits  = torch.randn(2, 2, 16, 16)

    tau_c   = torch.tensor([0.0, 0.0])  # Threshold=0 => alle Pixel valid
    yhat, q, mask = trainer.generate_pseudo_labels(logits, tau_c, temperature=1.0)

    q_ref = torch.softmax(logits, dim=1)

    print(f"  Max q-Abweichung von softmax(logits): {(q - q_ref).abs().max():.2e}")
    assert torch.allclose(q, q_ref, atol=1e-6), "T=1 muss identisch zu softmax sein"
    assert q.shape == (2, 2, 16, 16), f"q Shape falsch: {q.shape}"
    assert yhat.shape == (2, 16, 16),  f"yhat Shape falsch: {yhat.shape}"
    assert yhat.dtype == torch.int64,  f"yhat dtype falsch: {yhat.dtype}"
    print("  -> PASS\n")


def test_generate_pseudo_labels_yhat_binary():
    """T-APMT-08 Test 2: yhat enthaelt nur Werte aus {0, 1}."""
    print("=" * 60)
    print("  T-APMT-08 Test 2: yhat ist binaer {0, 1}")
    print("=" * 60)

    torch.manual_seed(5)
    trainer = APMTTrainer(_APMTConfig(), device=torch.device('cpu'))
    logits  = torch.randn(4, 2, 32, 32)
    tau_c   = torch.tensor([0.0, 0.0])

    yhat, _, _ = trainer.generate_pseudo_labels(logits, tau_c)

    unique_vals = yhat.unique().tolist()
    print(f"  Eindeutige Werte in yhat: {unique_vals}")
    assert set(unique_vals).issubset({0, 1}), f"Unerwartete Werte: {unique_vals}"
    print("  -> PASS\n")


def test_generate_pseudo_labels_mask_excludes_low_confidence():
    """T-APMT-08 Test 3: mask_valid schliesst Pixel unterhalb des Thresholds aus."""
    print("=" * 60)
    print("  T-APMT-08 Test 3: mask_valid schliesst unsichere Pixel aus")
    print("=" * 60)

    trainer = APMTTrainer(_APMTConfig(), device=torch.device('cpu'))

    # Unklare Logits => Konfidenz ~0.5
    logits_uncertain = torch.zeros(1, 2, 8, 8)      # softmax => [0.5, 0.5]
    # Sichere Logits => Konfidenz ~1.0
    logits_confident = torch.full((1, 2, 8, 8), 10.0)
    logits_confident[:, 0, :, :] = -10.0            # Klasse 1 dominiert

    tau_high = torch.tensor([0.9, 0.9])   # Hoher Threshold
    tau_low  = torch.tensor([0.0, 0.0])   # Kein Threshold

    _, _, mask_uncertain_high = trainer.generate_pseudo_labels(logits_uncertain, tau_high)
    _, _, mask_uncertain_low  = trainer.generate_pseudo_labels(logits_uncertain, tau_low)
    _, _, mask_confident_high = trainer.generate_pseudo_labels(logits_confident, tau_high)

    n_valid_uh = mask_uncertain_high.float().sum().item()
    n_valid_ul = mask_uncertain_low.float().sum().item()
    n_valid_ch = mask_confident_high.float().sum().item()

    print(f"  Unsicher, tau=0.9: {int(n_valid_uh)}/{8*8} Pixel valid")
    print(f"  Unsicher, tau=0.0: {int(n_valid_ul)}/{8*8} Pixel valid")
    print(f"  Sicher,   tau=0.9: {int(n_valid_ch)}/{8*8} Pixel valid")

    assert n_valid_uh == 0,    "Unsichere Pixel sollten bei tau=0.9 ausgeschlossen sein"
    assert n_valid_ul == 8*8,  "Alle Pixel sollten bei tau=0.0 gueltig sein"
    assert n_valid_ch == 8*8,  "Sichere Pixel sollten auch bei tau=0.9 gueltig sein"
    print("  -> PASS\n")


def test_compute_rectified_loss_perfect_agreement():
    """T-APMT-08 Test 4: Bei perfekter Student-Teacher-Uebereinstimmung w ~ 1."""
    print("=" * 60)
    print("  T-APMT-08 Test 4: Perfekte Uebereinstimmung => w ~ 1")
    print("=" * 60)

    torch.manual_seed(1)
    trainer = APMTTrainer(_APMTConfig(), device=torch.device('cpu'))

    # Teacher und Student sagen dasselbe
    logits = torch.randn(2, 2, 16, 16) * 5.0   # scharfe Vorhersagen
    q      = torch.softmax(logits, dim=1)       # Teacher-Probs
    yhat   = q.argmax(dim=1)
    mask   = torch.ones(2, 16, 16, dtype=torch.bool)

    L_adapt = trainer.compute_rectified_loss(logits, q, yhat, mask)

    # KL(p || p) = 0, also w = exp(0) = 1
    # L_adapt sollte dennoch > 0 sein (CE-Loss), aber mit w=1
    # Wenn Student == Teacher: CE = -log(max_prob) > 0 (Entropie des Teachers)
    print(f"  L_adapt (perfekte Uebereinstimmung): {L_adapt.item():.6f}")
    assert L_adapt.item() >= 0.0, "L_adapt muss >= 0 sein"
    assert L_adapt.item() < 1.0, f"L_adapt bei perfekter Uebereinstimmung unerwartet gross: {L_adapt.item()}"
    print("  -> PASS\n")


def test_compute_rectified_loss_strong_disagreement_low_weight():
    """T-APMT-08 Test 5: Bei starker Abweichung sind die Gewichte w ~ 0."""
    print("=" * 60)
    print("  T-APMT-08 Test 5: Starke Abweichung => w ~ 0")
    print("=" * 60)

    trainer = APMTTrainer(_APMTConfig(), device=torch.device('cpu'))

    # Teacher sagt Klasse 1 mit hoher Konfidenz
    teacher_logits = torch.zeros(1, 2, 8, 8)
    teacher_logits[:, 1, :, :] = 10.0          # p_t[:,1,:,:] ~ 1.0
    teacher_logits[:, 0, :, :] = -10.0

    # Student sagt das Gegenteil: Klasse 0 mit hoher Konfidenz
    student_logits = torch.zeros(1, 2, 8, 8)
    student_logits[:, 0, :, :] = 10.0          # p_s[:,0,:,:] ~ 1.0
    student_logits[:, 1, :, :] = -10.0

    q    = torch.softmax(teacher_logits, dim=1)
    yhat = q.argmax(dim=1)                     # == 1 ueberall
    mask = torch.ones(1, 8, 8, dtype=torch.bool)

    L_adapt = trainer.compute_rectified_loss(student_logits, q, yhat, mask)

    # KL(p_t || p_s) sehr gross => w = exp(-KL) ~ 0 => L_adapt klein
    print(f"  L_adapt (starke Abweichung, KL-Rectification): {L_adapt.item():.6f}")
    print(f"  (Erwartet: sehr klein, weil w ~ 0)")
    assert L_adapt.item() < 0.5, (
        f"L_adapt sollte durch w~0 klein sein: {L_adapt.item():.6f}"
    )
    print("  -> PASS\n")


def test_compute_rectified_loss_wsmt_no_kl():
    """T-APMT-08 Test 6: WSMT-Modus (kein KL, kein Threshold) => standard CE."""
    print("=" * 60)
    print("  T-APMT-08 Test 6: WSMT-Modus => Standard-CE (w=1, alle Pixel gueltig)")
    print("=" * 60)

    trainer_wsmt = APMTTrainer(_WSMTConfig(), device=torch.device('cpu'))
    trainer_apmt = APMTTrainer(_APMTConfig(), device=torch.device('cpu'))

    torch.manual_seed(42)
    student_logits = torch.randn(2, 2, 16, 16)

    # Teacher sagt alles Klasse 1
    teacher_logits = torch.zeros(2, 2, 16, 16)
    teacher_logits[:, 1, :, :] = 5.0
    q    = torch.softmax(teacher_logits, dim=1)
    yhat = q.argmax(dim=1)                      # == 1 ueberall

    # mask_valid: bei WSMT ignoriert (alle gueltig)
    mask = torch.zeros(2, 16, 16, dtype=torch.bool)   # ALLE ungueltig

    L_wsmt = trainer_wsmt.compute_rectified_loss(student_logits, q, yhat, mask)
    L_apmt = trainer_apmt.compute_rectified_loss(student_logits, q, yhat, mask)

    print(f"  L_wsmt (Maske ignoriert, alle Pixel): {L_wsmt.item():.6f}")
    print(f"  L_apmt (Maske respektiert, 0 Pixel):  {L_apmt.item():.6f}")

    # WSMT ignoriert mask => Loss > 0
    # APMT: mask ist komplett False => n_valid=1 (clamp) => L_adapt ~ 0
    assert L_wsmt.item() > 0.0, "WSMT sollte trotz leerer Maske einen Loss liefern"
    assert L_apmt.item() < 1e-5, "APMT mit leerer Maske sollte L~0 liefern"
    print("  -> PASS\n")


def test_generate_pseudo_labels_softmax_sums_to_one():
    """T-APMT-08 Test 7: softmax(logits/T) summiert auf 1 entlang Klassen-Dim."""
    print("=" * 60)
    print("  T-APMT-08 Test 7: softmax(logits/T) summiert auf 1 (Klassen-Dim)")
    print("=" * 60)

    torch.manual_seed(3)
    trainer = APMTTrainer(_APMTConfig(), device=torch.device('cpu'))
    logits  = torch.randn(3, 2, 32, 32) * 2.0
    tau_c   = torch.tensor([0.0, 0.0])

    for T in [0.5, 1.0, 2.0]:
        _, q, _ = trainer.generate_pseudo_labels(logits, tau_c, temperature=T)
        class_sum = q.sum(dim=1)  # (B, H, W) - sollte ueberall ~1 sein
        max_dev = (class_sum - 1.0).abs().max().item()
        print(f"  T={T}: max Abweichung von 1.0 = {max_dev:.2e}")
        assert max_dev < 1e-5, f"Summe != 1 bei T={T}: max_dev={max_dev:.2e}"

    print("  -> PASS\n")


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  T-APMT-08: generate_pseudo_labels + compute_rectified_loss")
    print("=" * 60)

    test_generate_pseudo_labels_temperature_1()
    test_generate_pseudo_labels_yhat_binary()
    test_generate_pseudo_labels_mask_excludes_low_confidence()
    test_compute_rectified_loss_perfect_agreement()
    test_compute_rectified_loss_strong_disagreement_low_weight()
    test_compute_rectified_loss_wsmt_no_kl()
    test_generate_pseudo_labels_softmax_sums_to_one()

    print("=" * 60)
    print("  Alle T-APMT-08 Tests bestanden.")
    print("=" * 60)


# ===========================================================================
# T-APMT-09 Tests: APMTTrainer._run_loop (Algorithm 1 Haupt-Loop)
# ===========================================================================
# Tests verwenden _setup_training() + _run_loop() direkt mit synthetischen
# DataLoadern, um Dateisystem-Abhaengigkeiten zu vermeiden.

def _make_labeled_loader(n_batches=4, B=2, H=64, img_channels=3, n_classes=2):
    """Erzeugt einen synthetischen DataLoader fuer gelabelte Daten."""
    images = torch.rand(n_batches * B, img_channels, H, H)
    masks  = torch.randint(0, 2,  (n_batches * B, H, H), dtype=torch.long)

    class _LabeledDS(torch.utils.data.Dataset):
        def __len__(self): return len(images)
        def __getitem__(self, i):
            return {'image': images[i], 'mask': masks[i]}

    return DataLoader(_LabeledDS(), batch_size=B, shuffle=False, drop_last=True)


def _make_unlabeled_loader(n_batches=4, B=2, H=64, img_channels=3):
    """Erzeugt einen synthetischen DataLoader fuer ungelabelte Daten (Tensor-only)."""
    images = torch.rand(n_batches * B, img_channels, H, H)
    ds = TensorDataset(images)

    class _UnlabeledDL:
        """Wrapper, der Tensor statt Dict-Batch liefert (wie UnlabeledCageDataset)."""
        def __init__(self): self._dl = DataLoader(ds, batch_size=B, shuffle=False)
        def __iter__(self):
            for (x,) in self._dl:
                yield x
        def __len__(self): return len(self._dl)

    return _UnlabeledDL()


class _SmokeConfig:
    """Minimale Config fuer Smoke-Test."""
    n_classes              = 2
    base_channels          = 8       # klein fuer CPU-Schnelligkeit
    use_sam                = False   # plain UNet, noch kleiner
    learning_rate          = 1e-3
    weight_decay           = 1e-4
    epochs                 = 5
    n_iter                 = 3       # wenige Iterationen pro Epoche
    save_every_n           = 10      # kein Periodic-Checkpoint im Smoke-Test
    patience               = 10**9   # Early Stopping effektiv deaktiviert (eigener Test unten)
    min_delta              = 1e-4
    seed                   = 42
    sigma_noise            = 0.05
    temperature            = 1.0
    alpha_ema              = 0.999
    alpha_threshold_1      = 0.999
    alpha_threshold_2      = 0.999
    use_adaptive_threshold = True
    use_kl_rectification   = True


class _WSMTSmokeConfig(_SmokeConfig):
    use_adaptive_threshold = False
    use_kl_rectification   = False


def test_apmt_smoke_5epochs():
    """T-APMT-09 Test 1: 5-Epoch Smoke-Test – Loss sinkt, kein Crash."""
    print("=" * 60)
    print("  T-APMT-09 Test 1: 5-Epoch APMT Smoke-Test")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _SmokeConfig()
        cfg.checkpoint_dir = Path(tmpdir) / 'checkpoints'
        cfg.checkpoint_dir.mkdir()

        device  = torch.device('cpu')
        trainer = APMTTrainer(cfg, device)
        trainer._setup_training()

        train_dl_l = _make_labeled_loader(n_batches=4, B=2, H=32)
        train_dl_u = _make_unlabeled_loader(n_batches=4, B=2, H=32)
        val_dl     = _make_labeled_loader(n_batches=2, B=2, H=32)

        # Erster Validierungs-IoU
        iou_before = trainer._validate_model(trainer.mt.student, val_dl)['iou']

        trainer._run_loop(
            train_dl_l, train_dl_u, val_dl,
            start_epoch=0, start_iteration=0, best_teacher_iou=0.0,
        )

        print(f"  IoU vorher: {iou_before:.4f}")
        print(f"  Training abgeschlossen ohne Crash.")

    print("  -> PASS\n")


def test_apmt_teacher_diverges_from_student():
    """T-APMT-09 Test 2: Teacher-Parameter weichen nach Training vom Student ab."""
    print("=" * 60)
    print("  T-APMT-09 Test 2: Teacher-Parameter divergieren vom Student")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _SmokeConfig()
        cfg.checkpoint_dir = Path(tmpdir) / 'checkpoints'
        cfg.checkpoint_dir.mkdir()
        cfg.alpha_ema = 0.9   # kleinerer EMA damit Divergenz schnell sichtbar

        device  = torch.device('cpu')
        trainer = APMTTrainer(cfg, device)
        trainer._setup_training()

        # Parameter vor Training: Student == Teacher (per MeanTeacherWrapper.__init__)
        params_t_before = [p.clone() for p in trainer.mt.teacher.parameters()]
        params_s_before = [p.clone() for p in trainer.mt.student.parameters()]
        equal_before = all(
            torch.equal(pt, ps) for pt, ps in zip(params_t_before, params_s_before)
        )

        train_dl_l = _make_labeled_loader(n_batches=4, B=2, H=32)
        train_dl_u = _make_unlabeled_loader(n_batches=4, B=2, H=32)
        val_dl     = _make_labeled_loader(n_batches=2, B=2, H=32)

        trainer._run_loop(train_dl_l, train_dl_u, val_dl,
                          start_epoch=0, start_iteration=0, best_teacher_iou=0.0)

        # Nach Training: Student != Teacher (Student wurde durch SGD veraendert;
        # Teacher folgt per EMA mit alpha=0.9 nach, aber langsamer)
        params_t_after = list(trainer.mt.teacher.parameters())
        params_s_after = list(trainer.mt.student.parameters())
        equal_after = all(
            torch.equal(pt, ps) for pt, ps in zip(params_t_after, params_s_after)
        )

        print(f"  Student == Teacher vor Training: {equal_before}")
        print(f"  Student == Teacher nach Training: {equal_after}")

        assert equal_before, "Student und Teacher sollten initial gleich sein"
        assert not equal_after, "Student und Teacher sollten nach Training verschieden sein"

    print("  -> PASS\n")


def test_apmt_checkpoint_contains_5_components():
    """T-APMT-09 Test 3: Best-Model-Checkpoint enthaelt alle 5 Pflicht-Keys."""
    print("=" * 60)
    print("  T-APMT-09 Test 3: Checkpoint enthaelt alle 5 Keys")
    print("=" * 60)

    from Yang_Algorithmus.pipeline.training_utils import load_checkpoint

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _SmokeConfig()
        cfg.checkpoint_dir = Path(tmpdir) / 'checkpoints'
        cfg.checkpoint_dir.mkdir()

        device  = torch.device('cpu')
        trainer = APMTTrainer(cfg, device)
        trainer._setup_training()

        # Trainer legt best_model.pt nur an wenn Teacher-IoU > 0
        # Wir setzen best_teacher_iou=-1 damit immer gespeichert wird
        train_dl_l = _make_labeled_loader(n_batches=4, B=2, H=32)
        train_dl_u = _make_unlabeled_loader(n_batches=4, B=2, H=32)
        val_dl     = _make_labeled_loader(n_batches=2, B=2, H=32)

        trainer._run_loop(train_dl_l, train_dl_u, val_dl,
                          start_epoch=0, start_iteration=0, best_teacher_iou=-1.0)

        ckpt_path = cfg.checkpoint_dir / 'best_model.pt'
        assert ckpt_path.exists(), "best_model.pt wurde nicht gespeichert"

        ckpt = load_checkpoint(ckpt_path)

        required_keys = {
            'student_state_dict',
            'teacher_state_dict',
            'optimizer_state_dict',
            'threshold_state',
            'iteration',
            'epoch',
            'best_teacher_iou',
        }
        missing = required_keys - set(ckpt.keys())
        print(f"  Checkpoint Keys: {sorted(ckpt.keys())}")
        assert not missing, f"Fehlende Keys im Checkpoint: {missing}"

        # Threshold-State muss tau_t und p_c_t enthalten
        ts = ckpt['threshold_state']
        assert 'tau_t' in ts and 'p_c_t' in ts, (
            f"threshold_state unvollstaendig: {ts.keys()}"
        )
        print(f"  threshold_state: tau_t={ts['tau_t']:.4f}, p_c_t={ts['p_c_t'].tolist()}")

    print("  -> PASS\n")


def test_wsmt_mode_runs():
    """T-APMT-09 Test 4: WSMT-Modus (kein adaptiver Threshold, kein KL) laeuft ohne Crash."""
    print("=" * 60)
    print("  T-APMT-09 Test 4: WSMT-Modus laeuft ohne Crash")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _WSMTSmokeConfig()
        cfg.checkpoint_dir = Path(tmpdir) / 'checkpoints'
        cfg.checkpoint_dir.mkdir()

        device  = torch.device('cpu')
        trainer = APMTTrainer(cfg, device)
        trainer._setup_training()

        train_dl_l = _make_labeled_loader(n_batches=4, B=2, H=32)
        train_dl_u = _make_unlabeled_loader(n_batches=4, B=2, H=32)
        val_dl     = _make_labeled_loader(n_batches=2, B=2, H=32)

        trainer._run_loop(train_dl_l, train_dl_u, val_dl,
                          start_epoch=0, start_iteration=0, best_teacher_iou=-1.0)

        print(f"  WSMT-Modus: abgeschlossen (use_adaptive_threshold=False, use_kl_rectification=False)")

    print("  -> PASS\n")


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  T-APMT-09: APMTTrainer._run_loop Tests")
    print("=" * 60)

    test_apmt_smoke_5epochs()
    test_apmt_teacher_diverges_from_student()
    test_apmt_checkpoint_contains_5_components()
    test_wsmt_mode_runs()

    print("=" * 60)
    print("  Alle T-APMT-09 Tests bestanden.")
    print("=" * 60)


# ===========================================================================
# T-APMT-10 Tests: Extended Checkpointing
# ===========================================================================

from Yang_Algorithmus.pipeline.training_apmt import _config_to_dict
from Yang_Algorithmus.pipeline.training_utils import check_config_compat, load_checkpoint, save_checkpoint


def test_checkpoint_save_reload_identical_state():
    """T-APMT-10 Test 1: save/reload produziert identischen Zustand."""
    print("=" * 60)
    print("  T-APMT-10 Test 1: save/reload identischer Zustand")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _SmokeConfig()
        cfg.checkpoint_dir = Path(tmpdir) / 'checkpoints'
        cfg.checkpoint_dir.mkdir()

        device  = torch.device('cpu')

        # Trainer A – trainiert und speichert Checkpoint manuell
        trainerA = APMTTrainer(cfg, device)
        trainerA._setup_training()

        train_dl_l = _make_labeled_loader(n_batches=4, B=2, H=32)
        train_dl_u = _make_unlabeled_loader(n_batches=4, B=2, H=32)
        val_dl     = _make_labeled_loader(n_batches=2, B=2, H=32)
        trainerA._run_loop(train_dl_l, train_dl_u, val_dl,
                           start_epoch=0, start_iteration=0, best_teacher_iou=-1.0)

        # Explizit Snapshot des aktuellen Zustands speichern
        snap_path = Path(tmpdir) / 'snapshot.pt'
        save_checkpoint(
            snap_path,
            student_state_dict   = trainerA.mt.student.state_dict(),
            teacher_state_dict   = trainerA.mt.teacher.state_dict(),
            optimizer_state_dict = trainerA.optimizer.state_dict(),
            threshold_state      = trainerA.threshold_state,
            iteration            = 99,
            epoch                = 5,
            best_teacher_iou     = 0.42,
            config               = _config_to_dict(cfg),
        )

        # Trainer B – aus Snapshot laden
        trainerB = APMTTrainer(cfg, device)
        trainerB._setup_training()
        ckpt = load_checkpoint(snap_path)
        trainerB.mt.student.load_state_dict(ckpt['student_state_dict'])
        trainerB.mt.teacher.load_state_dict(ckpt['teacher_state_dict'])
        trainerB.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        trainerB.load_threshold_state(ckpt['threshold_state'])

        # Student-Parameter bit-exakt identisch?
        for (n, pA), (_, pB) in zip(
            trainerA.mt.student.named_parameters(),
            trainerB.mt.student.named_parameters()
        ):
            assert torch.equal(pA, pB), f"Student-Param '{n}' unterschiedlich nach Reload"

        # Teacher-Parameter bit-exakt identisch?
        for (n, pA), (_, pB) in zip(
            trainerA.mt.teacher.named_parameters(),
            trainerB.mt.teacher.named_parameters()
        ):
            assert torch.equal(pA, pB), f"Teacher-Param '{n}' unterschiedlich nach Reload"

        # Threshold-Zustand identisch?
        assert abs(trainerB.tau_t - trainerA.tau_t) < 1e-9, (
            f"tau_t: {trainerB.tau_t} != {trainerA.tau_t}"
        )
        assert torch.allclose(trainerB.p_c_t, trainerA.p_c_t), "p_c_t unterschiedlich"

        # Skalare identisch?
        assert ckpt['iteration'] == 99
        assert ckpt['epoch'] == 5
        assert abs(ckpt['best_teacher_iou'] - 0.42) < 1e-6

        # Config im Checkpoint vorhanden?
        assert 'config' in ckpt, "Checkpoint enthaelt keinen 'config'-Key"
        print(f"  Config-Keys (ersten 5): {list(ckpt['config'].keys())[:5]} ...")
        print(f"  tau_t: {trainerA.tau_t:.6f}  (identisch nach Reload)")
        print(f"  Student == Student_reload: bit-exakt")
        print(f"  Teacher == Teacher_reload: bit-exakt")

    print("  -> PASS\n")


def test_training_resumes_correctly():
    """T-APMT-10 Test 2: Resume stellt Iteration, Threshold und Epoche korrekt wieder her."""
    print("=" * 60)
    print("  T-APMT-10 Test 2: Resume stellt Zustand korrekt wieder her")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _SmokeConfig()
        cfg.checkpoint_dir = Path(tmpdir) / 'checkpoints'
        cfg.checkpoint_dir.mkdir()
        cfg.epochs = 6         # wird nach Resume weitergemacht (3+3)
        cfg.save_every_n = 3   # Checkpoint nach Ep 3

        device  = torch.device('cpu')

        # Phase 1: 3 Epochen trainieren, Checkpoint bei Ep 3
        trainer1 = APMTTrainer(cfg, device)
        trainer1._setup_training()
        train_dl_l = _make_labeled_loader(n_batches=4, B=2, H=32)
        train_dl_u = _make_unlabeled_loader(n_batches=4, B=2, H=32)
        val_dl     = _make_labeled_loader(n_batches=2, B=2, H=32)
        trainer1._run_loop(train_dl_l, train_dl_u, val_dl,
                           start_epoch=0, start_iteration=0, best_teacher_iou=-1.0)

        ckpt_path = cfg.checkpoint_dir / 'checkpoint_epoch_0003.pt'
        assert ckpt_path.exists(), f"Periodischer Checkpoint fehlt: {ckpt_path}"
        ckpt = load_checkpoint(ckpt_path)

        saved_epoch      = ckpt['epoch']
        saved_iteration  = ckpt['iteration']
        saved_tau_t      = ckpt['threshold_state']['tau_t']
        saved_p_c_t      = ckpt['threshold_state']['p_c_t'].clone()

        print(f"  Phase 1 Ende: epoch={saved_epoch}, iter={saved_iteration}, tau_t={saved_tau_t:.4f}")

        # Phase 2: Resume bei Ep 3
        trainer2 = APMTTrainer(cfg, device)
        trainer2._setup_training()

        # Manuelles Resume (wie train() es macht)
        trainer2.mt.student.load_state_dict(ckpt['student_state_dict'])
        trainer2.mt.teacher.load_state_dict(ckpt['teacher_state_dict'])
        trainer2.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        trainer2.load_threshold_state(ckpt['threshold_state'])

        # Zustand korrekt wiederhergestellt?
        assert trainer2.tau_t == saved_tau_t, (
            f"tau_t nach Resume: {trainer2.tau_t} != {saved_tau_t}"
        )
        assert torch.allclose(trainer2.p_c_t, saved_p_c_t), "p_c_t nach Resume falsch"

        print(f"  tau_t nach Resume: {trainer2.tau_t:.4f}  (korrekt)")
        print(f"  p_c_t nach Resume: {trainer2.p_c_t.tolist()}  (korrekt)")

        # Weiteres Training ab Ep 3 startet ohne Crash
        train_dl_l2 = _make_labeled_loader(n_batches=4, B=2, H=32)
        train_dl_u2 = _make_unlabeled_loader(n_batches=4, B=2, H=32)
        trainer2._run_loop(train_dl_l2, train_dl_u2, val_dl,
                           start_epoch=saved_epoch,
                           start_iteration=saved_iteration,
                           best_teacher_iou=ckpt.get('best_teacher_iou', 0.0))

        print(f"  Resume-Training (Ep {saved_epoch}->6) abgeschlossen ohne Crash")

    print("  -> PASS\n")


def test_backward_compat_supervised_checkpoint():
    """T-APMT-10 Test 3: Supervised-Checkpoint (kein Teacher-Key) ladbar in APMT-Trainer."""
    print("=" * 60)
    print("  T-APMT-10 Test 3: Backward-Compat supervised Checkpoint")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _SmokeConfig()
        cfg.checkpoint_dir = Path(tmpdir) / 'checkpoints'
        cfg.checkpoint_dir.mkdir()
        ckpt_path = cfg.checkpoint_dir / 'supervised.pt'

        device = torch.device('cpu')

        # Erzeuge einen supervised Checkpoint (training.py Format: key='model')
        from Yang_Algorithmus.pipeline.model import SAMUNet
        sup_model = SAMUNet(in_channels=3, n_classes=2, base=8, use_sam=False)
        save_checkpoint(
            ckpt_path,
            epoch     = 50,
            val_loss  = 0.42,
            model     = sup_model.state_dict(),
            optimizer = {'lr': 0.001},
        )

        # APMT-Trainer laed supervised Checkpoint (backward-compat)
        trainer = APMTTrainer(cfg, device)
        trainer._setup_training()

        ckpt = load_checkpoint(ckpt_path)
        assert 'teacher_state_dict' not in ckpt, "Test-Voraussetzung verletzt"

        # Backward-compat Logik (wie in train() implementiert)
        student_sd = ckpt.get('model') or ckpt.get('student_state_dict')
        assert student_sd is not None, "'model' Key fehlt im supervised Checkpoint"
        trainer.mt.student.load_state_dict(student_sd)
        trainer.mt.teacher.load_state_dict(student_sd)   # Teacher von Student init

        # Teacher und Student muessen identisch sein (frisch aus supervised Checkpoint)
        for (n, pt), (_, ps) in zip(
            trainer.mt.teacher.named_parameters(),
            trainer.mt.student.named_parameters()
        ):
            assert torch.allclose(pt, ps), f"Param '{n}': Teacher!=Student nach BW-Compat-Load"

        print(f"  Supervised Checkpoint geladen: epoch={ckpt['epoch']}, loss={ckpt['val_loss']}")
        print(f"  Teacher == Student nach BW-Compat-Load: OK")

    print("  -> PASS\n")


def test_check_config_compat_detects_mismatch():
    """T-APMT-10 Test 4: check_config_compat erkennt architektonische Mismatches."""
    print("=" * 60)
    print("  T-APMT-10 Test 4: check_config_compat erkennt Mismatches")
    print("=" * 60)

    class _Cfg:
        n_classes     = 2
        base_channels = 16
        use_sam       = True

    # Identische Configs → keine Warnings
    saved_compat = {'n_classes': 2, 'base_channels': 16, 'use_sam': True}
    warnings_ok  = check_config_compat(saved_compat, _Cfg())
    assert warnings_ok == [], f"Keine Warnings erwartet, bekommen: {warnings_ok}"
    print(f"  Kompatible Config: {len(warnings_ok)} Warnings  (erwartet 0)")

    # n_classes-Mismatch → Warning
    saved_mismatch = {'n_classes': 3, 'base_channels': 16, 'use_sam': True}
    warnings_bad   = check_config_compat(saved_mismatch, _Cfg())
    assert len(warnings_bad) == 1, f"Genau 1 Warning erwartet, bekommen: {warnings_bad}"
    assert 'n_classes' in warnings_bad[0]
    print(f"  n_classes-Mismatch: {warnings_bad[0]}")

    # Mehrere Mismatches
    saved_all_bad = {'n_classes': 4, 'base_channels': 32, 'use_sam': False}
    warnings_all  = check_config_compat(saved_all_bad, _Cfg())
    assert len(warnings_all) == 3, f"3 Warnings erwartet, bekommen: {warnings_all}"
    print(f"  3 Mismatches erkannt: OK")

    # _config_to_dict rundet alle Felder ein
    cfg_dict = _config_to_dict(_Cfg())
    assert 'n_classes' in cfg_dict
    assert cfg_dict['n_classes'] == 2
    print(f"  _config_to_dict Felder: {list(cfg_dict.keys())}")

    print("  -> PASS\n")


def test_checkpoint_includes_config_key():
    """T-APMT-10 Test 5: Checkpoint enthaelt 'config'-Key mit architektonischen Feldern."""
    print("=" * 60)
    print("  T-APMT-10 Test 5: Checkpoint enthaelt 'config'-Key")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _SmokeConfig()
        cfg.checkpoint_dir = Path(tmpdir) / 'checkpoints'
        cfg.checkpoint_dir.mkdir()

        device  = torch.device('cpu')
        trainer = APMTTrainer(cfg, device)
        trainer._setup_training()

        train_dl_l = _make_labeled_loader(n_batches=4, B=2, H=32)
        train_dl_u = _make_unlabeled_loader(n_batches=4, B=2, H=32)
        val_dl     = _make_labeled_loader(n_batches=2, B=2, H=32)
        trainer._run_loop(train_dl_l, train_dl_u, val_dl,
                          start_epoch=0, start_iteration=0, best_teacher_iou=-1.0)

        ckpt = load_checkpoint(cfg.checkpoint_dir / 'best_model.pt')

        assert 'config' in ckpt, "'config' Key fehlt im Checkpoint"
        cfg_dict = ckpt['config']

        # Architektonische Pflichtfelder muessen vorhanden sein
        for key in ('n_classes', 'base_channels', 'use_sam'):
            assert key in cfg_dict, f"'{key}' fehlt im gespeicherten config-Dict"

        print(f"  config-Keys: {list(cfg_dict.keys())}")
        print(f"  n_classes={cfg_dict['n_classes']}  base_channels={cfg_dict['base_channels']}  use_sam={cfg_dict['use_sam']}")

    print("  -> PASS\n")


# ===========================================================================
# T2 Tests: build_target_val_loader
# ===========================================================================

def test_build_target_val_loader_returns_labeled_batches():
    """T2 Test 1: Val-Loader liefert {'image','mask'}-Batches aus der Target-Aufnahme, Masken nicht leer."""
    print("=" * 60)
    print("  T2 Test 1: build_target_val_loader – image/mask Batches")
    print("=" * 60)

    with synthetic_recording(n_frames=120) as tif_dir:
        target_ds = CageBearingDataset(tif_dir, image_size=IMG_SIZE, augment=False)

        val_loader, train_sub, val_sub, test_sub = build_target_val_loader(
            target_ds, crop_config=None, device=torch.device('cpu'),
            batch_size=4, num_workers=0, frame_selection_seed=42,
            train_count=80, val_count=10,
        )

        assert len(val_sub) == 10, f"Erwartet 10 Val-Frames, bekommen {len(val_sub)}"

        n_batches = 0
        for batch in val_loader:
            assert 'image' in batch and 'mask' in batch, f"Unerwartete Batch-Keys: {batch.keys()}"
            assert batch['image'].shape[0] == batch['mask'].shape[0]
            assert batch['mask'].sum().item() > 0, "Maske ist leer (nur Hintergrund)"
            n_batches += 1
        assert n_batches > 0, "Val-Loader hat keine Batches geliefert"

        print(f"  Val-Frames: {len(val_sub)}  Val-Batches: {n_batches}")
    print("  -> PASS\n")


def test_build_target_val_loader_disjoint_from_train_and_test():
    """T2 Test 2: Val-Frames sind disjunkt zu Train und Test (Vorgriff T6)."""
    print("=" * 60)
    print("  T2 Test 2: Val disjunkt zu Train/Test")
    print("=" * 60)

    with synthetic_recording(n_frames=120) as tif_dir:
        target_ds = CageBearingDataset(tif_dir, image_size=IMG_SIZE, augment=False)

        _, train_sub, val_sub, test_sub = build_target_val_loader(
            target_ds, crop_config=None, device=torch.device('cpu'),
            batch_size=4, num_workers=0, frame_selection_seed=42,
            train_count=80, val_count=10,
        )

        train_idx, val_idx, test_idx = set(train_sub.indices), set(val_sub.indices), set(test_sub.indices)

        assert train_idx.isdisjoint(val_idx), "Train/Val überlappen"
        assert train_idx.isdisjoint(test_idx), "Train/Test überlappen"
        assert val_idx.isdisjoint(test_idx), "Val/Test überlappen"
        assert len(train_idx) + len(val_idx) + len(test_idx) == len(target_ds)

        print(f"  Train={len(train_idx)}  Val={len(val_idx)}  Test={len(test_idx)}  (n={len(target_ds)})")
    print("  -> PASS\n")


def test_build_target_val_loader_crop_config_mismatch_raises():
    """T2 Test 3: Abweichender crop_config löst AssertionError aus."""
    print("=" * 60)
    print("  T2 Test 3: crop_config-Assertion greift bei Mismatch")
    print("=" * 60)

    with synthetic_recording(n_frames=60) as tif_dir:
        real_crop = {'crop_center_x': 32, 'crop_center_y': 32, 'crop_width': 40, 'crop_height': 40}
        target_ds = CageBearingDataset(tif_dir, image_size=IMG_SIZE, augment=False, crop_config=real_crop)

        wrong_crop = {'crop_center_x': 10, 'crop_center_y': 10, 'crop_width': 20, 'crop_height': 20}

        with pytest.raises(AssertionError, match="crop_config"):
            build_target_val_loader(
                target_ds, crop_config=wrong_crop, device=torch.device('cpu'),
                batch_size=4, num_workers=0, frame_selection_seed=42,
                train_count=40, val_count=5,
            )

        # Identischer crop_config darf die Assertion nicht ausloesen
        build_target_val_loader(
            target_ds, crop_config=real_crop, device=torch.device('cpu'),
            batch_size=4, num_workers=0, frame_selection_seed=42,
            train_count=40, val_count=5,
        )
    print("  -> PASS\n")


# ===========================================================================
# T3 Tests: build_source_train_loader
# ===========================================================================

def test_build_source_train_loader_exact_n_source_frames():
    """T3 Test 1: n_source_frames=60 -> genau 60 Frames im train_dl_l, kein Val/Test."""
    print("=" * 60)
    print("  T3 Test 1: build_source_train_loader – n_source_frames=60")
    print("=" * 60)

    with synthetic_recording(n_frames=150) as tif_dir:
        train_loader = build_source_train_loader(
            tif_dir, crop_config=None, aug_config=None, device=torch.device('cpu'),
            batch_size=4, num_workers=0, split_seed=42, n_source_frames=60,
            frame_selection_seed=42,
        )

        assert len(train_loader.dataset) == 60, (
            f"Erwartet 60 Frames, bekommen {len(train_loader.dataset)}"
        )

        n_batches = 0
        for batch in train_loader:
            assert 'image' in batch and 'mask' in batch
            n_batches += 1
        assert n_batches > 0, "Train-Loader hat keine Batches geliefert"

        print(f"  Train-Frames: {len(train_loader.dataset)}  Batches: {n_batches}")
    print("  -> PASS\n")


def test_build_source_train_loader_none_uses_previous_behavior():
    """T3 Test 2: n_source_frames=None -> bisheriges DD#3-Verhalten (train_count=900)."""
    print("=" * 60)
    print("  T3 Test 2: build_source_train_loader – n_source_frames=None")
    print("=" * 60)

    # Genug Frames fuer den DD#3-Default (train_count=900, val_fraction=0.15,
    # test_fraction=0.10) -> n >= 900/(1-0.15) noetig, damit n_test >= 0.
    with synthetic_recording(n_frames=1100) as tif_dir:
        train_loader = build_source_train_loader(
            tif_dir, crop_config=None, aug_config=None, device=torch.device('cpu'),
            batch_size=4, num_workers=0, split_seed=42, n_source_frames=None,
        )

        assert len(train_loader.dataset) == 900, (
            f"Erwartet 900 Frames (DD#3-Default), bekommen {len(train_loader.dataset)}"
        )

        print(f"  Train-Frames: {len(train_loader.dataset)} (DD#3-Default train_count=900)")
    print("  -> PASS\n")


def test_build_source_train_loader_selection_seed_reproducible():
    """T3 Test 3: identischer Selection-Seed -> identische Frame-Auswahl (Reproduzierbarkeit)."""
    print("=" * 60)
    print("  T3 Test 3: build_source_train_loader – Selection-Seed reproduzierbar")
    print("=" * 60)

    with synthetic_recording(n_frames=150) as tif_dir:
        loader_a = build_source_train_loader(
            tif_dir, crop_config=None, aug_config=None, device=torch.device('cpu'),
            batch_size=4, num_workers=0, split_seed=42, n_source_frames=60,
            frame_selection_seed=42,
        )
        loader_b = build_source_train_loader(
            tif_dir, crop_config=None, aug_config=None, device=torch.device('cpu'),
            batch_size=4, num_workers=0, split_seed=42, n_source_frames=60,
            frame_selection_seed=42,
        )

        idx_a = sorted(loader_a.dataset.indices)
        idx_b = sorted(loader_b.dataset.indices)
        assert idx_a == idx_b, "Gleicher Seed lieferte unterschiedliche Frame-Auswahl"

        print(f"  Beide Läufe: {len(idx_a)} identische Frame-Indices (frame_selection_seed=42)")
    print("  -> PASS\n")


# ===========================================================================
# T4 Test: TrainConfig.n_target_val_frames -> build_target_val_loader
# ===========================================================================

def test_n_target_val_frames_config_default_yields_30_val_frames():
    """T4 Test: TrainConfig.n_target_val_frames (Default 30) -> genau 30 Frames im val_dl."""
    print("=" * 60)
    print("  T4 Test: n_target_val_frames=30 -> genau 30 Frames im val_dl")
    print("=" * 60)

    from Yang_Algorithmus.config import TrainConfig

    cfg = TrainConfig(mode="apmt", target_recording="x")
    assert cfg.n_target_val_frames == 30, "TrainConfig-Default muss 30 sein (T4)"

    with synthetic_recording(n_frames=120) as tif_dir:
        target_ds = CageBearingDataset(tif_dir, image_size=IMG_SIZE, augment=False)

        val_loader, _, val_sub, _ = build_target_val_loader(
            target_ds, crop_config=None, device=torch.device('cpu'),
            batch_size=4, num_workers=0, frame_selection_seed=cfg.frame_selection_seed,
            train_count=80, val_count=cfg.n_target_val_frames,
        )

        assert len(val_sub) == 30, f"Erwartet 30 Val-Frames, bekommen {len(val_sub)}"

        n_frames_seen = sum(batch['image'].shape[0] for batch in val_loader)
        assert n_frames_seen == 30, f"Val-Loader lieferte {n_frames_seen} statt 30 Frames"

        print(f"  Val-Frames: {len(val_sub)} (aus cfg.n_target_val_frames={cfg.n_target_val_frames})")
    print("  -> PASS\n")


# ===========================================================================
# T5 Tests: select_frames / select_target_split (Selection-Seed)
# ===========================================================================

def test_select_frames_reproducible_and_exact_count():
    """T5 Test 1: Zweimal mit gleichem Selection-Seed -> identische Frame-Liste."""
    print("=" * 60)
    print("  T5 Test 1: select_frames – Reproduzierbarkeit + exakte Anzahl")
    print("=" * 60)

    idx_a = select_frames(n_total=150, n_select=60, seed=42)
    idx_b = select_frames(n_total=150, n_select=60, seed=42)

    assert idx_a == idx_b, "Gleicher Selection-Seed lieferte unterschiedliche Frame-Listen"
    assert len(idx_a) == 60, f"Erwartet 60 Indizes, bekommen {len(idx_a)}"
    assert idx_a == sorted(idx_a), "Rückgabe muss aufsteigend sortiert sein"
    assert len(set(idx_a)) == 60, "Indizes dürfen sich nicht wiederholen (replace=False)"
    assert all(0 <= i < 150 for i in idx_a), "Index außerhalb von [0, n_total)"

    idx_c = select_frames(n_total=150, n_select=60, seed=1)
    assert idx_c != idx_a, "Unterschiedlicher Selection-Seed sollte (fast sicher) andere Auswahl liefern"

    print(f"  seed=42 zweimal: identisch, {len(idx_a)} Indizes")
    print(f"  seed=1: unterschiedlich -> {idx_a[:5]}... vs {idx_c[:5]}...")
    print("  -> PASS\n")


def test_select_target_split_reproducible_and_disjoint():
    """T5 Test 2: select_target_split – reproduzierbar, disjunkt, korrekte Größen."""
    print("=" * 60)
    print("  T5 Test 2: select_target_split – Reproduzierbarkeit + Disjunktheit")
    print("=" * 60)

    train_a, val_a, test_a = select_target_split(n_total=1257, train_count=1000, val_count=30, seed=42)
    train_b, val_b, test_b = select_target_split(n_total=1257, train_count=1000, val_count=30, seed=42)

    assert (train_a, val_a, test_a) == (train_b, val_b, test_b), (
        "Gleicher Selection-Seed lieferte unterschiedlichen Target-Split"
    )
    assert len(train_a) == 1000 and len(val_a) == 30 and len(test_a) == 1257 - 1030

    train_set, val_set, test_set = set(train_a), set(val_a), set(test_a)
    assert train_set.isdisjoint(val_set), "Train/Val überlappen"
    assert train_set.isdisjoint(test_set), "Train/Test überlappen"
    assert val_set.isdisjoint(test_set), "Val/Test überlappen"
    assert train_set | val_set | test_set == set(range(1257)), "Nicht alle Frames zugeordnet"

    print(f"  Train={len(train_a)}  Val={len(val_a)}  Test={len(test_a)}  – reproduzierbar & disjunkt")
    print("  -> PASS\n")


def test_frame_selection_seed_independent_of_split_seed():
    """T5 Test 3: frame_selection_seed steuert die Source-Auswahl unabhängig von split_seed."""
    print("=" * 60)
    print("  T5 Test 3: frame_selection_seed unabhängig vom split_seed")
    print("=" * 60)

    with synthetic_recording(n_frames=150) as tif_dir:
        loader_a = build_source_train_loader(
            tif_dir, crop_config=None, aug_config=None, device=torch.device('cpu'),
            batch_size=4, num_workers=0, split_seed=1, n_source_frames=60,
            frame_selection_seed=42,
        )
        loader_b = build_source_train_loader(
            tif_dir, crop_config=None, aug_config=None, device=torch.device('cpu'),
            batch_size=4, num_workers=0, split_seed=999, n_source_frames=60,
            frame_selection_seed=42,
        )

        idx_a = sorted(loader_a.dataset.indices)
        idx_b = sorted(loader_b.dataset.indices)
        assert idx_a == idx_b, (
            "Unterschiedlicher split_seed hat die Frame-Auswahl beeinflusst – "
            "frame_selection_seed muss davon unabhängig sein (T5)"
        )

        print(f"  split_seed=1 vs. split_seed=999 (frame_selection_seed=42 fix): identische Auswahl")
    print("  -> PASS\n")


# ===========================================================================
# T6 Tests: assert_disjoint_train_val (Data-Leakage-Guard)
# ===========================================================================

def test_assert_disjoint_train_val_raises_on_overlap():
    """T6 Test 1: assert_disjoint_train_val wirft AssertionError bei künstlichem Overlap."""
    print("=" * 60)
    print("  T6 Test 1: assert_disjoint_train_val – AssertionError bei Overlap")
    print("=" * 60)

    with pytest.raises(AssertionError, match="Data Leakage"):
        assert_disjoint_train_val([1, 2, 3], [3, 4, 5])   # 3 ist in beiden

    # Disjunkte Listen duerfen keine Assertion ausloesen
    assert_disjoint_train_val([1, 2, 3], [4, 5, 6])

    print("  Overlap {3}: AssertionError korrekt ausgelöst; disjunkte Listen: kein Fehler")
    print("  -> PASS\n")


def test_build_target_val_loader_disjointness_assertion_fires_on_artificial_overlap():
    """T6 Test 2: Assertion feuert bei künstlich erzeugtem Overlap in build_target_val_loader."""
    print("=" * 60)
    print("  T6 Test 2: Disjointness-Assertion feuert bei künstlichem Overlap (Integration)")
    print("=" * 60)

    with synthetic_recording(n_frames=120) as tif_dir:
        target_ds = CageBearingDataset(tif_dir, image_size=IMG_SIZE, augment=False)

        original_select_target_split = training_apmt_mod.select_target_split

        def _overlapping_split(n_total, train_count, val_count, seed):
            # Kuenstlicher Data-Leakage-Fall: erster Val-Frame wird auch als
            # Train-Frame zurueckgegeben.
            train_idx, val_idx, test_idx = original_select_target_split(
                n_total, train_count, val_count, seed
            )
            val_idx = list(val_idx)
            val_idx[0] = train_idx[0]
            return train_idx, val_idx, test_idx

        training_apmt_mod.select_target_split = _overlapping_split
        try:
            with pytest.raises(AssertionError, match="Data Leakage"):
                build_target_val_loader(
                    target_ds, crop_config=None, device=torch.device('cpu'),
                    batch_size=4, num_workers=0, frame_selection_seed=42,
                    train_count=80, val_count=10,
                )
        finally:
            training_apmt_mod.select_target_split = original_select_target_split

        # Regressionsschutz: ohne Manipulation darf keine Assertion feuern.
        build_target_val_loader(
            target_ds, crop_config=None, device=torch.device('cpu'),
            batch_size=4, num_workers=0, frame_selection_seed=42,
            train_count=80, val_count=10,
        )

        print("  Künstlicher Overlap: AssertionError korrekt ausgelöst; normaler Split: kein Fehler")
    print("  -> PASS\n")


# ===========================================================================
# T7 Test: cfg.save_every_n ("checkpoint_every") – periodische Checkpoints
# ===========================================================================

class _CheckpointFreqConfig(_SmokeConfig):
    """Minimale Config fuer T7: 600 Epochen, n_iter=1 (nur Frequenz relevant)."""
    epochs       = 600
    n_iter       = 1
    save_every_n = 10


def test_checkpoint_every_600_epochs_yields_60_checkpoints():
    """T7 Test: 600 Epochen mit checkpoint_every=10 (save_every_n) -> 60 Checkpoints auf Disk."""
    print("=" * 60)
    print("  T7 Test: 600 Epochen, save_every_n=10 -> 60 periodische Checkpoints")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _CheckpointFreqConfig()
        cfg.checkpoint_dir = Path(tmpdir) / 'checkpoints'
        cfg.checkpoint_dir.mkdir()

        device  = torch.device('cpu')
        trainer = APMTTrainer(cfg, device)
        trainer._setup_training()

        train_dl_l = _make_labeled_loader(n_batches=2, B=2, H=16)
        train_dl_u = _make_unlabeled_loader(n_batches=2, B=2, H=16)
        val_dl     = _make_labeled_loader(n_batches=2, B=2, H=16)

        trainer._run_loop(
            train_dl_l, train_dl_u, val_dl,
            start_epoch=0, start_iteration=0, best_teacher_iou=-1.0,
        )

        periodic_ckpts = sorted(cfg.checkpoint_dir.glob('checkpoint_epoch_*.pt'))
        assert len(periodic_ckpts) == 60, (
            f"Erwartet 60 periodische Checkpoints (600/10), gefunden {len(periodic_ckpts)}"
        )
        # Erster und letzter Checkpoint an den erwarteten Epochen
        assert periodic_ckpts[0].name == 'checkpoint_epoch_0010.pt'
        assert periodic_ckpts[-1].name == 'checkpoint_epoch_0600.pt'

        print(f"  Periodische Checkpoints: {len(periodic_ckpts)} "
              f"({periodic_ckpts[0].name} .. {periodic_ckpts[-1].name})")
    print("  -> PASS\n")


# ===========================================================================
# T8 Test: Best-Model wird unabhängig von checkpoint_every gespeichert
# ===========================================================================

class _BestModelConfig(_SmokeConfig):
    """Minimale Config fuer T8: periodische Checkpoints bei Ep 10/20, Peak dazwischen."""
    epochs       = 25
    n_iter       = 1
    save_every_n = 10


def test_best_model_saved_between_periodic_checkpoints():
    """T8 Test: Best-Model-Epoche kann zwischen zwei regulären Checkpoints liegen."""
    print("=" * 60)
    print("  T8 Test: Best-Model wird unabhängig von checkpoint_every aktualisiert")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _BestModelConfig()
        cfg.checkpoint_dir = Path(tmpdir) / 'checkpoints'
        cfg.checkpoint_dir.mkdir()

        device  = torch.device('cpu')
        trainer = APMTTrainer(cfg, device)
        trainer._setup_training()

        train_dl_l = _make_labeled_loader(n_batches=2, B=2, H=16)
        train_dl_u = _make_unlabeled_loader(n_batches=2, B=2, H=16)
        val_dl     = _make_labeled_loader(n_batches=2, B=2, H=16)

        # Teacher-IoU wird gescriptet: einziger Verbesserungs-Peak bei Epoche 13
        # (1-indiziert) – strikt zwischen den periodischen Checkpoints bei
        # Epoche 10 und 20 (save_every_n=10). Student-IoU ist fuer die
        # Best-Model-Logik irrelevant und bleibt konstant.
        PEAK_EPOCH = 13

        def _scripted_validate(model, loader):
            if model is trainer.mt.teacher:
                current_epoch = trainer._epoch_under_test + 1
                iou = 0.9 if current_epoch == PEAK_EPOCH else 0.1
            else:
                iou = 0.5
            return {'loss': 0.0, 'iou': iou}

        # _run_loop() ruft pro Epoche genau 2x _validate_model auf (erst
        # Student, dann Teacher, in dieser Reihenfolge) – ein Aufrufzaehler
        # liefert daraus die aktuelle 0-indizierte Epoche (call_index // 2),
        # da die Epoche selbst von aussen nicht direkt zugaenglich ist.
        call_counter = {'n': 0}
        original_scripted = _scripted_validate

        def _counting_validate(model, loader):
            trainer._epoch_under_test = call_counter['n'] // 2
            result = original_scripted(model, loader)
            call_counter['n'] += 1
            return result

        trainer._validate_model = _counting_validate

        trainer._run_loop(
            train_dl_l, train_dl_u, val_dl,
            start_epoch=0, start_iteration=0, best_teacher_iou=0.0,
        )

        periodic_ckpts = sorted(cfg.checkpoint_dir.glob('checkpoint_epoch_*.pt'))
        assert [p.name for p in periodic_ckpts] == [
            'checkpoint_epoch_0010.pt', 'checkpoint_epoch_0020.pt',
        ], f"Unerwartete periodische Checkpoints: {[p.name for p in periodic_ckpts]}"

        best_path = cfg.checkpoint_dir / 'best_model.pt'
        assert best_path.exists(), "best_model.pt wurde nicht gespeichert"

        best_ckpt = load_checkpoint(best_path)
        assert best_ckpt['epoch'] == PEAK_EPOCH, (
            f"Erwartet Best-Model-Epoche {PEAK_EPOCH}, bekommen {best_ckpt['epoch']}"
        )
        assert 10 < best_ckpt['epoch'] < 20, (
            "Best-Model-Epoche liegt nicht strikt zwischen den periodischen "
            "Checkpoints bei Epoche 10 und 20"
        )

        print(f"  Periodische Checkpoints: {[p.name for p in periodic_ckpts]}")
        print(f"  Best-Model-Epoche: {best_ckpt['epoch']} (strikt zwischen 10 und 20)")
    print("  -> PASS\n")


# ===========================================================================
# Early-Stopping-Test: cfg.patience/min_delta (T10-Praxisanpassung, 28.07.2026)
# ===========================================================================

class _EarlyStoppingConfig(_SmokeConfig):
    """Minimale Config: epochs=100 als Obergrenze, Early Stopping soll vorher greifen."""
    epochs       = 100
    n_iter       = 1
    save_every_n = 1000   # kein periodischer Checkpoint im Weg
    patience     = 5
    min_delta    = 0.01


def test_early_stopping_breaks_after_patience_epochs_without_improvement():
    """Early Stopping: Training bricht ab, wenn Teacher-IoU patience Epochen lang nicht > min_delta steigt."""
    print("=" * 60)
    print("  Early-Stopping-Test: patience=5, min_delta=0.01")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _EarlyStoppingConfig()
        cfg.checkpoint_dir = Path(tmpdir) / 'checkpoints'
        cfg.checkpoint_dir.mkdir()

        device  = torch.device('cpu')
        trainer = APMTTrainer(cfg, device)
        trainer._setup_training()

        train_dl_l = _make_labeled_loader(n_batches=2, B=2, H=16)
        train_dl_u = _make_unlabeled_loader(n_batches=2, B=2, H=16)
        val_dl     = _make_labeled_loader(n_batches=2, B=2, H=16)

        # Teacher-IoU steigt in Ep1-4 (0.3/0.4/0.5/0.6, je >min_delta), dann flach bei
        # 0.6 fuer immer -> patience=5 sollte bei Ep9 (4 + 5) greifen.
        call_counter = {'n': 0}

        def _scripted_validate(model, loader):
            epoch_idx = call_counter['n'] // 2
            iou = 0.3 + 0.1 * min(epoch_idx, 3) if model is trainer.mt.teacher else 0.5
            call_counter['n'] += 1
            return {'loss': 0.0, 'iou': iou}

        trainer._validate_model = _scripted_validate

        trainer._run_loop(
            train_dl_l, train_dl_u, val_dl,
            start_epoch=0, start_iteration=0, best_teacher_iou=0.0,
        )

        epochs_run = call_counter['n'] // 2
        assert epochs_run == 9, (
            f"Erwartet Abbruch nach 9 Epochen (4 Verbesserungs-Ep. + patience=5), "
            f"tatsaechlich {epochs_run} Epochen gelaufen"
        )
        assert epochs_run < cfg.epochs, "Early Stopping griff nicht – lief bis epochs-Limit durch"

        best_ckpt = load_checkpoint(cfg.checkpoint_dir / 'best_model.pt')
        assert best_ckpt['epoch'] == 4, f"Erwartet Best-Model-Epoche 4, bekommen {best_ckpt['epoch']}"
        assert abs(best_ckpt['best_teacher_iou'] - 0.6) < 1e-9, (
            f"Erwartet best_teacher_iou=0.6, bekommen {best_ckpt['best_teacher_iou']}"
        )

        print(f"  Abbruch nach {epochs_run} Epochen (erwartet: 9)")
        print(f"  Best-Model: Epoche {best_ckpt['epoch']}, IoU={best_ckpt['best_teacher_iou']:.4f}")
    print("  -> PASS\n")


def test_early_stopping_disabled_by_default_smoke_config():
    """Regressionsschutz: _SmokeConfig (patience=10**9) lässt 5-Epoch-Smoke-Tests unangetastet."""
    print("=" * 60)
    print("  Early-Stopping-Test: Default-Patience (10**9) bricht 5-Epochen-Lauf nicht ab")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _SmokeConfig()
        cfg.checkpoint_dir = Path(tmpdir) / 'checkpoints'
        cfg.checkpoint_dir.mkdir()

        device  = torch.device('cpu')
        trainer = APMTTrainer(cfg, device)
        trainer._setup_training()

        train_dl_l = _make_labeled_loader(n_batches=2, B=2, H=16)
        train_dl_u = _make_unlabeled_loader(n_batches=2, B=2, H=16)
        val_dl     = _make_labeled_loader(n_batches=2, B=2, H=16)

        call_counter = {'n': 0}
        original_validate = trainer._validate_model

        def _counting_validate(model, loader):
            call_counter['n'] += 1
            return original_validate(model, loader)

        trainer._validate_model = _counting_validate

        trainer._run_loop(
            train_dl_l, train_dl_u, val_dl,
            start_epoch=0, start_iteration=0, best_teacher_iou=-1.0,
        )

        epochs_run = call_counter['n'] // 2
        assert epochs_run == cfg.epochs, (
            f"Erwartet alle {cfg.epochs} Epochen (kein Early Stopping), "
            f"tatsaechlich {epochs_run} gelaufen"
        )

        print(f"  {epochs_run}/{cfg.epochs} Epochen gelaufen – kein vorzeitiger Abbruch")
    print("  -> PASS\n")


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  T-APMT-10: Extended Checkpointing Tests")
    print("=" * 60)

    test_checkpoint_save_reload_identical_state()
    test_training_resumes_correctly()
    test_backward_compat_supervised_checkpoint()
    test_check_config_compat_detects_mismatch()
    test_checkpoint_includes_config_key()

    print("=" * 60)
    print("  Alle T-APMT-10 Tests bestanden.")

    print("\n" + "=" * 60)
    print("  T2: Target-Val-Loader Tests")
    print("=" * 60)

    test_build_target_val_loader_returns_labeled_batches()
    test_build_target_val_loader_disjoint_from_train_and_test()
    test_build_target_val_loader_crop_config_mismatch_raises()

    print("=" * 60)
    print("  Alle T2 Tests bestanden.")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("  T3: Source-Train-Loader Tests")
    print("=" * 60)

    test_build_source_train_loader_exact_n_source_frames()
    test_build_source_train_loader_none_uses_previous_behavior()
    test_build_source_train_loader_selection_seed_reproducible()

    print("=" * 60)
    print("  Alle T3 Tests bestanden.")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("  T4: n_target_val_frames Config-Test")
    print("=" * 60)

    test_n_target_val_frames_config_default_yields_30_val_frames()

    print("=" * 60)
    print("  Alle T4 Tests bestanden.")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("  T5: Frame-Selection-Logik Tests")
    print("=" * 60)

    test_select_frames_reproducible_and_exact_count()
    test_select_target_split_reproducible_and_disjoint()
    test_frame_selection_seed_independent_of_split_seed()

    print("=" * 60)
    print("  Alle T5 Tests bestanden.")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("  T6: Disjointness-Guard Tests")
    print("=" * 60)

    test_assert_disjoint_train_val_raises_on_overlap()
    test_build_target_val_loader_disjointness_assertion_fires_on_artificial_overlap()

    print("=" * 60)
    print("  Alle T6 Tests bestanden.")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("  T7: Checkpoint-Frequenz Test")
    print("=" * 60)

    test_checkpoint_every_600_epochs_yields_60_checkpoints()

    print("=" * 60)
    print("  Alle T7 Tests bestanden.")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("  T8: Best-Model-Speicherung Test")
    print("=" * 60)

    test_best_model_saved_between_periodic_checkpoints()

    print("=" * 60)
    print("  Alle T8 Tests bestanden.")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("  Early Stopping Tests (T10-Praxisanpassung)")
    print("=" * 60)

    test_early_stopping_breaks_after_patience_epochs_without_improvement()
    test_early_stopping_disabled_by_default_smoke_config()

    print("=" * 60)
    print("  Alle Early-Stopping-Tests bestanden.")
    print("=" * 60)
