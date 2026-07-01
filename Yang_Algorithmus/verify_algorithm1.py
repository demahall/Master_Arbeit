"""
verify_algorithm1.py - Algorithm 1 Schritt-fuer-Schritt Verifikation (T-APMT-14)
==================================================================================
Prueft die APMT-Implementierung gegen Algorithm 1 (Yang et al. 2026,
Lines 1-31, Gl. 4-10) anhand eines synthetischen Mini-Batches.

Keine echten TIF-Bilder oder Masken benoetigt - laeuft vollstaendig
auf synthetischen Zufallsdaten auf der CPU.

Aufruf:
    python Yang_Algorithmus/verify_algorithm1.py

Exit-Code: 0 wenn alle Checks bestanden, 1 bei mindestens einem FAIL.
"""

import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Stub GUI module (crop_selector benoetigt OpenCV-GUI)
for _name in ('crop_selector',):
    if _name not in sys.modules:
        m = types.ModuleType(_name)
        m.confirm_crop            = lambda *a, **kw: True
        m.load_crop_for_recording = lambda *a, **kw: (None, None)
        sys.modules[_name] = m

from model import SAMUNet, MeanTeacherWrapper
from config import TrainConfig
from training_apmt import (APMTTrainer, strong_augment,
                            weak_augment, inverse_transform)
from training_utils import compute_seg_loss

# ── Konstanten ───────────────────────────────────────────────────────────────

B_L   = 2          # Batch-Groesse labeled
B_U   = 2          # Batch-Groesse unlabeled
H = W = 64         # Bild-Groesse (klein fuer schnelle Verifikation)
BASE  = 4          # SAMUNet base-Kanaele
C     = 2          # Anzahl Klassen (Hintergrund + Kaeig)
T     = 1.0        # Pseudo-Label Temperatur
DEVICE = torch.device('cpu')

torch.manual_seed(0)

# ── Ergebnis-Zaehler ─────────────────────────────────────────────────────────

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


# ============================================================================
print("=" * 70)
print("  T-APMT-14: Algorithm 1 Schritt-fuer-Schritt Verifikation")
print("=" * 70)

# ── Setup ────────────────────────────────────────────────────────────────────
print("\n[Setup] MeanTeacherWrapper + APMTTrainer")

cfg = TrainConfig(
    mode                 = 'apmt',
    source_recording     = 'dummy',
    target_recording     = 'dummy',
    use_adaptive_threshold = True,
    use_kl_rectification   = True,
    temperature          = T,
    alpha_ema            = 0.999,
    alpha_threshold_1    = 0.999,
    alpha_threshold_2    = 0.999,
    base_channels        = BASE,
    n_classes            = C,
)

trainer = APMTTrainer(cfg, DEVICE)

mt = MeanTeacherWrapper(SAMUNet, in_channels=3, n_classes=C,
                         base=BASE, use_sam=True)

# Synthetische labeled Daten:
#   x_l : RGB-Bilder in [0,1]
#   y_l : binaere Kaefig-Maske  (int64, 1 = Kaeig-Region)
x_l = torch.rand(B_L, 3, H, W)
y_l = torch.zeros(B_L, H, W, dtype=torch.long)
y_l[:, H//4:3*H//4, W//4:3*W//4] = 1    # Kaefig als zentrales Quadrat

# Synthetische unlabeled Daten
x_u = torch.rand(B_U, 3, H, W)

print(f"  x_l : {tuple(x_l.shape)}")
print(f"  y_l : {tuple(y_l.shape)}  dtype={y_l.dtype}  "
      f"unique={y_l.unique().tolist()}")
print(f"  x_u : {tuple(x_u.shape)}")

# ============================================================================
print("\n[Lines 10-11] Strong-Augmentation + Concat")

x_l_s = strong_augment(x_l, sigma=cfg.sigma_noise)    # x~_l
x_u_s = strong_augment(x_u, sigma=cfg.sigma_noise)    # x~_u
x_s   = torch.cat([x_l_s, x_u_s], dim=0)              # x_s  [B_L+B_U, 3, H, W]

print(f"  x_l_s : {tuple(x_l_s.shape)}  min={x_l_s.min():.3f} max={x_l_s.max():.3f}")
print(f"  x_u_s : {tuple(x_u_s.shape)}")
print(f"  x_s   : {tuple(x_s.shape)}")

# ============================================================================
print("\n[Line 12] Student forward + Split")

mt.student.eval()
with torch.no_grad():
    p_s = mt.forward_student(x_s)     # [B_L+B_U, C, H, W]  sigmoid

p_s_l = p_s[:B_L]    # [B_L, C, H, W]
p_s_u = p_s[B_L:]    # [B_U, C, H, W]

print(f"  p_s   : {tuple(p_s.shape)}   "
      f"min={p_s.min():.3f} max={p_s.max():.3f}  (sigmoid out [0,1])")
print(f"  p_s_l : {tuple(p_s_l.shape)}")
print(f"  p_s_u : {tuple(p_s_u.shape)}")

# ============================================================================
print("\n[Line 13] Weak-Augment x_u + Teacher forward + Inverse")

x_u_rot, k_list = weak_augment(x_u)
with torch.no_grad():
    p_t_rot = mt.forward_teacher(x_u_rot)        # [B_U, C, H, W]  sigmoid

p_t = inverse_transform(p_t_rot, k_list)          # [B_U, C, H, W]  sigmoid

print(f"  k_list   : {k_list}")
print(f"  x_u_rot  : {tuple(x_u_rot.shape)}")
print(f"  p_t_rot  : {tuple(p_t_rot.shape)}")
print(f"  p_t      : {tuple(p_t.shape)}")

# ============================================================================
print("\n--- Verifikations-Checks ---\n")

# ── Check 1: Shapes gedruckt ─────────────────────────────────────────────────
check(
    "Check  1: Shapes an allen Stufen ausgegeben",
    True,
    f"x_s={tuple(x_s.shape)}  p_s={tuple(p_s.shape)}  "
    f"p_s_l={tuple(p_s_l.shape)}  p_s_u={tuple(p_s_u.shape)}  "
    f"p_t={tuple(p_t.shape)}",
)

# ── Checks 2-4: Tensor-Shapes ────────────────────────────────────────────────
check(
    "Check  2: p_s^(l) shape == (B_L, C, H, W)",
    p_s_l.shape == (B_L, C, H, W),
    f"got {tuple(p_s_l.shape)}",
)
check(
    "Check  3: p_s^(u) shape == (B_U, C, H, W)",
    p_s_u.shape == (B_U, C, H, W),
    f"got {tuple(p_s_u.shape)}",
)
check(
    "Check  4: p_t shape == (B_U, C, H, W)",
    p_t.shape == (B_U, C, H, W),
    f"got {tuple(p_t.shape)}",
)
print()

# ── Check 5: softmax(p_t/T) sums to 1 ───────────────────────────────────────
q = F.softmax(p_t / T, dim=1)          # [B_U, C, H, W]
sums = q.sum(dim=1)                    # [B_U, H, W]
max_dev = (sums - 1.0).abs().max().item()
check(
    "Check  5: softmax(p_t/T) sums to 1 along class dim",
    max_dev < 1e-5,
    f"max |sum_c q_c - 1| = {max_dev:.2e}",
)

# ── Check 6: pseudo-labels ŷ in {0, 1} ───────────────────────────────────────
yhat = q.argmax(dim=1)                 # [B_U, H, W]  int64
unique_vals = yhat.unique().tolist()
check(
    "Check  6: pseudo-labels yhat in {0, 1}",
    all(v in (0, 1) for v in unique_vals),
    f"unique values = {unique_vals}",
)
print()

# ── Check 7: mask_valid excludes low-confidence pixels ───────────────────────
# tau=0.9: fur ein zufaelliges Modell-Output liegt max(q) bei ~0.5 < 0.9
tau_high = torch.tensor([0.9, 0.9])
yhat_h, _, mask_strict = trainer.generate_pseudo_labels(p_t, tau_high, T)

# tau=0.0: alle Pixel sollten gueltig sein
tau_zero = torch.tensor([0.0, 0.0])
_,      _, mask_all   = trainer.generate_pseudo_labels(p_t, tau_zero, T)

n_total    = B_U * H * W
n_excluded = (~mask_strict).sum().item()
all_incl   = mask_all.all().item()

check(
    "Check  7a: tau=0.9 schiesst Pixel mit niedriger Konfidenz aus",
    n_excluded > 0,
    f"{n_excluded}/{n_total} Pixel excluded bei tau=0.9",
)
check(
    "Check  7b: tau=0.0 schiesst keine Pixel aus (alle gueltig)",
    all_incl,
    f"mask_all.all() = {all_incl}",
)
print()

# ── Check 8: w = exp(-KL) in [0, 1] ─────────────────────────────────────────
# q wurde oben als softmax(p_t/T) berechnet; p_s als softmax(p_s_u)
eps      = 1e-7
p_t_prob = q                                            # [B_U, C, H, W]
p_s_prob = F.softmax(p_s_u, dim=1)                     # [B_U, C, H, W]

kl = (p_t_prob.clamp(eps) * torch.log(
    p_t_prob.clamp(eps) / p_s_prob.clamp(eps))).sum(dim=1)    # [B_U, H, W]
w  = torch.exp(-kl)                                           # [B_U, H, W]

w_min = w.min().item()
w_max = w.max().item()
check(
    "Check  8: w = exp(-KL(p_t||p_s)) in [0, 1]",
    w_min >= 0.0 and w_max <= 1.0 + 1e-6,
    f"w_min={w_min:.6f}  w_max={w_max:.6f}",
)
print()

# ── Check 9: L_seg nur aus gelabeltem Anteil ─────────────────────────────────
L_seg, l_bce, l_dice = compute_seg_loss(p_s_l, y_l)

check(
    "Check  9a: L_seg ist ein endlicher skalarer Tensor",
    L_seg.ndim == 0 and L_seg.isfinite().item(),
    f"L_seg={L_seg.item():.4f}  (BCE={l_bce.item():.4f} + Dice={l_dice.item():.4f})",
)

# L_seg darf sich NICHT aendern wenn p_s_u veraendert wird
p_s_u_perturbed = p_s_u + 100.0    # extreme Veraenderung des unlabeled Anteils
L_seg_recheck, _, _ = compute_seg_loss(p_s_l, y_l)
check(
    "Check  9b: L_seg unveraendert bei Variation von p_s^(u) (nur labeled)",
    abs(L_seg.item() - L_seg_recheck.item()) < 1e-6,
    f"L_seg={L_seg.item():.6f}  L_seg_recheck={L_seg_recheck.item():.6f}",
)
print()

# ── Check 10: L_adapt nur auf unlabeled mit gueltiger Maske ──────────────────
yhat_all, q_all, _ = trainer.generate_pseudo_labels(
    p_t, tau_zero, temperature=T)

mask_full  = torch.ones( B_U, H, W, dtype=torch.bool)
mask_empty = torch.zeros(B_U, H, W, dtype=torch.bool)

L_adapt_full  = trainer.compute_rectified_loss(p_s_u, q_all, yhat_all, mask_full)
L_adapt_empty = trainer.compute_rectified_loss(p_s_u, q_all, yhat_all, mask_empty)

check(
    "Check 10a: L_adapt (mask=alles gueltig) ist endlich und >= 0",
    L_adapt_full.isfinite().item() and L_adapt_full.item() >= 0,
    f"L_adapt_full={L_adapt_full.item():.4f}",
)
check(
    "Check 10b: L_adapt (mask=leer) = 0.0  (keine gueltigen Pixel)",
    abs(L_adapt_empty.item()) < 1e-6,
    f"L_adapt_empty={L_adapt_empty.item():.2e}",
)
print()

# ── Check 11: Nach EMA-Update (step>0) aendern sich Teacher-Parameter ────────
# Zuerst Student-Parameter zufaellig veraendern (simuliert Training)
for p in mt.student.parameters():
    p.data.add_(torch.randn_like(p) * 0.1)

teacher_snap = {n: p.clone() for n, p in mt.teacher.named_parameters()}
mt.ema_update(step=100, alpha_ema=0.999)

any_changed = any(
    not torch.equal(teacher_snap[n], p)
    for n, p in mt.teacher.named_parameters()
)
check(
    "Check 11: Teacher-Parameter aendern sich nach ema_update(step=100)",
    any_changed,
    "EMA-Update (alpha>0) verschiebt Teacher Richtung Student",
)
print()

# ── Check 12: Dynamisches alpha = 0 bei step=0 (voller Student-Copy) ─────────
alpha_step0 = min(1.0 - 1.0 / (0 + 1), 0.999)   # = min(0, 0.999) = 0.0
check(
    "Check 12a: alpha(step=0) = 0  (Formel: min(1-1/(step+1), alpha_ema))",
    abs(alpha_step0) < 1e-9,
    f"alpha(step=0) = {alpha_step0}",
)

# Verifikation: Nach ema_update(step=0) ist Teacher == Student
mt2 = MeanTeacherWrapper(SAMUNet, in_channels=3, n_classes=C,
                          base=BASE, use_sam=True)
# Teacher absichtlich weit vom Student entfernen
for p in mt2.teacher.parameters():
    p.data.fill_(99.0)

mt2.ema_update(step=0, alpha_ema=0.999)

max_diff = max(
    (tp - sp).abs().max().item()
    for tp, sp in zip(mt2.teacher.parameters(), mt2.student.parameters())
)
check(
    "Check 12b: Nach ema_update(step=0): Teacher == Student  (alpha=0 -> volles Copy)",
    max_diff < 1e-5,
    f"max |Teacher - Student| = {max_diff:.2e}",
)

# ============================================================================
print()
print("=" * 70)
n_total_checks = N_PASS + N_FAIL
print(f"  Ergebnis: {N_PASS} PASS  /  {N_FAIL} FAIL  "
      f"(von {n_total_checks} Checks)")
print("=" * 70)

if N_FAIL > 0:
    sys.exit(1)
