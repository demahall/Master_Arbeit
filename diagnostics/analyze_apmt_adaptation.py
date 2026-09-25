#!/usr/bin/env python3
"""
analyze_apmt_adaptation.py — APMT Adaptation Diagnostik

Lädt einen APMT-Checkpoint und analysiert die Teacher-Konfidenz
auf der Target Domain:
  - n_valid / n_total Ratio (wie viele Pixel den Confidence-Filter passieren)
  - Adaptive Threshold tau_c pro Klasse
  - KL-Gewichte w zwischen Student und Teacher
  - Teacher-Konfidenzverteilung auf Target
  - Optional: Per-Frame Breakdown

Reine Analyse/Diagnostik – kein Unit-Test, keine Assertions. Laeuft auf
echten Checkpoints + echten Aufnahmen (nicht Teil von `python -m pytest
Yang_Algorithmus/tests/`).

Aufruf aus Projektwurzel (almahalli_thesis/):
  python -m Yang_Algorithmus.tools.analyze_apmt_adaptation \
      --checkpoint experiments/sam_unet_apmt/A_nach_B/run1_seed42/checkpoints/best_model.pt \
      --target_recording GMNS_6_5k_127N_noAir_norattle_001_OK \
      --batch_size 4 \
      --max_batches 50 \
      --output_csv debug_apmt_diagnostics.csv
"""

import argparse
import sys
from pathlib import Path
import csv

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ── Imports aus der Pipeline ──────────────────────────────────────────
try:
    from Yang_Algorithmus.pipeline.model import SAMUNet
    from Yang_Algorithmus.pipeline.dataset import UnlabeledCageDataset
    from Yang_Algorithmus.pipeline.training_apmt import strong_augment, weak_augment, inverse_transform
    from Yang_Algorithmus.tools.crop_selector import load_crop_for_recording
    from paths import BASE_TIF_DIR, get_output_dir
except ImportError:
    _root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(_root))
    from Yang_Algorithmus.pipeline.model import SAMUNet
    from Yang_Algorithmus.pipeline.dataset import UnlabeledCageDataset
    from Yang_Algorithmus.pipeline.training_apmt import strong_augment, weak_augment, inverse_transform
    from Yang_Algorithmus.tools.crop_selector import load_crop_for_recording
    from paths import BASE_TIF_DIR, get_output_dir


def load_apmt_checkpoint(checkpoint_path: Path, device: torch.device):
    """Lädt APMT-Checkpoint und gibt Teacher+Student + Threshold-State zurück."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if 'teacher_state_dict' not in ckpt:
        raise ValueError(
            f"Kein APMT-Checkpoint: 'teacher_state_dict' fehlt in {checkpoint_path}. "
            "Dieses Skript funktioniert nur mit APMT-Checkpoints."
        )

    cfg = ckpt.get('config', {})
    n_classes = cfg.get('n_classes', 2)
    base_channels = cfg.get('base_channels', 16)
    use_sam = cfg.get('use_sam', True)

    # Teacher laden
    teacher = SAMUNet(in_channels=3, n_classes=n_classes,
                      base=base_channels, use_sam=use_sam)
    teacher.load_state_dict(ckpt['teacher_state_dict'])
    teacher.to(device).eval()

    # Student laden
    student = SAMUNet(in_channels=3, n_classes=n_classes,
                      base=base_channels, use_sam=use_sam)
    student_key = 'student_state_dict' if 'student_state_dict' in ckpt else 'model'
    student.load_state_dict(ckpt[student_key])
    student.to(device).eval()

    # Threshold State
    threshold_state = ckpt.get('threshold_state', {})
    tau_t = threshold_state.get('tau_t', 0.5)
    p_c_t = threshold_state.get('p_c_t', torch.tensor([0.5, 0.5]))
    if isinstance(p_c_t, torch.Tensor):
        p_c_t = p_c_t.to(device)
    else:
        p_c_t = torch.tensor(p_c_t, device=device)

    epoch = ckpt.get('epoch', '?')
    iteration = ckpt.get('iteration', '?')

    print(f"[INFO] Checkpoint geladen: Epoch {epoch}, Iteration {iteration}")
    print(f"[INFO] Architektur: SAMUNet(base_channels={base_channels}, use_sam={use_sam})")
    print(f"[INFO] Threshold State: tau_t={tau_t:.6f}, p_c_t={p_c_t.cpu().numpy()}")

    return teacher, student, tau_t, p_c_t, cfg


def compute_adaptive_thresholds(p_c_t: torch.Tensor, tau_t: float) -> torch.Tensor:
    """Gl. 7: tau_c_t = (p_c_t / max(p_c_t)) * tau_t"""
    return (p_c_t / p_c_t.max()) * tau_t


@torch.no_grad()
def analyze_batch(teacher, student, x_u, tau_c, temperature=1.0, sigma_noise=0.05):
    """
    Analysiert einen Target-Batch.

    Reproduziert Algorithm 1, Lines 10-13 exakt: Teacher sieht weak-augmented
    (90°-rotiertes) x_u, zurückrotiert vor der Auswertung; Student sieht
    strong-augmented (Gauss-Rauschen) x_u — sonst würden KL/w hier eine
    optimistischere Übereinstimmung zeigen als tatsächlich im Training.

    Returns dict mit: valid_ratio, Konfidenz-Stats, KL-Stats, w-Stats,
    per-class Breakdown.
    """
    # ── Teacher Forward (Line 13: weak augment → forward → inverse rotate) ──
    x_u_weak, k_list = weak_augment(x_u)
    teacher_logits_rot = teacher(x_u_weak)
    teacher_logits = inverse_transform(teacher_logits_rot, k_list)

    # ── Student Forward (Line 10-12: strong augment → forward) ──
    x_u_tilde = strong_augment(x_u, sigma_noise)
    student_logits = student(x_u_tilde)

    # SAMUNet gibt Sigmoid zurück; training_apmt.py wendet F.softmax direkt an
    q = F.softmax(teacher_logits / temperature, dim=1)   # (B, 2, H, W)
    p_s = F.softmax(student_logits, dim=1)                # (B, 2, H, W)

    # ── Pseudo-Labels + Confidence ──
    max_q, pred_class = q.max(dim=1)                      # (B, H, W), arg max for pred_class, max_q for 2 channel probability

    # ── Valid Mask (Gl. 7) ──
    tau_per_pixel = tau_c[pred_class]                      # (B, H, W)
    mask_valid = max_q > tau_per_pixel                     # (B, H, W)

    n_total = mask_valid.numel()
    n_valid = mask_valid.sum().item()

    # ── Per-Class ──
    n_classes = 2
    per_class_valid, per_class_total = {}, {}
    for c in range(n_classes):
        cm = (pred_class == c)
        per_class_total[c] = cm.sum().item()
        per_class_valid[c] = (mask_valid & cm).sum().item()

    # ── Confidence Stats ──
    max_q_np = max_q.flatten().cpu().numpy()
    pcts = np.percentile(max_q_np, [5, 25, 50, 75, 95])

    # ── KL(Teacher || Student) ──
    eps = 1e-8
    kl = (q * (torch.log(q + eps) - torch.log(p_s + eps))).sum(dim=1)  # (B,H,W)
    kl_np = kl.flatten().cpu().numpy()

    # ── Rektifikations-Gewichte ──
    w = torch.exp(-kl)
    w_np = w.flatten().cpu().numpy()

    kl_valid_np = kl[mask_valid].cpu().numpy() if n_valid > 0 else np.array([0.0])
    w_valid_np = w[mask_valid].cpu().numpy() if n_valid > 0 else np.array([0.0])

    return {
        'n_total': n_total, 'n_valid': n_valid,
        'valid_ratio': n_valid / n_total if n_total else 0.0,
        'mean_max_conf': float(max_q_np.mean()),
        'median_max_conf': float(np.median(max_q_np)),
        'conf_p5': float(pcts[0]), 'conf_p25': float(pcts[1]),
        'conf_p50': float(pcts[2]), 'conf_p75': float(pcts[3]),
        'conf_p95': float(pcts[4]),
        'per_class_valid': per_class_valid,
        'per_class_total': per_class_total,
        'kl_mean_all': float(kl_np.mean()),
        'kl_median_all': float(np.median(kl_np)),
        'kl_mean_valid': float(kl_valid_np.mean()),
        'w_mean_all': float(w_np.mean()),
        'w_mean_valid': float(w_valid_np.mean()),
        'w_below_05_all': float((w_np < 0.5).mean()),
        'w_below_05_valid': float((w_valid_np < 0.5).mean()) if n_valid else 0.0,
    }


def print_summary(results, tau_t, tau_c):
    """Zusammenfassende Diagnose-Statistiken."""
    n = len(results)
    if not n:
        print("[WARN] Keine Batches analysiert.")
        return

    vr = [r['valid_ratio'] for r in results]
    total_valid = sum(r['n_valid'] for r in results)
    total_px = sum(r['n_total'] for r in results)
    global_vr = total_valid / total_px

    names = {0: 'Hintergrund', 1: 'Käfig'}
    pc_valid = {c: sum(r['per_class_valid'].get(c, 0) for r in results) for c in range(2)}
    pc_total = {c: sum(r['per_class_total'].get(c, 0) for r in results) for c in range(2)}

    print("\n" + "=" * 70)
    print("  APMT ADAPTATION DIAGNOSTIK — ZUSAMMENFASSUNG")
    print("=" * 70)
    print(f"\n  Batches: {n}   Pixel gesamt: {total_px:,}   Valide: {total_valid:,}")
    print(f"  Globale Valid Ratio: {global_vr:.4f} ({global_vr*100:.2f}%)")

    print(f"\n── Thresholds ──────────────────────────────────────────")
    print(f"  tau_t = {tau_t:.6f}")
    for c in range(2):
        print(f"  tau_c[{c}] ({names[c]:>13}) = {tau_c.cpu().numpy()[c]:.6f}")

    print(f"\n── Valid Ratio / Batch ─────────────────────────────────")
    print(f"  Mean={np.mean(vr):.4f}  Std={np.std(vr):.4f}  "
          f"Min={np.min(vr):.4f}  Max={np.max(vr):.4f}")

    print(f"\n── Per-Class ───────────────────────────────────────────")
    for c in range(2):
        t = pc_total[c]
        v = pc_valid[c]
        print(f"  {names[c]:>13}: {v:>10,} / {t:>10,}  "
              f"({v/t*100:.2f}% valid)" if t else f"  {names[c]:>13}: keine Pixel")

    print(f"\n── Teacher Konfidenz ───────────────────────────────────")
    print(f"  Mean max_conf: {np.mean([r['mean_max_conf'] for r in results]):.4f}")
    # Mittelung der Per-Batch-Perzentile über alle Batches (statt nur Batch 1) —
    # exakte globale Perzentile bräuchten alle Rohwerte im Speicher, diese
    # Näherung ist für die Diagnose ausreichend (Batches sind ~gleich groß).
    p5  = np.mean([r['conf_p5']  for r in results])
    p25 = np.mean([r['conf_p25'] for r in results])
    p50 = np.mean([r['conf_p50'] for r in results])
    p75 = np.mean([r['conf_p75'] for r in results])
    p95 = np.mean([r['conf_p95'] for r in results])
    print(f"  Percentile (Ø über {n} Batches): p5={p5:.3f}  p25={p25:.3f}  "
          f"p50={p50:.3f}  p75={p75:.3f}  p95={p95:.3f}")

    kl_all = np.mean([r['kl_mean_all'] for r in results])
    kl_val = np.mean([r['kl_mean_valid'] for r in results])
    print(f"\n── KL-Divergenz ────────────────────────────────────────")
    print(f"  Mean KL (alle):   {kl_all:.6f}")
    print(f"  Mean KL (valide): {kl_val:.6f}")

    w_all = np.mean([r['w_mean_all'] for r in results])
    w_val = np.mean([r['w_mean_valid'] for r in results])
    wb_all = np.mean([r['w_below_05_all'] for r in results])
    print(f"\n── Rektifikations-Gewichte w ────────────────────────────")
    print(f"  Mean w (alle): {w_all:.4f}    Mean w (valide): {w_val:.4f}")
    print(f"  Anteil w < 0.5: {wb_all*100:.2f}%")

    # ── DIAGNOSE ──
    print(f"\n── DIAGNOSE ────────────────────────────────────────────")
    if global_vr < 0.05:
        print("  ⚠️  KRITISCH: < 5% Valid Ratio!")
        print("     Teacher ist zu unsicher auf Target.")
        print("     Adaptation steckt fest (Teufelskreis).")
        print("     → EMA decay verringern ODER mehr Epochen")
        print("     → Oder Domain Gap zu groß für diese Aufnahme")
    elif global_vr < 0.20:
        print("  ⚠️  NIEDRIG: 5–20%. Teacher unsicher, aber nicht blockiert.")
        print("     → Mehr Epochen könnten helfen.")
    elif global_vr < 0.50:
        print("  ℹ️  MODERAT: 20–50%. Teacher filtert vorsichtig.")
    else:
        print("  ✅ GESUND: > 50%. Threshold-Filter ist nicht das Problem.")

    if kl_all > 0.5:
        print(f"  ⚠️  Hohe KL ({kl_all:.4f}): Student/Teacher stark uneinig auf Target.")
    print("=" * 70)


def save_csv(results, path):
    """Per-Batch CSV."""
    fields = [
        'batch_idx', 'n_total', 'n_valid', 'valid_ratio',
        'mean_max_conf', 'conf_p5', 'conf_p25', 'conf_p50', 'conf_p75', 'conf_p95',
        'class0_valid', 'class0_total', 'class1_valid', 'class1_total',
        'kl_mean_all', 'kl_mean_valid', 'w_mean_all', 'w_mean_valid', 'w_below_05_all',
    ]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, r in enumerate(results):
            w.writerow({
                'batch_idx': i,
                'n_total': r['n_total'], 'n_valid': r['n_valid'],
                'valid_ratio': f"{r['valid_ratio']:.6f}",
                'mean_max_conf': f"{r['mean_max_conf']:.6f}",
                'conf_p5': f"{r['conf_p5']:.6f}", 'conf_p25': f"{r['conf_p25']:.6f}",
                'conf_p50': f"{r['conf_p50']:.6f}", 'conf_p75': f"{r['conf_p75']:.6f}",
                'conf_p95': f"{r['conf_p95']:.6f}",
                'class0_valid': r['per_class_valid'].get(0, 0),
                'class0_total': r['per_class_total'].get(0, 0),
                'class1_valid': r['per_class_valid'].get(1, 0),
                'class1_total': r['per_class_total'].get(1, 0),
                'kl_mean_all': f"{r['kl_mean_all']:.6f}",
                'kl_mean_valid': f"{r['kl_mean_valid']:.6f}",
                'w_mean_all': f"{r['w_mean_all']:.6f}",
                'w_mean_valid': f"{r['w_mean_valid']:.6f}",
                'w_below_05_all': f"{r['w_below_05_all']:.6f}",
            })
    print(f"\n[INFO] CSV gespeichert: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="APMT Adaptation Diagnostik",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help="Pfad zum APMT-Checkpoint")
    parser.add_argument('--target_recording', type=str, required=True,
                        help="Ordnername der Target-Aufnahme")
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--max_batches', type=int, default=0,
                        help="0 = alle Batches")
    parser.add_argument('--output_csv', type=Path, default=None)
    parser.add_argument('--temperature', type=float, default=None,
                        help="Override der im Checkpoint gespeicherten Softmax-Temperatur")
    parser.add_argument('--skip-crop-confirm', action='store_true', default=True)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Device: {device}")

    teacher, student, tau_t, p_c_t, cfg = load_apmt_checkpoint(args.checkpoint, device)
    tau_c = compute_adaptive_thresholds(p_c_t, tau_t)
    print(f"[INFO] Adaptive Thresholds tau_c: {tau_c.cpu().numpy()}")

    # Temperature/sigma_noise aus dem im Checkpoint gespeicherten TrainConfig
    # übernehmen (DD#48: config.json/config-Dict wird pro Run mitgespeichert),
    # damit die Diagnose exakt mit den Werten des tatsächlichen Trainingslaufs
    # rechnet statt mit Skript-eigenen Defaults, die davon abweichen könnten.
    temperature = args.temperature if args.temperature is not None else cfg.get('temperature', 1.0)
    sigma_noise = cfg.get('sigma_noise', 0.05)
    print(f"[INFO] temperature={temperature}  sigma_noise={sigma_noise}")

    use_adaptive_threshold = cfg.get('use_adaptive_threshold', True)
    use_kl_rectification = cfg.get('use_kl_rectification', True)
    if not use_adaptive_threshold or not use_kl_rectification:
        print(
            "\n[WARN] Dieser Checkpoint wurde mit "
            f"use_adaptive_threshold={use_adaptive_threshold}, "
            f"use_kl_rectification={use_kl_rectification} trainiert (WSMT-Modus). "
            "Im Training wurden Threshold-Filter bzw. KL-Rektifikation dadurch "
            "ignoriert (alle Pixel galten als valide / w=1) — die valid_ratio- "
            "und KL/w-Diagnostik unten ist dann rein illustrativ und beschreibt "
            "NICHT, was den Trainings-Loss tatsächlich gegatet hat.\n"
        )

    target_dir = BASE_TIF_DIR / args.target_recording
    if not target_dir.exists():
        print(f"[ERROR] Target nicht gefunden: {target_dir}")
        sys.exit(1)

    out_dir = get_output_dir('yang', target_dir)
    crop_config, crop_source = load_crop_for_recording(target_dir, out_dir)
    print(f"[INFO] Crop-Config Quelle: {crop_source}")
    target_dataset = UnlabeledCageDataset(tif_dir=target_dir, crop_config=crop_config)
    print(f"[INFO] Target: {len(target_dataset)} Bilder aus {target_dir.name}")

    loader = DataLoader(target_dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=0,
                        pin_memory=(device.type == 'cuda'))

    n_batches = min(args.max_batches, len(loader)) if args.max_batches else len(loader)
    print(f"\n[INFO] Analysiere {n_batches} Batches...")
    print("-" * 50)

    results = []
    for idx, batch in enumerate(loader):
        if idx >= n_batches:
            break
        x_u = batch[0].to(device) if isinstance(batch, (list, tuple)) else batch.to(device)
        r = analyze_batch(teacher, student, x_u, tau_c, temperature, sigma_noise)
        results.append(r)
        if (idx + 1) % 10 == 0 or idx == 0:
            print(f"  Batch {idx+1:>4d}/{n_batches}: "
                  f"valid={r['valid_ratio']:.4f}  conf={r['mean_max_conf']:.4f}  "
                  f"kl={r['kl_mean_all']:.4f}  w={r['w_mean_all']:.4f}")

    print_summary(results, tau_t, tau_c)
    if args.output_csv:
        save_csv(results, args.output_csv)


if __name__ == '__main__':
    main()