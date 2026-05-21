"""
Test des SAM-UNet Modells – Verifizierung gegen Yang et al. (2026).
"""

import torch
from model import SAMUNet, count_parameters, model_summary


def test_forward_pass():
    """Prüft Shapes durch alle Encoder/Decoder-Stufen."""
    print("=" * 60)
    print("  Test 1: Forward Pass – Shape-Verifizierung")
    print("=" * 60)

    model = SAMUNet(in_channels=1, n_classes=2, base=16)
    model.eval()

    x = torch.randn(2, 1, 512, 512)  # Batch=2
    with torch.no_grad():
        out = model(x)

    print(f"  Eingabe:  {list(x.shape)}")
    print(f"  Ausgabe:  {list(out.shape)}")
    print(f"  Bereich:  [{out.min():.4f}, {out.max():.4f}]")

    assert out.shape == (2, 2, 512, 512), f"Falsche Shape: {out.shape}"
    assert out.min() >= 0.0, "Sigmoid-Ausgabe < 0"
    assert out.max() <= 1.0, "Sigmoid-Ausgabe > 1"
    print("  → PASS\n")


def test_parameter_count():
    """Vergleicht Parameteranzahl mit Yang et al. Table 5."""
    print("=" * 60)
    print("  Test 2: Parameter-Vergleich mit Yang et al.")
    print("=" * 60)

    model = SAMUNet(in_channels=1, n_classes=2, base=16)
    params = count_parameters(model)

    # Yang et al. Table 5: APMT-SAM-UNet Inferenz = 2.207 M
    # Davon ist SAM-UNet das Student-Modell (= Inferenz-Modell)
    # Yang verwenden in_channels=3 (RGB), wir in_channels=1 (Graustufen)
    # Differenz: erste Conv-Schicht hat 3×16×3×3 = 432 vs 1×16×3×3 = 144
    # → ~288 Parameter weniger = ~0.0003 M → vernachlässigbar

    ref = 2.207
    own = params['total_M']
    diff = 100 * (own - ref) / ref

    print(f"  Yang et al. (Table 5, Inferenz):  {ref:.3f} M")
    print(f"  Eigenes Modell:                   {own:.3f} M")
    print(f"  Differenz:                        {diff:+.1f}%")
    print(f"  Hinweis: Yang in_ch=3, wir in_ch=1 → ~0.0003 M weniger erwartet")

    # Toleranz: ±20% (wegen in_channels-Unterschied und möglicher
    # Implementierungsdetails wie Bias-Terme)
    assert abs(diff) < 20, f"Parameterzahl weicht zu stark ab: {diff:.1f}%"
    print("  → PASS\n")


def test_sam_components():
    """Prüft SAM-Bausteine einzeln."""
    print("=" * 60)
    print("  Test 3: SAM-Komponenten (Gl. 1, 2, 3)")
    print("=" * 60)

    from model import SpatialAttention, ChannelAttention, SAM

    B, F_l, H, W = 2, 64, 128, 128
    x = torch.randn(B, F_l, H, W)
    g = torch.randn(B, F_l, H, W)

    # Spatial Attention – Gl. (1)
    sa = SpatialAttention(F_l=64, F_int=32)
    alpha = sa(x, g)
    assert alpha.shape == (B, 1, H, W), f"α Shape falsch: {alpha.shape}"
    assert alpha.min() >= 0 and alpha.max() <= 1, "α nicht in [0,1]"
    print(f"  Spatial Attention α: {list(alpha.shape)} ∈ [{alpha.min():.3f}, {alpha.max():.3f}]")

    # Channel Attention – Gl. (2)
    ca = ChannelAttention(F_l=64)
    beta = ca(x)
    assert beta.shape == (B, F_l, 1, 1), f"β Shape falsch: {beta.shape}"
    assert beta.min() >= 0 and beta.max() <= 1, "β nicht in [0,1]"
    print(f"  Channel Attention β: {list(beta.shape)} ∈ [{beta.min():.3f}, {beta.max():.3f}]")

    # SAM kombiniert – Gl. (3)
    sam = SAM(F_l=64)
    x_hat = sam(x, g)
    assert x_hat.shape == (B, F_l, H, W), f"x̂ Shape falsch: {x_hat.shape}"
    print(f"  SAM Ausgang x̂:      {list(x_hat.shape)}")

    print("  → PASS\n")


def test_different_input_sizes():
    """Prüft ob das Modell mit verschiedenen Eingabegrößen funktioniert."""
    print("=" * 60)
    print("  Test 4: Verschiedene Eingabegrößen")
    print("=" * 60)

    model = SAMUNet(in_channels=1, n_classes=2, base=16)
    model.eval()

    for size in [256, 512, 1024]:
        x = torch.randn(1, 1, size, size)
        with torch.no_grad():
            out = model(x)
        ok = out.shape == (1, 2, size, size)
        icon = "✓" if ok else "✗"
        print(f"  {icon} {size}×{size} → {list(out.shape)}")
        assert ok

    print("  → PASS\n")


def test_gradient_flow():
    """Prüft ob Gradienten durch alle Schichten fließen."""
    print("=" * 60)
    print("  Test 5: Gradient Flow")
    print("=" * 60)

    model = SAMUNet(in_channels=1, n_classes=2, base=16)
    model.train()

    x = torch.randn(1, 1, 512, 512)
    target = torch.randint(0, 2, (1, 512, 512)).long()

    out = model(x)
    # Simuliere Loss: CrossEntropy auf Klasse 1
    loss = torch.nn.functional.cross_entropy(out, target)
    loss.backward()

    # Prüfe ob alle Parameter Gradienten haben
    no_grad = []
    for name, param in model.named_parameters():
        if param.grad is None:
            no_grad.append(name)

    if no_grad:
        print(f"  ⚠ {len(no_grad)} Parameter ohne Gradient:")
        for n in no_grad[:5]:
            print(f"      {n}")
    else:
        print(f"  Alle {sum(1 for _ in model.parameters())} Parameter haben Gradienten")

    assert len(no_grad) == 0, f"{len(no_grad)} Parameter ohne Gradient"
    print("  → PASS\n")


def test_model_summary():
    """Zeigt vollständige Modell-Zusammenfassung."""
    print("=" * 60)
    print("  Test 6: Modell-Zusammenfassung")
    print("=" * 60)

    model = SAMUNet(in_channels=1, n_classes=2, base=16)
    model_summary(model)
    print()


if __name__ == '__main__':
    print("=" * 60)
    print("  cage_cv – SAM-UNet Modell-Tests")
    print("  Referenz: Yang et al. (2026), MSSP 243, 113653")
    print("=" * 60)

    test_forward_pass()
    test_sam_components()
    test_parameter_count()
    test_different_input_sizes()
    test_gradient_flow()
    test_model_summary()

    print("=" * 60)
    print("  Alle Tests bestanden.")
    print()
    print("  Projektstruktur:")
    print("    cage_cv/")
    print("    ├── config.py           ✅")
    print("    ├── mask_generator.py   ✅")
    print("    ├── dataset.py          ✅")
    print("    ├── model.py            ✅ SAM-UNet (Yang et al. Fig. 4)")
    print("    ├── train.py            ⬜ Phase 3")
    print("    ├── evaluate.py         ⬜ Phase 4")
    print("    └── centroid.py         ⬜ Phase 5")
    print("=" * 60)