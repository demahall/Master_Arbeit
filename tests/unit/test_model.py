"""
Test des SAM-UNet Modells – Verifizierung gegen Yang et al. (2026).
"""

import torch
from Yang_Algorithmus.pipeline.model import SAMUNet, MeanTeacherWrapper, count_parameters, model_summary, submodule_parameter_breakdown


def test_forward_pass():
    """Prüft Shapes durch alle Encoder/Decoder-Stufen."""
    print("=" * 60)
    print("  Test 1: Forward Pass – Shape-Verifizierung")
    print("=" * 60)

    model = SAMUNet(in_channels=3, n_classes=2, base=16)
    model.eval()

    x = torch.randn(1, 3, 512, 512)  # Batch=1
    with torch.no_grad():
        out = model(x)

    print(f"  Eingabe:  {list(x.shape)}")
    print(f"  Ausgabe:  {list(out.shape)}")
    print(f"  Bereich:  [{out.min():.4f}, {out.max():.4f}]")

    assert out.shape == (1, 2, 512, 512), f"Falsche Shape: {out.shape}"
    assert out.min() >= 0.0, "Sigmoid-Ausgabe < 0"
    assert out.max() <= 1.0, "Sigmoid-Ausgabe > 1"
    print("  -> PASS\n")


def test_parameter_count():
    """Vergleicht Parameteranzahl mit Yang et al. Table 5."""
    print("=" * 60)
    print("  Test 2: Parameter-Vergleich mit Yang et al.")
    print("=" * 60)

    model = SAMUNet(in_channels=3, n_classes=2, base=16)
    params = count_parameters(model)

    # Yang et al. Table 5: APMT-SAM-UNet Inferenz = 2.207 M
    # → ~288 Parameter weniger = ~0.0003 M → vernachlässigbar

    ref = 2.207
    own = params['total_M']
    diff = 100 * (own - ref) / ref

    print(f"  Yang et al. (Table 5, Inferenz):  {ref:.3f} M")
    print(f"  Eigenes Modell:                   {own:.3f} M")
    print(f"  Differenz:                        {diff:+.1f}%")


    # Toleranz: ±20% (wegen in_channels-Unterschied und möglicher
    # Implementierungsdetails wie Bias-Terme)
    assert abs(diff) < 20, f"Parameterzahl weicht zu stark ab: {diff:.1f}%"
    print("  -> PASS\n")


def test_sam_components():
    """Prüft SAM-Bausteine einzeln (nach T1: F_g = 2·F_l, g auf halber Auflösung)."""
    print("=" * 60)
    print("  Test 3: SAM-Komponenten (Gl. 1, 2, 3)")
    print("=" * 60)

    from Yang_Algorithmus.pipeline.model import SpatialAttention, ChannelAttention, SAM

    B, F_l, F_g, H, W = 2, 64, 128, 128, 128
    x = torch.randn(B, F_l, H, W)
    g = torch.randn(B, F_g, H // 2, W // 2)   # Gate: halbe Auflösung, doppelte Kanäle

    # Spatial Attention – Gl. (1): α auf Gate-Auflösung, hochgesampelt auf x-Auflösung
    sa = SpatialAttention(F_l=F_l, F_g=F_g, F_int=F_l // 2)
    alpha = sa(x, g)
    assert alpha.shape == (B, 1, H, W), f"α Shape falsch: {alpha.shape}"
    assert alpha.min() >= 0 and alpha.max() <= 1, "α nicht in [0,1]"
    print(f"  SpatialAttention alpha: {list(alpha.shape)} in [{alpha.min():.3f}, {alpha.max():.3f}]")

    # Channel Attention – Gl. (2): operiert auf vollaufgelöstem x
    ca = ChannelAttention(F_l=F_l)
    beta = ca(x)
    assert beta.shape == (B, F_l, 1, 1), f"β Shape falsch: {beta.shape}"
    assert beta.min() >= 0 and beta.max() <= 1, "β nicht in [0,1]"
    print(f"  ChannelAttention beta: {list(beta.shape)} in [{beta.min():.3f}, {beta.max():.3f}]")

    # SAM kombiniert – Gl. (3)
    sam = SAM(F_l=F_l, F_g=F_g)
    x_hat = sam(x, g)
    assert x_hat.shape == (B, F_l, H, W), f"x_hat Shape falsch: {x_hat.shape}"
    print(f"  SAM x_hat:           {list(x_hat.shape)}")

    print("  -> PASS\n")


def test_submodule_parameter_breakdown():
    """T5: Parameter pro Submodul – Lücke zu Yang et al. lokalisieren."""
    print("=" * 60)
    print("  Test T5: Submodul-Parameter-Breakdown")
    print("=" * 60)

    model = SAMUNet(in_channels=3, n_classes=2, base=16)
    breakdown = submodule_parameter_breakdown(model)

    total_from_submodules = sum(breakdown.values())
    total_model = sum(p.numel() for p in model.parameters())

    col_w = 14
    print(f"  {'Submodul':<{col_w}}  {'Parameter':>12}  {'[M]':>8}")
    print("  " + "-" * (col_w + 24))
    for name, n in breakdown.items():
        print(f"  {name:<{col_w}}  {n:>12,}  {n/1e6:>8.4f}")
    print("  " + "-" * (col_w + 24))
    print(f"  {'Summe':<{col_w}}  {total_from_submodules:>12,}  {total_from_submodules/1e6:>8.4f}")
    print(f"  {'Modell total':<{col_w}}  {total_model:>12,}  {total_model/1e6:>8.4f}")

    assert total_from_submodules == total_model, (
        f"Submodul-Summe {total_from_submodules} != Modell-Total {total_model}"
    )
    print("  Sanity-Check: Summe == Modell-Total -> OK")

    yang_ref = 2_207_000
    gap = yang_ref - total_model
    print(f"\n  Yang-Referenz:  {yang_ref:>12,}  ({yang_ref/1e6:.3f} M)")
    print(f"  Luecke:         {gap:>12,}  ({gap/1e6:.4f} M)")

    # T7 (implementiert): Upsample+Conv3x3 gewaehlt (vs. ConvTranspose2d)
    # Begruendung: Encoder-Symmetrie (MaxPool+Conv3x3 <-> Upsample+Conv3x3),
    #              kein Checkerboard-Risiko; Parameterzahl als Tiebreaker.
    # Conv3x3(256->128): 256*128*9+128 = 295040  (statt ConvTranspose: 131200)
    # Mehrparameter je Stufe:
    up_added = {
        'up4': (256*128*9+128) - (256*128*4+128),   # +163840
        'up3': (128*64*9+64)   - (128*64*4+64),     # +40960
        'up2': (64*32*9+32)    - (64*32*4+32),      # +10240
        'up1': (32*16*9+16)    - (32*16*4+16),      # +2560
    }
    total_up_added = sum(up_added.values())
    print(f"\n  T7 (implementiert) - Upsample+Conv3x3 Parameterbeitrag:")
    for k, v in up_added.items():
        print(f"    {k}: +{v:,}")
    print(f"    gesamt: +{total_up_added:,}  ({total_up_added/1e6:.4f} M)")
    residual = gap - total_up_added
    print(f"    verbleibende Luecke nach T7: {residual:,}  ({residual/1e6:.4f} M)")

    print("\n  -> PASS\n")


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
        icon = "OK" if ok else "FAIL"
        print(f"  {icon} {size}x{size} -> {list(out.shape)}")
        assert ok

    print("  -> PASS\n")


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
        print(f"  WARN: {len(no_grad)} Parameter ohne Gradient:")
        for n in no_grad[:5]:
            print(f"      {n}")
    else:
        print(f"  Alle {sum(1 for _ in model.parameters())} Parameter haben Gradienten")

    assert len(no_grad) == 0, f"{len(no_grad)} Parameter ohne Gradient"
    print("  -> PASS\n")


def test_flops_count():
    """T6: GFLOPs berechnen und gegen Yang et al. 16.917 G vergleichen.

    Vergleicht zwei Encoder-Reihenfolgen:
      - conv->pool (T2, aktuell): Conv auf hoeherer Aufloesung -> mehr FLOPs
      - pool->conv (alt, vor T2): Conv auf niedrigerer Aufloesung -> weniger FLOPs

    Hinweis: thop zaehlt MACs (Multiply-Accumulate). GFLOPs = 2 x GMACs.
    Yang's 16.917 G bezieht sich auf Input 768x768 (wir nutzen 512x512).
    """
    print("=" * 60)
    print("  Test T6: FLOPs-Vergleich gegen Yang et al. 16.917 G")
    print("=" * 60)

    try:
        from thop import profile as thop_profile
    except ImportError:
        print("  SKIP: thop nicht installiert (pip install thop)")
        return

    dummy = torch.randn(1, 3, 512, 512)
    yang_gflops = 16.917

    # ── Aktuell: conv->pool (T2 implementiert) ───────────
    model_t2 = SAMUNet(in_channels=3, n_classes=2, base=16)
    model_t2.eval()
    macs_t2, _ = thop_profile(model_t2, inputs=(dummy,), verbose=False)
    gflops_t2 = 2 * macs_t2 / 1e9
    gmacs_t2 = macs_t2 / 1e9

    # ── Alt: pool->conv (Encoder vor T2) ─────────────────
    class _SAMUNetPoolConv(SAMUNet):
        """Encoder-Reihenfolge vor T2 (pool->conv) fuer FLOPs-Vergleich."""
        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            e4 = self.enc4(self.pool(e3))
            bn = self.bottleneck(self.pool(e4))
            d4_up = self.up4(bn)
            e4_att = self.sam4(x=e4, g=bn)
            d4 = self.dec4(torch.cat([e4_att, d4_up], dim=1))
            d3_up = self.up3(d4)
            e3_att = self.sam3(x=e3, g=d4)
            d3 = self.dec3(torch.cat([e3_att, d3_up], dim=1))
            d2_up = self.up2(d3)
            e2_att = self.sam2(x=e2, g=d3)
            d2 = self.dec2(torch.cat([e2_att, d2_up], dim=1))
            d1_up = self.up1(d2)
            e1_att = self.sam1(x=e1, g=d2)
            d1 = self.dec1(torch.cat([e1_att, d1_up], dim=1))
            return self.sigmoid(self.out_conv(d1))

    model_old = _SAMUNetPoolConv(in_channels=3, n_classes=2, base=16)
    model_old.eval()
    macs_old, _ = thop_profile(model_old, inputs=(dummy,), verbose=False)
    gflops_old = 2 * macs_old / 1e9
    gmacs_old = macs_old / 1e9

    # ── Ausgabe Tabelle ───────────────────────────────────
    W = 30
    print(f"  Eingabe: {list(dummy.shape)}")
    print()
    print(f"  {'Variante':<{W}} {'GMACs':>8}  {'GFLOPs':>8}")
    print("  " + "-" * (W + 20))
    print(f"  {'Conv->Pool (T2, aktuell)':<{W}} {gmacs_t2:>8.3f}  {gflops_t2:>8.3f}")
    print(f"  {'Pool->Conv (alt, vor T2)':<{W}} {gmacs_old:>8.3f}  {gflops_old:>8.3f}")
    print(f"  {'Yang Referenz @ 768x768':<{W}} {'---':>8}  {yang_gflops:>8.3f}")
    print()

    diff_t2  = 100 * (gflops_t2  - yang_gflops) / yang_gflops
    diff_old = 100 * (gflops_old - yang_gflops) / yang_gflops
    delta_t2 = gflops_t2 - gflops_old
    print(f"  T2 (aktuell) vs. Yang:   {diff_t2:+.1f}%")
    print(f"  Alt (pool->conv) vs Yang: {diff_old:+.1f}%")
    print(f"  FLOPs-Zunahme durch T2:  +{delta_t2:.3f} G")
    print()

    # Skalierung auf Yangs 768x768 Input (FLOPs ~ H*W fuer Convolutions)
    scale_768 = (768 * 768) / (512 * 512)  # 2.25x
    gflops_t2_scaled = gflops_t2 * scale_768
    diff_scaled = 100 * (gflops_t2_scaled - yang_gflops) / yang_gflops
    print(f"  Skalierung 512->768 (Faktor {scale_768:.2f}x, nur Naeherung):")
    print(f"    T2 @ 768x768 (geschaetzt): {gflops_t2_scaled:.3f} G  ({diff_scaled:+.1f}% zu Yang)")
    print()

    # T2 muss mehr FLOPs als pool->conv liefern (bestaetigt hoehere Encoder-Aufloesung)
    assert gflops_t2 > gflops_old, "T2 muss mehr FLOPs haben als pool->conv"
    print("  T2 hat mehr FLOPs als pool->conv: Conv auf hoeherer Aufloesung bestaetigt.")
    print("  -> PASS\n")


def test_model_summary():
    """Zeigt vollständige Modell-Zusammenfassung."""
    print("=" * 60)
    print("  Test 6: Modell-Zusammenfassung")
    print("=" * 60)

    model = SAMUNet(in_channels=1, n_classes=2, base=16)
    model_summary(model)
    print()


# ===========================================================================
# T-APMT-01: MeanTeacherWrapper Unit-Tests
# ===========================================================================

def _small_wrapper():
    """Erstellt MeanTeacherWrapper mit kleinem Modell (base=4) für schnelle Tests."""
    return MeanTeacherWrapper(SAMUNet, in_channels=1, n_classes=2, base=4)


def test_mean_teacher_requires_grad():
    """T-APMT-01: Teacher hat requires_grad=False für alle Parameter."""
    print("=" * 60)
    print("  T-APMT-01 Test 1: Teacher.requires_grad == False")
    print("=" * 60)

    wrapper = _small_wrapper()

    teacher_grad_params = [
        name for name, p in wrapper.teacher.named_parameters()
        if p.requires_grad
    ]
    student_grad_params = [
        name for name, p in wrapper.student.named_parameters()
        if p.requires_grad
    ]

    print(f"  Teacher-Parameter mit requires_grad=True:  {len(teacher_grad_params)}")
    print(f"  Student-Parameter mit requires_grad=True:  {len(student_grad_params)}")

    assert len(teacher_grad_params) == 0, (
        f"Teacher hat {len(teacher_grad_params)} Parameter mit requires_grad=True"
    )
    assert len(student_grad_params) > 0, "Student hat keine trainierbaren Parameter"
    print("  -> PASS\n")


def test_mean_teacher_ema_step0_full_copy():
    """T-APMT-01: ema_update(step=0) → α=0 → Teacher = Student (vollständige Kopie)."""
    print("=" * 60)
    print("  T-APMT-01 Test 2: ema_update(step=0) => alpha=0 => Teacher == Student")
    print("=" * 60)

    wrapper = _small_wrapper()

    # Student-Gewichte verändern (damit Init-Gleichheit nicht trivial erfüllt ist)
    with torch.no_grad():
        for p in wrapper.student.parameters():
            p.data.fill_(3.14)

    wrapper.ema_update(step=0)  # α = min(1 - 1/1, 0.999) = 0 → volle Kopie

    for (name_s, param_s), (_, param_t) in zip(
        wrapper.student.named_parameters(), wrapper.teacher.named_parameters()
    ):
        assert torch.allclose(param_t.data, param_s.data), (
            f"Mismatch bei {name_s}: Teacher {param_t.data.mean():.4f} ≠ Student {param_s.data.mean():.4f}"
        )

    print("  alpha=0 bei step=0: Teacher-Params == Student-Params OK")
    print("  -> PASS\n")


def test_mean_teacher_ema_step999():
    """T-APMT-01: ema_update(step=999) → α=0.999 → θ_t = 0.999·θ_t + 0.001·θ_s."""
    print("=" * 60)
    print("  T-APMT-01 Test 3: ema_update(step=999) => alpha=0.999")
    print("=" * 60)

    wrapper = _small_wrapper()
    alpha = 0.999

    # Definierte Ausgangswerte setzen
    with torch.no_grad():
        for p in wrapper.teacher.parameters():
            p.data.fill_(1.0)
        for p in wrapper.student.parameters():
            p.data.fill_(0.0)

    wrapper.ema_update(step=999, alpha_ema=alpha)
    # Erwartet: θ_t = 0.999·1.0 + 0.001·0.0 = 0.999

    for name, param_t in wrapper.teacher.named_parameters():
        expected = alpha * 1.0 + (1.0 - alpha) * 0.0
        assert abs(param_t.data.mean().item() - expected) < 1e-6, (
            f"Mismatch bei {name}: got {param_t.data.mean():.6f}, expected {expected:.6f}"
        )

    print(f"  alpha={alpha} bei step=999: t = {alpha}*1.0 + {1-alpha}*0.0 = {alpha} OK")
    print("  -> PASS\n")


def test_mean_teacher_forward_shapes():
    """T-APMT-01: forward_student und forward_teacher liefern korrekte Output-Shapes."""
    print("=" * 60)
    print("  T-APMT-01 Test 4: forward_student / forward_teacher Shapes")
    print("=" * 60)

    wrapper = _small_wrapper()
    wrapper.train()  # Student im Train-Modus

    x = torch.randn(2, 1, 256, 256)  # Batch=2 für realistischeren Test

    out_s = wrapper.forward_student(x)
    out_t = wrapper.forward_teacher(x)

    expected = (2, 2, 256, 256)
    print(f"  forward_student: {list(out_s.shape)}")
    print(f"  forward_teacher: {list(out_t.shape)}")

    assert out_s.shape == expected, f"Student-Shape falsch: {out_s.shape}"
    assert out_t.shape == expected, f"Teacher-Shape falsch: {out_t.shape}"

    # Teacher darf keine Gradienten aufbauen
    assert out_t.grad_fn is None, "Teacher-Output hat grad_fn – sollte kein Gradient haben"

    # Teacher muss trotz wrapper.train() im eval-Modus sein
    assert not wrapper.teacher.training, "Teacher ist im train()-Modus – muss eval bleiben"
    assert wrapper.student.training, "Student ist nicht im train()-Modus"

    print("  Kein grad_fn im Teacher-Output OK")
    print("  Teacher.training == False, Student.training == True OK")
    print("  -> PASS\n")


# ===========================================================================
# T-APMT-02: use_sam Flag Unit-Tests
# ===========================================================================

def test_use_sam_false_output_shape():
    """T-APMT-02: use_sam=False liefert korrekte Output-Shape und keine SAM-Attribute."""
    print("=" * 60)
    print("  T-APMT-02 Test 1: use_sam=False -> valide Output-Shape")
    print("=" * 60)

    model = SAMUNet(in_channels=3, n_classes=2, base=16, use_sam=False)
    model.eval()

    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        out = model(x)

    print(f"  Eingabe:  {list(x.shape)}")
    print(f"  Ausgabe:  {list(out.shape)}")
    print(f"  Bereich:  [{out.min():.4f}, {out.max():.4f}]")

    assert out.shape == (1, 2, 512, 512), f"Falsche Shape: {out.shape}"
    assert out.min() >= 0.0 and out.max() <= 1.0, "Sigmoid-Ausgabe ausserhalb [0,1]"

    for sam_name in ('sam1', 'sam2', 'sam3', 'sam4'):
        assert not hasattr(model, sam_name), f"{sam_name} existiert obwohl use_sam=False"
    print("  Keine SAM-Attribute bei use_sam=False OK")
    print("  -> PASS\n")


def test_use_sam_true_regression():
    """T-APMT-02: use_sam=True (Default) verhält sich identisch zur bisherigen SAMUNet-Implementierung."""
    print("=" * 60)
    print("  T-APMT-02 Test 2: use_sam=True -> Regressions-Test")
    print("=" * 60)

    model = SAMUNet(in_channels=3, n_classes=2, base=16, use_sam=True)
    model.eval()

    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        out = model(x)

    assert out.shape == (1, 2, 512, 512), f"Falsche Shape: {out.shape}"
    assert out.min() >= 0.0 and out.max() <= 1.0, "Sigmoid-Ausgabe ausserhalb [0,1]"

    for sam_name in ('sam1', 'sam2', 'sam3', 'sam4'):
        assert hasattr(model, sam_name), f"{sam_name} fehlt obwohl use_sam=True"

    print(f"  Ausgabe-Shape: {list(out.shape)} OK")
    print("  Alle SAM-Attribute vorhanden OK")
    print("  -> PASS\n")


def test_use_sam_parameter_count():
    """T-APMT-02: Parameteranzahl use_sam=False < use_sam=True."""
    print("=" * 60)
    print("  T-APMT-02 Test 3: Parameteranzahl use_sam=False < use_sam=True")
    print("=" * 60)

    sam_model   = SAMUNet(in_channels=3, n_classes=2, base=16, use_sam=True)
    plain_model = SAMUNet(in_channels=3, n_classes=2, base=16, use_sam=False)

    params_sam   = sum(p.numel() for p in sam_model.parameters())
    params_plain = sum(p.numel() for p in plain_model.parameters())
    diff         = params_sam - params_plain

    print(f"  SAM-UNet    (use_sam=True):  {params_sam:>10,}  ({params_sam/1e6:.4f} M)")
    print(f"  Plain U-Net (use_sam=False): {params_plain:>10,}  ({params_plain/1e6:.4f} M)")
    print(f"  Differenz (SAM-Module):      {diff:>10,}  ({diff/1e6:.4f} M)")

    assert params_plain < params_sam, (
        f"Plain U-Net ({params_plain}) muss weniger Parameter haben als SAM-UNet ({params_sam})"
    )
    print("  -> PASS\n")


if __name__ == '__main__':
    print("=" * 60)
    print("  cage_cv – SAM-UNet Modell-Tests")
    print("  Referenz: Yang et al. (2026), MSSP 243, 113653")
    print("=" * 60)

    test_forward_pass()
    test_sam_components()
    test_parameter_count()
    test_submodule_parameter_breakdown()
    test_flops_count()
    test_different_input_sizes()
    test_gradient_flow()
    test_model_summary()

    print("=" * 60)
    print("  T-APMT-01: MeanTeacherWrapper Tests")
    print("=" * 60)
    test_mean_teacher_requires_grad()
    test_mean_teacher_ema_step0_full_copy()
    test_mean_teacher_ema_step999()
    test_mean_teacher_forward_shapes()

    print("=" * 60)
    print("  T-APMT-02: use_sam Flag Tests")
    print("=" * 60)
    test_use_sam_false_output_shape()
    test_use_sam_true_regression()
    test_use_sam_parameter_count()

    print("=" * 60)
    print("  Alle Tests bestanden.")
    print()
    print("  Projektstruktur:")
    print("    cage_cv/")
    print("    +-- config.py           [OK]")
    print("    +-- mask_generator.py   [OK]")
    print("    +-- dataset.py          [OK]")
    print("    +-- model.py            [OK] SAM-UNet (Yang et al. Fig. 4)")
    print("    +-- train.py            [ ] Phase 3")
    print("    +-- evaluate.py         [ ] Phase 4")
    print("    +-- centroid.py         [ ] Phase 5")
    print("=" * 60)