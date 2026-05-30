"""
model.py – SAM-UNet (Synergistic Attention Mechanism U-Net)
===========================================================

Exakte Implementierung nach:
    Yang et al. (2026), "Research on the cage rotational stability of
    high-speed precision special ball bearing based on the visual
    trajectory capture method"

Architektur (Fig. 4):
    Encoder:  5 Stufen, (Conv3×3 + ReLU)×2 + MaxPool(2×2)
              Kanäle: 1 → 16 → 32 → 64 → 128 → 256
    Decoder:  Upsampling + SAM-Gate + Concat + (Conv3×3 + ReLU)×2
    Ausgabe:  Conv(1×1) + Sigmoid → 2-Kanal Wahrscheinlichkeitskarte

SAM – Synergistic Attention Mechanism (Fig. 3, Gl. 1–3):
    Kombiniert Spatial Attention (Attention Gate) und Channel Attention
    an jeder Skip-Connection zwischen Encoder und Decoder.

Referenz-Kennzahlen (Table 5, Inferenz):
    Parameter: 2.207 M
    FLOPs:     16.917 G
    Latenz:    9.27 ms/Bild (RTX 4060, Batch=1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# BAUSTEINE
# ===========================================================================

class ConvBlock(nn.Module):
    """
    Doppelter Faltungsblock: (Conv3×3 + ReLU) × 2

    Entspricht den blauen Pfeilen in Fig. 4.
    Wird in jeder Encoder- und Decoder-Stufe verwendet.

    Parameter
    ---------
    in_ch  : Eingangskanäle
    out_ch : Ausgangskanäle
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ===========================================================================
# SYNERGISTIC ATTENTION MECHANISM (SAM)
# ===========================================================================

class SpatialAttention(nn.Module):
    """
    Spatial Attention – Gleichung (1), oberer Teil von Fig. 3.

    Nimmt zwei Eingaben:
        x : Encoder-Features (Skip-Connection), [B, F_l, H, W]
        g : Gating-Signal vom Decoder (upsampled),  [B, F_l, H, W]

    Berechnet pixelweise Aufmerksamkeitsgewichte α ∈ [0, 1]:
        α = σ₂( ψᵀ · σ₁(Wₓᵀ·x + Wgᵀ·g + bg) + bψ )

    Dabei:
        Wₓ ∈ R^(F_l × F_int)   – 1×1 Conv auf Encoder-Features
        Wg ∈ R^(F_l × F_int)   – 1×1 Conv auf Gating-Signal
        ψ  ∈ R^(F_int × 1)     – 1×1 Conv zur Reduktion auf 1 Kanal
        σ₁ = ReLU, σ₂ = Sigmoid
    """

    def __init__(self, F_l: int, F_int: int):
        super().__init__()
        # Wₓ: Encoder-Features → Zwischenraum
        self.W_x = nn.Conv2d(F_l, F_int, kernel_size=1, bias=False)
        # Wg: Gating-Signal → Zwischenraum (mit Bias bg)
        self.W_g = nn.Conv2d(F_l, F_int, kernel_size=1, bias=True)
        # ψ: Zwischenraum → 1 Kanal (mit Bias bψ)
        self.psi = nn.Conv2d(F_int, 1, kernel_size=1, bias=True)

        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Rückgabe: α, [B, 1, H, W], Werte in [0, 1]."""
        x_proj = self.W_x(x)           # [B, F_int, H, W]
        g_proj = self.W_g(g)           # [B, F_int, H, W]
        combined = self.relu(x_proj + g_proj)
        alpha = self.sigmoid(self.psi(combined))  # [B, 1, H, W]
        return alpha


class ChannelAttention(nn.Module):
    """
    Channel Attention – Gleichung (2), unterer Teil von Fig. 3.

    Nimmt Encoder-Features x und berechnet kanalweise Gewichte β:
        β = σ₂( Wc2ᵀ · σ₁( Wc1ᵀ · P_avg(x) + bc1 ) + bc2 )

    Dabei:
        P_avg   = Adaptive Average Pooling → [B, F_l, 1, 1]
        Wc1 ∈ R^(F_l × F_l/2)
        Wc2 ∈ R^(F_l/2 × F_l)
        σ₁ = ReLU, σ₂ = Sigmoid

    Ergebnis: β ∈ R^(F_l), pro Kanal ein Gewicht.
    """

    def __init__(self, F_l: int):
        super().__init__()
        F_mid = max(F_l // 2, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)                  # P_avg
        self.W_c1 = nn.Conv2d(F_l, F_mid, kernel_size=1, bias=True)  # Wc1
        self.W_c2 = nn.Conv2d(F_mid, F_l, kernel_size=1, bias=True)  # Wc2
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Rückgabe: β, [B, F_l, 1, 1], Werte in [0, 1]."""
        pooled = self.pool(x)                    # [B, F_l, 1, 1]
        squeezed = self.relu(self.W_c1(pooled))  # [B, F_l/2, 1, 1]
        beta = self.sigmoid(self.W_c2(squeezed)) # [B, F_l, 1, 1]
        return beta


class SAM(nn.Module):
    """
    Synergistic Attention Mechanism – Gleichung (3), Fig. 3 gesamt.

    Kombiniert Spatial Attention (α) und Channel Attention (β):
        x̂ = (x ⊙ α) ⊗ β

    Dabei:
        ⊙ = Element-wise Multiplikation mit Spatial-Gewichten
            (broadcast über Kanalachse)
        ⊗ = Element-wise Multiplikation mit Channel-Gewichten
            (broadcast über räumliche Achsen)

    Parameter
    ---------
    F_l   : Anzahl Kanäle der Encoder-Features auf dieser Stufe
    F_int : Zwischenraum-Dimension für Spatial Attention (Standard: F_l // 2)
    """

    def __init__(self, F_l: int, F_int: int = None):
        super().__init__()
        if F_int is None:
            F_int = max(F_l // 2, 1)

        self.spatial = SpatialAttention(F_l, F_int)
        self.channel = ChannelAttention(F_l)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """
        Eingang
        -------
        x : Encoder-Features (Skip-Connection), [B, F_l, H, W]
        g : Gating-Signal vom Decoder,           [B, F_l, H, W]

        Ausgang
        -------
        x̂ : Aufmerksamkeitsgewichtete Features,  [B, F_l, H, W]
        """
        alpha = self.spatial(x, g)   # [B, 1, H, W]     – Gl. (1)
        beta = self.channel(x)       # [B, F_l, 1, 1]   – Gl. (2)
        x_hat = (x * alpha) * beta   # [B, F_l, H, W]   – Gl. (3)
        return x_hat


# ===========================================================================
# SAM-UNet – VOLLSTÄNDIGE ARCHITEKTUR (Fig. 4)
# ===========================================================================

class SAMUNet(nn.Module):
    """
    SAM-UNet: U-Net mit Synergistic Attention Mechanism.

    Exakt nach Yang et al. (2026), Fig. 4 und Section 2.2.1.
    Das SAM sitzt an jeder Skip-Connection zwischen Encoder und Decoder.

    Architektur-Überblick:
        Encoder (5 Stufen):
            Stufe 1: in_ch → 16,  512 → 256
            Stufe 2: 16 → 32,     256 → 128
            Stufe 3: 32 → 64,     128 → 64
            Stufe 4: 64 → 128,    64 → 32
            Bottleneck: 128 → 256, 32 × 32

        Decoder (4 Stufen, je mit SAM):
            Stufe 4: up(256→128) + SAM(128) + concat → 128
            Stufe 3: up(128→64)  + SAM(64)  + concat → 64
            Stufe 2: up(64→32)   + SAM(32)  + concat → 32
            Stufe 1: up(32→16)   + SAM(16)  + concat → 16

        Ausgabe: Conv(1×1, 16→n_classes) + Sigmoid

    Parameter
    ---------
    in_channels  : Eingangskanäle (1 für Graustufen, 3 für RGB)
    n_classes    : Ausgangsklassen (2: Käfig + Hintergrund)
    base         : Kanäle der ersten Stufe (16, wie Yang et al.)
    """

    def __init__(
        self,
        in_channels: int = 3,
        n_classes: int = 2,
        base: int = 16,
    ):
        super().__init__()

        # Kanalzahlen pro Stufe (Fig. 4: 16, 32, 64, 128, 256)
        ch = [base, base*2, base*4, base*8, base*16]
        # ch = [16,   32,     64,     128,    256]

        # ── Encoder ──────────────────────────────
        self.enc1 = ConvBlock(in_channels, ch[0])   # 1 → 16
        self.enc2 = ConvBlock(ch[0], ch[1])          # 16 → 32
        self.enc3 = ConvBlock(ch[1], ch[2])          # 32 → 64
        self.enc4 = ConvBlock(ch[2], ch[3])          # 64 → 128
        self.bottleneck = ConvBlock(ch[3], ch[4])    # 128 → 256

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # ── Decoder: Upsampling ──────────────────
        # (Conv3×3 + ReLU)(×2) + Maxpool(2×2) im Encoder
        # Upsampling im Decoder (grüne Pfeile in Fig. 4)
        self.up4 = nn.ConvTranspose2d(ch[4], ch[3], kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose2d(ch[3], ch[2], kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(ch[2], ch[1], kernel_size=2, stride=2)
        self.up1 = nn.ConvTranspose2d(ch[1], ch[0], kernel_size=2, stride=2)

        # ── SAM an jeder Skip-Connection ─────────
        # (Grün-orange Kreise in Fig. 4)
        self.sam4 = SAM(F_l=ch[3])   # 128 Kanäle
        self.sam3 = SAM(F_l=ch[2])   # 64 Kanäle
        self.sam2 = SAM(F_l=ch[1])   # 32 Kanäle
        self.sam1 = SAM(F_l=ch[0])   # 16 Kanäle

        # ── Decoder: Conv-Blöcke nach Concat ─────
        # Eingabe = concat(upsampled, sam_gated) = 2 × ch[i]
        self.dec4 = ConvBlock(ch[3] * 2, ch[3])   # 256 → 128
        self.dec3 = ConvBlock(ch[2] * 2, ch[2])   # 128 → 64
        self.dec2 = ConvBlock(ch[1] * 2, ch[1])   # 64 → 32
        self.dec1 = ConvBlock(ch[0] * 2, ch[0])   # 32 → 16

        # ── Ausgabeschicht ───────────────────────
        # "1×1 convolution followed by a sigmoid activation function"
        # → "dual-channel probability map" (Section 2.2.1)
        self.out_conv = nn.Conv2d(ch[0], n_classes, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Eingang:  [B, 3, 512, 512]
        Ausgang:  [B, 2, 512, 512] (nach Sigmoid, Werte in [0, 1])
        """
        # ── Encoder ──────────────────────────────
        e1 = self.enc1(x)                    # [B, 16, 512, 512]
        e2 = self.enc2(self.pool(e1))        # [B, 32, 256, 256]
        e3 = self.enc3(self.pool(e2))        # [B, 64, 128, 128]
        e4 = self.enc4(self.pool(e3))        # [B, 128, 64, 64]
        bn = self.bottleneck(self.pool(e4))  # [B, 256, 32, 32]

        # ── Decoder Stufe 4 ──────────────────────
        d4_up = self.up4(bn)                 # [B, 128, 64, 64]
        e4_att = self.sam4(x=e4, g=d4_up)    # SAM: [B, 128, 64, 64]
        d4 = self.dec4(torch.cat([d4_up, e4_att], dim=1))  # [B, 128, 64, 64]

        # ── Decoder Stufe 3 ──────────────────────
        d3_up = self.up3(d4)                 # [B, 64, 128, 128]
        e3_att = self.sam3(x=e3, g=d3_up)
        d3 = self.dec3(torch.cat([d3_up, e3_att], dim=1))  # [B, 64, 128, 128]

        # ── Decoder Stufe 2 ──────────────────────
        d2_up = self.up2(d3)                 # [B, 32, 256, 256]
        e2_att = self.sam2(x=e2, g=d2_up)
        d2 = self.dec2(torch.cat([d2_up, e2_att], dim=1))  # [B, 32, 256, 256]

        # ── Decoder Stufe 1 ──────────────────────
        d1_up = self.up1(d2)                 # [B, 16, 512, 512]
        e1_att = self.sam1(x=e1, g=d1_up)
        d1 = self.dec1(torch.cat([d1_up, e1_att], dim=1))  # [B, 16, 512, 512]

        # ── Ausgabe ──────────────────────────────
        logits = self.out_conv(d1)           # [B, 2, 512, 512]
        return self.sigmoid(logits)


# ===========================================================================
# HILFSFUNKTIONEN
# ===========================================================================

def count_parameters(model: nn.Module) -> dict:
    """Zählt trainierbare und gesamte Parameter."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'total': total,
        'trainable': trainable,
        'total_M': total / 1e6,
        'trainable_M': trainable / 1e6,
    }


def model_summary(model: nn.Module, input_size: tuple = (1, 1, 512, 512)):
    """Zeigt Modell-Zusammenfassung mit Shapes."""
    print("─" * 60)
    print(f"  {model.__class__.__name__} – Architektur-Zusammenfassung")
    print("─" * 60)

    params = count_parameters(model)
    print(f"  Parameter (gesamt):     {params['total']:>10,} ({params['total_M']:.3f} M)")
    print(f"  Parameter (trainbar):   {params['trainable']:>10,} ({params['trainable_M']:.3f} M)")

    # Forward-Pass mit Dummy-Input
    device = next(model.parameters()).device
    dummy = torch.randn(*input_size, device=device)
    with torch.no_grad():
        output = model(dummy)

    print(f"  Eingabe:  {list(dummy.shape)}")
    print(f"  Ausgabe:  {list(output.shape)}")
    print(f"  Ausgabe-Bereich: [{output.min():.4f}, {output.max():.4f}]")
    print("─" * 60)

    # Referenz-Vergleich mit Yang et al.
    ref_params = 2.207  # Millionen (Table 5, Inferenz)
    diff_pct = 100 * (params['total_M'] - ref_params) / ref_params
    print(f"  Referenz Yang et al.: {ref_params:.3f} M Parameter (Inferenz)")
    print(f"  Eigenes Modell:      {params['total_M']:.3f} M ({diff_pct:+.1f}%)")
    if abs(diff_pct) > 15:
        print(f"  ⚠  Abweichung > 15% – prüfen ob Architektur korrekt")
    else:
        print(f"  ✓  Innerhalb erwarteter Toleranz")
    print("─" * 60)