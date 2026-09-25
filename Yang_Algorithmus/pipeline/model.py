"""SAM-UNet (Synergistic Attention Mechanism U-Net) – Modellarchitektur.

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

Enthält außerdem MeanTeacherWrapper (Student/Teacher-EMA für APMT) und
Diagnose-Hilfsfunktionen (count_parameters, submodule_parameter_breakdown,
model_summary). Importiert von training.py, training_apmt.py sowie allen
Inferenz-Tools (mittelpunkt_csv.py, eval_full_recording.py, u.a.).

Author: Danil Almahalli
Date: September 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# BAUSTEINE
# ===========================================================================

class ConvBlock(nn.Module):
    """Doppelter Faltungsblock: (Conv3×3 + ReLU) × 2.

    Entspricht den blauen Pfeilen in Fig. 4.
    Wird in jeder Encoder- und Decoder-Stufe verwendet.

    Parameters
    ----------
    in_ch : int
        Eingangskanäle.
    out_ch : int
        Ausgangskanäle.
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
        x : Encoder-Features (Skip-Connection), [B, F_l,  H,   W  ]
        g : Gating-Signal (rohes tieferes Gate), [B, F_g,  H/2, W/2]

    α wird auf Gate-Auflösung berechnet (Yang Fig. 3: Resampler
    hebt nur α hoch, nicht das mehrkanalige g):
        x_ds      = MaxPool2d(2)(x)                         [B, F_l,  H/2, W/2]
        alpha_low = σ₂( ψ( σ₁( Wₓ·x_ds + Wg·g ) ) )      [B, 1,    H/2, W/2]
        α         = bilinear_upsample(alpha_low, size=(H,W))[B, 1,    H,   W  ]

    Dabei:
        Wₓ ∈ R^(F_l × F_int)  – 1×1 Conv auf downgesampelte Encoder-Features
        Wg ∈ R^(F_g × F_int)  – 1×1 Conv auf Gate (F_g = 2·F_l)
        ψ  ∈ R^(F_int × 1)    – 1×1 Conv zur Reduktion auf 1 Kanal
        σ₁ = ReLU, σ₂ = Sigmoid

    Annahme (Thesis): Downsampling via MaxPool2d(2), Upsample via bilinear.

    Parameters
    ----------
    F_l : int
        Kanäle der Encoder-Features (Skip-Connection).
    F_g : int
        Kanäle des rohen Gate-Signals (= 2 · F_l).
    F_int : int
        Zwischenraum-Dimension.
    """

    def __init__(self, F_l: int, F_g: int, F_int: int):
        super().__init__()
        # Wₓ: downgesampelte Encoder-Features → Zwischenraum (kein Bias, wie Yang Gl. 1)
        self.W_x = nn.Conv2d(F_l, F_int, kernel_size=1, bias=False)
        # Wg: Gate-Kanäle → Zwischenraum (mit Bias bg; F_g = 2·F_l)
        self.W_g = nn.Conv2d(F_g, F_int, kernel_size=1, bias=True)
        # ψ: Zwischenraum → 1 Kanal (mit Bias bψ)
        self.psi = nn.Conv2d(F_int, 1, kernel_size=1, bias=True)

        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Berechnet die Spatial-Attention-Karte α.

        Parameters
        ----------
        x : torch.Tensor, shape (B, F_l, H, W)
            Encoder Skip-Connection (volle Auflösung).
        g : torch.Tensor, shape (B, F_g, H/2, W/2)
            Rohes Gate (halb so groß).

        Returns
        -------
        alpha : torch.Tensor, shape (B, 1, H, W)
            Werte in [0, 1].
        """
        x_ds = F.max_pool2d(x, kernel_size=2)          # [B, F_l,   H/2, W/2]
        x_proj = self.W_x(x_ds)                         # [B, F_int, H/2, W/2]
        g_proj = self.W_g(g)                             # [B, F_int, H/2, W/2]
        alpha_low = self.sigmoid(self.psi(self.relu(x_proj + g_proj)))  # [B,1,H/2,W/2]
        alpha = F.interpolate(alpha_low, size=x.shape[2:], mode='bilinear', align_corners=False)
        return alpha  # [B, 1, H, W]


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

    Parameters
    ----------
    F_l : int
        Kanäle der Encoder-Features.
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
        """Berechnet die Channel-Attention-Gewichte β.

        Returns
        -------
        beta : torch.Tensor, shape (B, F_l, 1, 1)
            Werte in [0, 1].
        """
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

    Parameters
    ----------
    F_l : int
        Anzahl Kanäle der Encoder-Features (Skip) auf dieser Stufe.
    F_g : int
        Anzahl Kanäle des rohen Gate-Signals (= 2 · F_l).
    F_int : int, optional
        Zwischenraum-Dimension für Spatial Attention (Default: F_l // 2).
    """

    def __init__(self, F_l: int, F_g: int, F_int: int = None):
        super().__init__()
        if F_int is None:
            F_int = max(F_l // 2, 1)

        self.spatial = SpatialAttention(F_l, F_g, F_int)
        self.channel = ChannelAttention(F_l)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Wendet Spatial- und Channel-Attention auf die Skip-Connection an.

        Parameters
        ----------
        x : torch.Tensor, shape (B, F_l, H, W)
            Encoder-Features (Skip-Connection).
        g : torch.Tensor, shape (B, F_g, H/2, W/2)
            Rohes Gate vom Decoder (tiefer).

        Returns
        -------
        x_hat : torch.Tensor, shape (B, F_l, H, W)
            Aufmerksamkeitsgewichtete Features.
        """
        alpha = self.spatial(x, g)   # [B, 1, H, W]     – Gl. (1)
        beta = self.channel(x)       # [B, F_l, 1, 1]   – Gl. (2)
        x_hat = (x * alpha) * beta   # [B, F_l, H, W]   – Gl. (3)
        return x_hat


# ===========================================================================
# SAM-UNet – VOLLSTÄNDIGE ARCHITEKTUR (Fig. 4)
# ===========================================================================

class SAMUNet(nn.Module):
    """SAM-UNet: U-Net mit optionalem Synergistic Attention Mechanism.

    Exakt nach Yang et al. (2026), Fig. 4 und Section 2.2.1.
    Mit use_sam=True: SAM-Gates an jeder Skip-Connection (Standard, Yang-Architektur).
    Mit use_sam=False: Skip-Connections direkt zum Decoder (plain U-Net, Ablation-Baseline).

    Architektur-Überblick:
        Encoder (5 Stufen):
            Stufe 1: in_ch → 16,  512 → 256
            Stufe 2: 16 → 32,     256 → 128
            Stufe 3: 32 → 64,     128 → 64
            Stufe 4: 64 → 128,    64 → 32
            Bottleneck: 128 → 256, 32 × 32

        Decoder (4 Stufen):
            use_sam=True:  up(·) + SAM(·) + concat → ConvBlock
            use_sam=False: up(·) + direct  + concat → ConvBlock

        Ausgabe: Conv(1×1, 16→n_classes) + Sigmoid

    Parameters
    ----------
    in_channels : int, optional
        Eingangskanäle (1 für Graustufen, 3 für RGB, Default 3).
    n_classes : int, optional
        Ausgangsklassen (2: Käfig + Hintergrund, Default 2).
    base : int, optional
        Kanäle der ersten Stufe (Default 16, wie Yang et al.).
    use_sam : bool, optional
        True = SAM-UNet (Yang), False = plain U-Net (Ablation-Baseline);
        Default True.

    Parameterunterschied (base=16, in_channels=3):
        SAM-UNet  (use_sam=True):  ~2.213 M
        Plain U-Net (use_sam=False): ~2.145 M  (Differenz: SAM-Module ~68k Parameter)
    """

    def __init__(
        self,
        in_channels: int = 3,
        n_classes: int = 2,
        base: int = 16,
        use_sam: bool = True,
    ):
        super().__init__()
        self.use_sam = use_sam

        # Kanalzahlen pro Stufe (Fig. 4: 16, 32, 64, 128, 256)
        ch = [base, base*2, base*4, base*8, base*16]
        # ch = [16,   32,     64,     128,    256]

        # -- Encoder ------------------------------
        self.enc1 = ConvBlock(in_channels, ch[0])   # 1 → 16
        self.enc2 = ConvBlock(ch[0], ch[1])          # 16 → 32
        self.enc3 = ConvBlock(ch[1], ch[2])          # 32 → 64
        self.enc4 = ConvBlock(ch[2], ch[3])          # 64 → 128
        self.bottleneck = ConvBlock(ch[3], ch[4])    # 128 → 256

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # -- Decoder: Upsampling ------------------
        # Upsample(2x, bilinear) + Conv3×3 — spiegelt Encoder-Struktur (MaxPool + Conv3×3).
        # ConvTranspose2d verworfen: Checkerboard-Risiko, asymmetrisch zum Encoder.
        # Parametergewinn (+217.6k) schließt Lücke zu Yangs 2.207M fast exakt (~6.7k Rest).
        def _up(in_ch, out_ch):
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
            )

        self.up4 = _up(ch[4], ch[3])   # 256 → 128
        self.up3 = _up(ch[3], ch[2])   # 128 → 64
        self.up2 = _up(ch[2], ch[1])   # 64  → 32
        self.up1 = _up(ch[1], ch[0])   # 32  → 16

        # -- SAM an jeder Skip-Connection (nur wenn use_sam=True) -----
        # g = rohes tieferes Feature (NICHT upgesampelt); F_g = 2·F_l
        if use_sam:
            self.sam4 = SAM(F_l=ch[3], F_g=ch[4])   # F_l=128, F_g=256; g=bn  (32×32)
            self.sam3 = SAM(F_l=ch[2], F_g=ch[3])   # F_l=64,  F_g=128; g=d4  (64×64)
            self.sam2 = SAM(F_l=ch[1], F_g=ch[2])   # F_l=32,  F_g=64;  g=d3  (128×128)
            self.sam1 = SAM(F_l=ch[0], F_g=ch[1])   # F_l=16,  F_g=32;  g=d2  (256×256)

        # -- Decoder: Conv-Blöcke nach Concat -----
        # Eingabe = concat(skip, upsampled) = 2 × ch[i]  (identisch für use_sam True/False)
        self.dec4 = ConvBlock(ch[3] * 2, ch[3])   # 256 → 128
        self.dec3 = ConvBlock(ch[2] * 2, ch[2])   # 128 → 64
        self.dec2 = ConvBlock(ch[1] * 2, ch[1])   # 64 → 32
        self.dec1 = ConvBlock(ch[0] * 2, ch[0])   # 32 → 16

        # -- Ausgabeschicht -----------------------
        # "1×1 convolution followed by a sigmoid activation function"
        # → "dual-channel probability map" (Section 2.2.1)
        self.out_conv = nn.Conv2d(ch[0], n_classes, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward-Pass.

        Parameters
        ----------
        x : torch.Tensor, shape (B, in_channels, H, W)

        Returns
        -------
        pred : torch.Tensor, shape (B, n_classes, H, W)
            Nach Sigmoid, Werte in [0, 1].
        """
        # -- Encoder ------------------------------
        # Yang: "(Conv3×3+ReLU)×2 + MaxPool" → erst Conv, dann Pool.
        e1 = self.enc1(x)                            # [B, 16, 512, 512]
        e2 = self.pool(self.enc2(e1))                # [B, 32, 256, 256]  conv@512 → pool
        e3 = self.pool(self.enc3(e2))                # [B, 64, 128, 128]  conv@256 → pool
        e4 = self.pool(self.enc4(e3))                # [B, 128, 64, 64]   conv@128 → pool
        bn = self.pool(self.bottleneck(e4))          # [B, 256, 32, 32]   conv@64  → pool

        # -- Decoder Stufe 4 ----------------------
        d4_up = self.up4(bn)                                                # [B, 128, 64, 64]
        e4_att = self.sam4(x=e4, g=bn) if self.use_sam else e4             # SAM oder direkt
        d4 = self.dec4(torch.cat([e4_att, d4_up], dim=1))                  # [B, 128, 64, 64]

        # -- Decoder Stufe 3 ----------------------
        d3_up = self.up3(d4)                                                # [B, 64, 128, 128]
        e3_att = self.sam3(x=e3, g=d4) if self.use_sam else e3             # SAM oder direkt
        d3 = self.dec3(torch.cat([e3_att, d3_up], dim=1))                  # [B, 64, 128, 128]

        # -- Decoder Stufe 2 ----------------------
        d2_up = self.up2(d3)                                                # [B, 32, 256, 256]
        e2_att = self.sam2(x=e2, g=d3) if self.use_sam else e2             # SAM oder direkt
        d2 = self.dec2(torch.cat([e2_att, d2_up], dim=1))                  # [B, 32, 256, 256]

        # -- Decoder Stufe 1 ----------------------
        d1_up = self.up1(d2)                                                # [B, 16, 512, 512]
        e1_att = self.sam1(x=e1, g=d2) if self.use_sam else e1             # SAM oder direkt
        d1 = self.dec1(torch.cat([e1_att, d1_up], dim=1))                  # [B, 16, 512, 512]

        # -- Ausgabe ------------------------------
        logits = self.out_conv(d1)           # [B, 2, 512, 512]
        return self.sigmoid(logits)


# ===========================================================================
# MEAN TEACHER WRAPPER
# ===========================================================================

class MeanTeacherWrapper(nn.Module):
    """Mean Teacher Wrapper für APMT-Training (Algorithm 1, Lines 26–27).

    Enthält Student und Teacher als zwei unabhängige Modell-Instanzen.
    Teacher wird ausschließlich per EMA aus dem Student aktualisiert und
    bleibt immer eingefroren (requires_grad=False) und im eval()-Modus.

    Parameters
    ----------
    base_model_class : type
        Modell-Klasse (z.B. SAMUNet).
    **model_kwargs
        Argumente für base_model_class.__init__.

    EMA-Formel (Algorithm 1, Line 26–27):
        α   = min(1 − 1/(step+1), alpha_ema)
        θ_t = α · θ_t + (1−α) · θ_s

    Warmup: bei step=0 gilt α=0 → Teacher = Student (vollständige Kopie).
    """

    def __init__(self, base_model_class, **model_kwargs):
        super().__init__()
        self.student = base_model_class(**model_kwargs)
        self.teacher = base_model_class(**model_kwargs)
        # Teacher mit aktuellen Student-Gewichten initialisieren
        self.teacher.load_state_dict(self.student.state_dict())
        # Teacher einfrieren – nie Gradienten
        self.teacher.requires_grad_(False)
        # Teacher immer im Eval-Modus (auch nach wrapper.train())
        self.teacher.eval()

    def train(self, mode: bool = True):
        """Student wechselt train/eval; Teacher bleibt immer eval."""
        super().train(mode)    # setzt self.training + alle Submodule
        self.teacher.eval()    # Teacher sofort zurück auf eval
        return self

    def ema_update(self, step: int, alpha_ema: float = 0.999) -> None:
        """EMA-Update: θ_t ← α·θ_t + (1−α)·θ_s (Algorithm 1, Lines 26–27).

        Parameters
        ----------
        step : int
            Globaler Trainings-Schritt (0-basiert).
        alpha_ema : float, optional
            Maximaler EMA-Decay (Default 0.999).
        """
        alpha = min(1.0 - 1.0 / (step + 1), alpha_ema)
        with torch.no_grad():
            for param_t, param_s in zip(
                self.teacher.parameters(), self.student.parameters()
            ):
                param_t.data.mul_(alpha).add_(param_s.data, alpha=1.0 - alpha)

    def forward_student(self, x: torch.Tensor) -> torch.Tensor:
        """Student-Forward-Pass (train/eval je nach aktueller Phase)."""
        return self.student(x)

    def forward_teacher(self, x: torch.Tensor) -> torch.Tensor:
        """Teacher-Forward-Pass – immer ohne Gradienten, immer eval."""
        with torch.no_grad():
            return self.teacher(x)


# ===========================================================================
# HILFSFUNKTIONEN
# ===========================================================================

def count_parameters(model: nn.Module) -> dict:
    """Zählt trainierbare und gesamte Parameter.

    Parameters
    ----------
    model : nn.Module

    Returns
    -------
    counts : dict
        'total', 'trainable' (int, absolute Anzahl) und 'total_M',
        'trainable_M' (float, in Millionen).
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'total': total,
        'trainable': trainable,
        'total_M': total / 1e6,
        'trainable_M': trainable / 1e6,
    }


_SUBMODULE_ORDER = [
    'enc1', 'enc2', 'enc3', 'enc4', 'bottleneck',
    'up4', 'up3', 'up2', 'up1',
    'sam4', 'sam3', 'sam2', 'sam1',
    'dec4', 'dec3', 'dec2', 'dec1',
    'out_conv',
]


def submodule_parameter_breakdown(model: SAMUNet) -> dict[str, int]:
    """Parameter-Anzahl pro Top-Level-Submodul.

    Parameters
    ----------
    model : SAMUNet

    Returns
    -------
    breakdown : dict of str to int
        Submodul-Name (siehe _SUBMODULE_ORDER) -> Parameteranzahl. SAM-
        Einträge fehlen, wenn use_sam=False.
    """
    return {
        name: sum(p.numel() for p in getattr(model, name).parameters())
        for name in _SUBMODULE_ORDER
        if hasattr(model, name)
    }


def model_summary(model: nn.Module, input_size: tuple = (1, 1, 512, 512)):
    """Druckt eine Modell-Zusammenfassung (Parameter, Shapes, Referenzvergleich).

    Führt einen Dummy-Forward-Pass aus, um Ein-/Ausgabe-Shapes zu zeigen.

    Parameters
    ----------
    model : nn.Module
    input_size : tuple, optional
        Shape für den Dummy-Input (Default (1, 1, 512, 512)).
    """
    print("-" * 60)
    print(f"  {model.__class__.__name__} - Architektur-Zusammenfassung")
    print("-" * 60)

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
    print("-" * 60)

    # Referenz-Vergleich mit Yang et al.
    ref_params = 2.207  # Millionen (Table 5, Inferenz)
    diff_pct = 100 * (params['total_M'] - ref_params) / ref_params
    print(f"  Referenz Yang et al.: {ref_params:.3f} M Parameter (Inferenz)")
    print(f"  Eigenes Modell:      {params['total_M']:.3f} M ({diff_pct:+.1f}%)")
    if abs(diff_pct) > 15:
        print(f"  WARN: Abweichung > 15% - pruefen ob Architektur korrekt")
    else:
        print(f"  OK: Innerhalb erwarteter Toleranz")
    print("-" * 60)