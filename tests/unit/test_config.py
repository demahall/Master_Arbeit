"""
T-APMT-04: TrainConfig Unit-Tests
==================================
Testet den erweiterten TrainConfig (mode, use_sam, APMT-Hyperparameter,
Aufnahme-Felder, Validierungslogik).
"""

from Yang_Algorithmus.config import TrainConfig


# ===========================================================================
# T-APMT-04: TrainConfig Unit-Tests
# ===========================================================================

def test_default_config_supervised():
    """T-APMT-04 Test 1: Default-Config ist valider supervised-Modus."""
    print("=" * 60)
    print("  T-APMT-04 Test 1: Default TrainConfig -> supervised, kein Fehler")
    print("=" * 60)

    cfg = TrainConfig()

    assert cfg.mode == "supervised", f"Falscher Default-Mode: {cfg.mode}"
    assert cfg.use_sam is True, "use_sam Default muss True sein"
    assert cfg.target_recording is None
    assert cfg.source_recording is None
    assert cfg.use_adaptive_threshold is True
    assert cfg.use_kl_rectification is True
    assert cfg.n_source_frames is None, "n_source_frames Default muss None sein (T3)"
    assert cfg.n_target_val_frames == 30, "n_target_val_frames Default muss 30 sein (T4, Yang-Vorgabe)"

    print(f"  mode:                  {cfg.mode}")
    print(f"  use_sam:               {cfg.use_sam}")
    print(f"  target_recording:      {cfg.target_recording}")
    print(f"  use_adaptive_threshold:{cfg.use_adaptive_threshold}")
    print(f"  use_kl_rectification:  {cfg.use_kl_rectification}")
    print(f"  n_source_frames:       {cfg.n_source_frames}")
    print(f"  n_target_val_frames:   {cfg.n_target_val_frames}")
    print("  -> PASS\n")


def test_n_target_val_frames_overridable():
    """T-APMT-04 Test (T4): n_target_val_frames laesst sich ueberschreiben."""
    print("=" * 60)
    print("  T4 Test: n_target_val_frames überschreibbar")
    print("=" * 60)

    cfg = TrainConfig(mode="apmt", target_recording="x", n_target_val_frames=45)
    assert cfg.n_target_val_frames == 45

    print(f"  n_target_val_frames: {cfg.n_target_val_frames}")
    print("  -> PASS\n")


def test_apmt_without_target_recording_raises():
    """T-APMT-04 Test 2: mode='apmt' ohne target_recording -> ValueError."""
    print("=" * 60)
    print("  T-APMT-04 Test 2: mode='apmt' ohne target_recording -> ValueError")
    print("=" * 60)

    raised = False
    try:
        TrainConfig(mode="apmt")   # target_recording bleibt None
    except ValueError as e:
        raised = True
        print(f"  ValueError korrekt: {e}")

    assert raised, "Kein ValueError obwohl target_recording=None bei mode='apmt'"
    print("  -> PASS\n")


def test_wsmt_without_target_recording_raises():
    """T-APMT-04 Test 3a: mode='wsmt' ohne target_recording -> ValueError."""
    print("=" * 60)
    print("  T-APMT-04 Test 3a: mode='wsmt' ohne target_recording -> ValueError")
    print("=" * 60)

    raised = False
    try:
        TrainConfig(mode="wsmt")   # target_recording bleibt None
    except ValueError as e:
        raised = True
        print(f"  ValueError korrekt: {e}")

    assert raised, "Kein ValueError obwohl target_recording=None bei mode='wsmt'"
    print("  -> PASS\n")


def test_wsmt_config_flags():
    """T-APMT-04 Test 3b: WSMT-Config hat use_adaptive_threshold=False, use_kl_rectification=False."""
    print("=" * 60)
    print("  T-APMT-04 Test 3b: WSMT-Config -> Ablations-Flags korrekt")
    print("=" * 60)

    cfg = TrainConfig(
        mode="wsmt",
        source_recording="FAG_M_7.5krpm_203NPL_stable_noAir_001",
        target_recording="FAG_M_7.5krpm_203NPL_rattling_noAir_001",
        use_adaptive_threshold=False,
        use_kl_rectification=False,
    )

    assert cfg.mode == "wsmt"
    assert cfg.use_adaptive_threshold is False, "WSMT: use_adaptive_threshold muss False sein"
    assert cfg.use_kl_rectification is False,   "WSMT: use_kl_rectification muss False sein"

    print(f"  mode:                   {cfg.mode}")
    print(f"  use_adaptive_threshold: {cfg.use_adaptive_threshold}")
    print(f"  use_kl_rectification:   {cfg.use_kl_rectification}")
    print("  -> PASS\n")


def test_apmt_full_config():
    """T-APMT-04 Test 4: Vollstaendige APMT-Config mit allen Feldern."""
    print("=" * 60)
    print("  T-APMT-04 Test 4: Vollstaendige APMT-Config -> kein Fehler")
    print("=" * 60)

    cfg = TrainConfig(
        mode="apmt",
        use_sam=True,
        source_recording="FAG_M_7.5krpm_203NPL_stable_noAir_001",
        target_recording="FAG_M_7.5krpm_203NPL_rattling_noAir_001",
        target_eval_mat="D:/Masterthesis/Ausgewertete_Bilder/FAG_M_7.5krpm_203NPL_rattling_noAir_001/Evaluation/Data/evalParam.mat",
        alpha_ema=0.999,
        alpha_threshold_1=0.999,
        alpha_threshold_2=0.999,
        temperature=1.0,
        sigma_noise=0.05,
        n_iter=200,
        use_adaptive_threshold=True,
        use_kl_rectification=True,
    )

    assert cfg.mode == "apmt"
    assert cfg.use_sam is True
    assert cfg.target_recording is not None
    assert cfg.alpha_ema == 0.999
    assert cfg.temperature == 1.0
    assert cfg.n_iter == 200
    assert cfg.use_adaptive_threshold is True
    assert cfg.use_kl_rectification is True

    print(f"  mode:                {cfg.mode}")
    print(f"  use_sam:             {cfg.use_sam}")
    print(f"  source_recording:    {cfg.source_recording}")
    print(f"  target_recording:    {cfg.target_recording}")
    print(f"  alpha_ema:           {cfg.alpha_ema}")
    print(f"  n_iter:              {cfg.n_iter}")
    print("  -> PASS\n")


def test_invalid_mode_raises():
    """T-APMT-04 Test 5: Ungültiger mode-Wert -> ValueError."""
    print("=" * 60)
    print("  T-APMT-04 Test 5: Ungültiger mode -> ValueError")
    print("=" * 60)

    raised = False
    try:
        TrainConfig(mode="domain_adaptation")
    except ValueError as e:
        raised = True
        print(f"  ValueError korrekt: {e}")

    assert raised, "Kein ValueError bei ungültigem mode"
    print("  -> PASS\n")


def test_supervised_with_use_sam_false():
    """T-APMT-04 Test 6: supervised mode + use_sam=False -> gültig (Ablation)."""
    print("=" * 60)
    print("  T-APMT-04 Test 6: supervised + use_sam=False -> kein Fehler")
    print("=" * 60)

    cfg = TrainConfig(mode="supervised", use_sam=False)
    assert cfg.mode == "supervised"
    assert cfg.use_sam is False

    print(f"  mode:    {cfg.mode}")
    print(f"  use_sam: {cfg.use_sam}")
    print("  -> PASS\n")


if __name__ == '__main__':
    print("=" * 60)
    print("  T-APMT-04: TrainConfig Tests")
    print("=" * 60)

    test_default_config_supervised()
    test_n_target_val_frames_overridable()
    test_apmt_without_target_recording_raises()
    test_wsmt_without_target_recording_raises()
    test_wsmt_config_flags()
    test_apmt_full_config()
    test_invalid_mode_raises()
    test_supervised_with_use_sam_false()

    print("=" * 60)
    print("  Alle T-APMT-04 Tests bestanden.")
    print("=" * 60)
