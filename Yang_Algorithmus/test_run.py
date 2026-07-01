"""
T-APMT-11 + T-APMT-12: run.py Tests
======================================
T-APMT-11: build_parser(), resolve_source_dir(), Config-Erzeugung.
T-APMT-12: validate_apmt_preconditions() – .mat-Prüfung vor GPU-Allokation.
Keine echte Datei-IO oder GUI-Aufrufe (synthetische Temp-Verzeichnisse).
"""

import sys
import types
import tempfile
import os
from pathlib import Path

# Stub fuer GUI-abhaengige Module damit run.py importierbar bleibt
_stub = types.ModuleType
for _name in ('crop_selector',):
    if _name not in sys.modules:
        m = _stub(_name)
        m.confirm_crop          = lambda *a, **kw: True
        m.load_crop_for_recording = lambda *a, **kw: (None, None)
        sys.modules[_name] = m

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run import build_parser, resolve_source_dir, validate_apmt_preconditions


# ===========================================================================
# T-APMT-11 Tests
# ===========================================================================

def test_supervised_mode_is_default():
    """T-APMT-11 Test 1: default --mode ist 'supervised'."""
    print("=" * 60)
    print("  T-APMT-11 Test 1: default mode == supervised")
    print("=" * 60)

    parser = build_parser()
    args   = parser.parse_args(['--tif_dir', '/some/path'])

    assert args.mode == 'supervised', f"Erwartet 'supervised', got '{args.mode}'"
    assert args.use_sam is True,      f"Erwartet use_sam=True, got {args.use_sam}"
    assert args.target_recording is None
    assert args.source_recording is None
    assert args.target_eval_mat  is None
    print(f"  mode={args.mode}  use_sam={args.use_sam}  OK")
    print("  -> PASS\n")


def test_apmt_mode_args_parsed():
    """T-APMT-11 Test 2: --mode apmt mit allen APMT-Argumenten korrekt geparst."""
    print("=" * 60)
    print("  T-APMT-11 Test 2: --mode apmt Argumente korrekt")
    print("=" * 60)

    parser = build_parser()
    args   = parser.parse_args([
        '--mode',              'apmt',
        '--source_recording',  'FAG_M_stable_001',
        '--target_recording',  'FAG_M_rattling_001',
        '--target_eval_mat',   '/data/evalParam.mat',
        '--epochs',            '100',
        '--n_iter',            '50',
        '--sigma_noise',       '0.05',
        '--temperature',       '1.0',
        '--alpha_ema',         '0.999',
        '--no-use_sam',
    ])

    assert args.mode              == 'apmt'
    assert args.source_recording  == 'FAG_M_stable_001'
    assert args.target_recording  == 'FAG_M_rattling_001'
    assert args.target_eval_mat   == '/data/evalParam.mat'
    assert args.epochs            == 100
    assert args.n_iter            == 50
    assert args.use_sam           is False
    assert abs(args.sigma_noise - 0.05) < 1e-9
    assert abs(args.alpha_ema   - 0.999) < 1e-9

    print(f"  mode={args.mode}  source={args.source_recording}  target={args.target_recording}")
    print(f"  use_sam={args.use_sam}  n_iter={args.n_iter}  sigma_noise={args.sigma_noise}")
    print("  -> PASS\n")


def test_wsmt_mode_args_parsed():
    """T-APMT-11 Test 3: --mode wsmt korrekt geparst."""
    print("=" * 60)
    print("  T-APMT-11 Test 3: --mode wsmt Argumente korrekt")
    print("=" * 60)

    parser = build_parser()
    args   = parser.parse_args([
        '--mode',             'wsmt',
        '--source_recording', 'Source_001',
        '--target_recording', 'Target_001',
    ])

    assert args.mode             == 'wsmt'
    assert args.source_recording == 'Source_001'
    assert args.target_recording == 'Target_001'
    assert args.use_sam          is True    # default
    print(f"  mode={args.mode}  source={args.source_recording}  use_sam={args.use_sam}")
    print("  -> PASS\n")


def test_resolve_source_dir_source_recording_wins():
    """T-APMT-11 Test 4: --source_recording hat Vorrang ueber --tif_dir."""
    print("=" * 60)
    print("  T-APMT-11 Test 4: source_recording hat Vorrang vor tif_dir")
    print("=" * 60)

    from paths import BASE_TIF_DIR

    parser = build_parser()
    args   = parser.parse_args([
        '--mode',             'apmt',
        '--source_recording', 'MyRecording_001',
        '--target_recording', 'Target_001',
        '--tif_dir',          '/other/path',
    ])

    result = resolve_source_dir(args)
    expected = Path(BASE_TIF_DIR) / 'MyRecording_001'

    print(f"  resolve_source_dir() = {result}")
    print(f"  expected             = {expected}")
    assert result == expected, f"Erwartet {expected}, got {result}"
    print("  -> PASS\n")


def test_resolve_source_dir_tif_dir_fallback():
    """T-APMT-11 Test 5: --tif_dir als Fallback wenn source_recording fehlt."""
    print("=" * 60)
    print("  T-APMT-11 Test 5: tif_dir als Fallback fuer source")
    print("=" * 60)

    parser = build_parser()
    args   = parser.parse_args([
        '--tif_dir', '/absolute/path/to/recording',
    ])

    result = resolve_source_dir(args)
    assert result == Path('/absolute/path/to/recording'), f"Fallback falsch: {result}"
    print(f"  resolve_source_dir() = {result}  OK")
    print("  -> PASS\n")


def test_resolve_source_dir_none_when_both_missing():
    """T-APMT-11 Test 6: resolve_source_dir gibt None zurueck wenn weder noch."""
    print("=" * 60)
    print("  T-APMT-11 Test 6: resolve_source_dir -> None wenn beide fehlen")
    print("=" * 60)

    parser = build_parser()
    args   = parser.parse_args([])   # keine Pfad-Argumente

    result = resolve_source_dir(args)
    assert result is None, f"Erwartet None, got {result}"
    print("  resolve_source_dir() = None  OK")
    print("  -> PASS\n")


def test_apmt_config_flags_correct():
    """T-APMT-11 Test 7: APMT-Config hat richtige use_adaptive_threshold/use_kl Flags."""
    print("=" * 60)
    print("  T-APMT-11 Test 7: APMT- und WSMT-Config Flags korrekt")
    print("=" * 60)

    from config import TrainConfig

    # APMT: beide Flags True
    cfg_apmt = TrainConfig(
        mode='apmt',
        source_recording='Src',
        target_recording='Tgt',
        use_adaptive_threshold=True,
        use_kl_rectification=True,
    )
    assert cfg_apmt.use_adaptive_threshold is True
    assert cfg_apmt.use_kl_rectification   is True
    print(f"  APMT: use_adaptive_threshold={cfg_apmt.use_adaptive_threshold}  "
          f"use_kl={cfg_apmt.use_kl_rectification}")

    # WSMT: beide Flags False
    cfg_wsmt = TrainConfig(
        mode='wsmt',
        source_recording='Src',
        target_recording='Tgt',
        use_adaptive_threshold=False,
        use_kl_rectification=False,
    )
    assert cfg_wsmt.use_adaptive_threshold is False
    assert cfg_wsmt.use_kl_rectification   is False
    print(f"  WSMT: use_adaptive_threshold={cfg_wsmt.use_adaptive_threshold}  "
          f"use_kl={cfg_wsmt.use_kl_rectification}")

    # Supervised: Validierung akzeptiert auch ohne target_recording
    cfg_sup = TrainConfig(mode='supervised')
    assert cfg_sup.target_recording is None
    print(f"  Supervised: target_recording={cfg_sup.target_recording}  OK")

    print("  -> PASS\n")


def test_resume_arg_passed_through():
    """T-APMT-11 Test 8: --resume wird in args.resume gespeichert."""
    print("=" * 60)
    print("  T-APMT-11 Test 8: --resume Argument wird gespeichert")
    print("=" * 60)

    parser = build_parser()
    args   = parser.parse_args([
        '--mode',             'apmt',
        '--source_recording', 'Src',
        '--target_recording', 'Tgt',
        '--resume',           'checkpoints/checkpoint_epoch_0030.pt',
    ])

    assert args.resume == 'checkpoints/checkpoint_epoch_0030.pt', \
        f"--resume nicht gespeichert: {args.resume}"
    print(f"  args.resume = {args.resume}  OK")
    print("  -> PASS\n")


# ===========================================================================
# T-APMT-12 Tests: validate_apmt_preconditions
# ===========================================================================

def _make_recording_dir(base: Path, name: str, has_mat: bool = True) -> Path:
    """Erstellt eine synthetische Aufnahme-Verzeichnisstruktur."""
    rec_dir = base / name
    eval_data = rec_dir / 'Evaluation' / 'Data'
    eval_data.mkdir(parents=True, exist_ok=True)
    if has_mat:
        (eval_data / 'evalParam.mat').write_bytes(b'')  # leere Dummy-Datei
    return rec_dir


def _make_mask_dir(mask_root: Path, recording_name: str, n_masks: int = 5):
    """Erstellt synthetische Masken-Dateien."""
    mask_dir = mask_root / recording_name / 'masks'
    mask_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_masks):
        (mask_dir / f'frame_{i:04d}_mask.png').write_bytes(b'')


def test_missing_source_mat_aborts():
    """T-APMT-12 Test 1: fehlendes source .mat -> SystemExit, kein GPU-Zugriff."""
    print("=" * 60)
    print("  T-APMT-12 Test 1: fehlendes source .mat -> SystemExit")
    print("=" * 60)

    from config import TrainConfig

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        source_dir = _make_recording_dir(tmp, 'source_rec', has_mat=False)
        target_dir = _make_recording_dir(tmp, 'target_rec', has_mat=False)
        mask_root  = tmp / 'masks'

        cfg = TrainConfig(
            mode='apmt',
            source_recording='source_rec',
            target_recording='target_rec',
        )

        exited = False
        try:
            validate_apmt_preconditions(source_dir, target_dir, cfg,
                                        mask_root=mask_root)
        except SystemExit as exc:
            exited = True
            assert exc.code == 1, f"Erwartet exit-code 1, got {exc.code}"

        assert exited, "SystemExit wurde nicht ausgeloest"
        # eval_mode darf nicht auf 'quantitative' gesetzt worden sein
        assert cfg.eval_mode == 'qualitative', \
            f"eval_mode sollte nach Abbruch unveraendert bleiben, got {cfg.eval_mode}"

    print("  SystemExit(1) korrekt ausgeloest  OK")
    print("  -> PASS\n")


def test_missing_target_mat_qualitative():
    """T-APMT-12 Test 2: source .mat vorhanden, target .mat fehlt -> eval_mode='qualitative'."""
    print("=" * 60)
    print("  T-APMT-12 Test 2: fehlendes target .mat -> qualitative")
    print("=" * 60)

    from config import TrainConfig

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        source_dir = _make_recording_dir(tmp, 'source_rec', has_mat=True)
        target_dir = _make_recording_dir(tmp, 'target_rec', has_mat=False)
        mask_root  = tmp / 'masks'
        _make_mask_dir(mask_root, 'source_rec', n_masks=3)

        cfg = TrainConfig(
            mode='apmt',
            source_recording='source_rec',
            target_recording='target_rec',
        )

        result = validate_apmt_preconditions(source_dir, target_dir, cfg,
                                             mask_root=mask_root)

    assert result == 'qualitative', f"Erwartet 'qualitative', got {result!r}"
    assert cfg.eval_mode == 'qualitative', \
        f"cfg.eval_mode falsch: {cfg.eval_mode!r}"

    print(f"  eval_mode = {result!r}  OK")
    print("  -> PASS\n")


def test_valid_source_and_target_quantitative():
    """T-APMT-12 Test 3: beide .mat vorhanden -> eval_mode='quantitative'."""
    print("=" * 60)
    print("  T-APMT-12 Test 3: beide .mat vorhanden -> quantitative")
    print("=" * 60)

    from config import TrainConfig

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        source_dir = _make_recording_dir(tmp, 'source_rec', has_mat=True)
        target_dir = _make_recording_dir(tmp, 'target_rec', has_mat=True)
        mask_root  = tmp / 'masks'
        _make_mask_dir(mask_root, 'source_rec', n_masks=10)

        cfg = TrainConfig(
            mode='apmt',
            source_recording='source_rec',
            target_recording='target_rec',
        )

        result = validate_apmt_preconditions(source_dir, target_dir, cfg,
                                             mask_root=mask_root)

    assert result == 'quantitative', f"Erwartet 'quantitative', got {result!r}"
    assert cfg.eval_mode == 'quantitative', \
        f"cfg.eval_mode falsch: {cfg.eval_mode!r}"

    print(f"  eval_mode = {result!r}  OK")
    print("  -> PASS\n")


if __name__ == '__main__':
    print("=" * 60)
    print("  T-APMT-11 + T-APMT-12: run.py Tests")
    print("=" * 60)

    test_supervised_mode_is_default()
    test_apmt_mode_args_parsed()
    test_wsmt_mode_args_parsed()
    test_resolve_source_dir_source_recording_wins()
    test_resolve_source_dir_tif_dir_fallback()
    test_resolve_source_dir_none_when_both_missing()
    test_apmt_config_flags_correct()
    test_resume_arg_passed_through()

    test_missing_source_mat_aborts()
    test_missing_target_mat_qualitative()
    test_valid_source_and_target_quantitative()

    print("=" * 60)
    print("  Alle T-APMT-11 + T-APMT-12 Tests bestanden.")
    print("=" * 60)
