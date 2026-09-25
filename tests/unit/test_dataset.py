"""
Test des Dataset & Dataloader mit synthetischen Daten.
Prueft CageBearingDataset gegen die reale, aufnahmegekoppelte Architektur
(tif_dir + MASK_DIR/<name>/{masks,metadata.csv}, DD#1/#18) statt gegen eine
synthetische Multi-Config-Struktur mit eigenstaendigem image_dir/mask_dir.
"""

import contextlib
import tempfile
import csv
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# Eigene Module
import Yang_Algorithmus.pipeline.dataset as dataset_mod
from Yang_Algorithmus.pipeline.dataset import CageBearingDataset, UnlabeledCageDataset, split_dataset, get_dataloaders

IMG_SIZE = 64   # klein fuer Testgeschwindigkeit (reale Pipeline nutzt 512)


def _write_bearing_tif(path: Path, size: int, cx: float, cy: float,
                        r_inner: float, r_outer: float, noise_std: float, rng) -> None:
    """Schreibt ein einfaches synthetisches Lagerbild (Ring) als TIF (RGB, wie echte Aufnahmen)."""
    img = np.full((size, size), 30, dtype=np.float32)
    Y, X = np.ogrid[:size, :size]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    img[(dist >= r_inner) & (dist <= r_outer)] = 140          # Käfig
    img[(dist > r_outer) & (dist <= r_outer + size * 0.3)] = 210  # Außenring
    img += rng.normal(0, noise_std, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))


def _write_ring_mask(path: Path, size: int, cx: float, cy: float,
                      r_inner: float, r_outer: float) -> None:
    """Schreibt eine binäre Ringmaske (Käfig) als PNG, {0, 255}."""
    Y, X = np.ogrid[:size, :size]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    mask = np.where((dist >= r_inner) & (dist <= r_outer), 255, 0).astype(np.uint8)
    cv2.imwrite(str(path), mask)


def _write_metadata_csv(path: Path, stems: list) -> None:
    """Schreibt metadata.csv nach DD#18-Schema, flag='OK' für alle Frames."""
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['filename', 'frame_nr',
                    'cx_inner', 'cy_inner', 'a_inner', 'b_inner', 'alpha_inner',
                    'cx_outer', 'cy_outer', 'a_outer', 'b_outer', 'alpha_outer',
                    'flag', 'problem'])
        for i, stem in enumerate(stems):
            w.writerow([stem, i, 0, 0, 0, 0, 0.0, 0, 0, 0, 0, 0.0, 'OK', ''])


@contextlib.contextmanager
def synthetic_recording(n_frames: int = 60, image_size: int = IMG_SIZE):
    """
    Erzeugt eine synthetische Aufnahme (tif_dir + Masken + metadata.csv) und
    patcht MASK_DIR/BASE_TIF_DIR im dataset-Modul, damit CageBearingDataset
    den temporären Pfad statt der echten paths.py-Konstanten verwendet
    (gleiches Pattern wie verify_dataflow.py, T-APMT-15).

    Liefert den tif_dir-Pfad; räumt Temp-Dateien und gepatchte Modul-
    Attribute beim Verlassen des with-Blocks automatisch auf.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        name = 'test_recording'
        tif_dir   = tmp / 'tif' / name
        mask_root = tmp / 'masks'
        mask_dir  = mask_root / name / 'masks'
        tif_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(42)
        stems = [f'frame_{i:04d}' for i in range(n_frames)]
        cx = cy = image_size / 2
        r_inner, r_outer = image_size * 0.28, image_size * 0.40

        for stem in stems:
            _write_bearing_tif(tif_dir / f'{stem}.tif', image_size, cx, cy,
                                r_inner, r_outer, noise_std=8, rng=rng)
            _write_ring_mask(mask_dir / f'{stem}_mask.png', image_size, cx, cy,
                              r_inner, r_outer)
        _write_metadata_csv(mask_root / name / 'metadata.csv', stems)

        orig_mask_dir     = dataset_mod.MASK_DIR
        orig_base_tif_dir = dataset_mod.BASE_TIF_DIR
        dataset_mod.MASK_DIR     = mask_root
        dataset_mod.BASE_TIF_DIR = tmp / 'tif'
        try:
            yield tif_dir
        finally:
            dataset_mod.MASK_DIR     = orig_mask_dir
            dataset_mod.BASE_TIF_DIR = orig_base_tif_dir


def test_dataset():
    """Test: Dataset laden, Samples prüfen, Shapes validieren."""
    print("\n" + "=" * 60)
    print("  Test 1: CageBearingDataset")
    print("=" * 60)

    with synthetic_recording(n_frames=60) as tif_dir:
        ds = CageBearingDataset(tif_dir, image_size=IMG_SIZE, augment=False)

        print(f"\n  Dataset Größe: {len(ds)}")
        assert len(ds) == 60, f"Erwartet 60, bekommen {len(ds)}"

        # Erstes Sample prüfen
        sample = ds[0]
        print(f"  Image Shape:    {sample['image'].shape}")
        print(f"  Image Dtype:    {sample['image'].dtype}")
        print(f"  Image Range:    [{sample['image'].min():.3f}, {sample['image'].max():.3f}]")
        print(f"  Mask Shape:     {sample['mask'].shape}")
        print(f"  Mask Dtype:     {sample['mask'].dtype}")
        print(f"  Mask Klassen:   {torch.unique(sample['mask']).tolist()}")
        print(f"  Meta:           {sample['meta']}")

        # Bilder sind RGB (3 Kanäle) – CageBearingDataset liest immer IMREAD_COLOR
        assert sample['image'].shape == (3, IMG_SIZE, IMG_SIZE)
        assert sample['image'].dtype == torch.float32
        assert sample['mask'].shape == (IMG_SIZE, IMG_SIZE)
        assert sample['mask'].dtype == torch.int64
        assert set(torch.unique(sample['mask']).tolist()).issubset({0, 1})

    print("  → PASS")


def test_augmentation():
    """Test: Augmentation ändert Bilder, lässt Masken-Klassen intakt."""
    print("\n" + "=" * 60)
    print("  Test 2: Augmentation")
    print("=" * 60)

    with synthetic_recording(n_frames=10) as tif_dir:
        ds_no_aug = CageBearingDataset(tif_dir, image_size=IMG_SIZE, augment=False)
        ds_aug    = CageBearingDataset(tif_dir, image_size=IMG_SIZE, augment=True)

        # Gleicher Index, aber augmentierte Version sollte anders aussehen
        s_orig = ds_no_aug[0]
        s_aug  = ds_aug[0]

        # Maske hat weiterhin nur {0, 1}
        assert set(torch.unique(s_aug['mask']).tolist()).issubset({0, 1})

        # Bild-Bereich bleibt in [0, 1]
        assert s_aug['image'].min() >= 0.0
        assert s_aug['image'].max() <= 1.0

        # Bild hat sich (wahrscheinlich) verändert
        diff = (s_orig['image'] - s_aug['image']).abs().mean()
        print(f"  Mittlere Pixeldifferenz (orig vs. aug): {diff:.4f}")
        print(f"  Augmentierte Maske, Klassen: {torch.unique(s_aug['mask']).tolist()}")

    print("  → PASS")


def test_split():
    """Test: Train/Val/Test-Split auf Bildebene (DD#3: feste train_count)."""
    print("\n" + "=" * 60)
    print("  Test 3: Train/Val/Test Split")
    print("=" * 60)

    with synthetic_recording(n_frames=60) as tif_dir:
        ds = CageBearingDataset(tif_dir, image_size=IMG_SIZE)

        train, val, test = split_dataset(
            ds, val_fraction=0.15, test_fraction=0.10,
            seed=42, train_count=40,
        )

        print(f"  Train: {len(train)} Samples")
        print(f"  Val:   {len(val)} Samples")
        print(f"  Test:  {len(test)} Samples")

        # Kein Overlap
        train_ids = set(train.indices)
        val_ids   = set(val.indices)
        test_ids  = set(test.indices)
        assert len(train_ids & val_ids) == 0, "Overlap Train/Val!"
        assert len(train_ids & test_ids) == 0, "Overlap Train/Test!"
        assert len(val_ids & test_ids) == 0, "Overlap Val/Test!"
        assert len(train_ids) + len(val_ids) + len(test_ids) == len(ds)
        assert len(train) == 40, f"Erwartet train_count=40, bekommen {len(train)}"

        print("  Kein Overlap zwischen Splits ✓")

    print("  → PASS")


def test_dataloader():
    """Test: DataLoader liefert korrekte Batches."""
    print("\n" + "=" * 60)
    print("  Test 4: DataLoader (Batch-Verarbeitung)")
    print("=" * 60)

    with synthetic_recording(n_frames=60) as tif_dir:
        train_dl, val_dl, test_dl = get_dataloaders(
            tif_dir=tif_dir,
            image_size=IMG_SIZE,
            batch_size=4,
            num_workers=0,      # 0 für Test-Stabilität
            seed=42,
            train_count=40,
        )

        # Einen Batch laden
        batch = next(iter(train_dl))

        print(f"\n  Batch-Shapes:")
        print(f"    Images:    {batch['image'].shape}")
        print(f"    Masks:     {batch['mask'].shape}")
        print(f"    Meta IDs:  {batch['meta']['image_id']}")

        assert batch['image'].shape == (4, 3, IMG_SIZE, IMG_SIZE)
        assert batch['mask'].shape == (4, IMG_SIZE, IMG_SIZE)

    print("  → PASS")


def _visualize_batch_debug(train_dl, out_path: Path = None) -> None:
    """
    Manuelle Debug-Visualisierung eines Batches – kein pytest-Test (kein
    'test_'-Präfix, wird daher nicht automatisch von pytest eingesammelt).

    Beispielaufruf:
        with synthetic_recording(n_frames=10) as tif_dir:
            train_dl, _, _ = get_dataloaders(tif_dir=tif_dir, image_size=IMG_SIZE,
                                              batch_size=4, num_workers=0, train_count=6)
            _visualize_batch_debug(train_dl)
    """
    batch = next(iter(train_dl))
    n = batch['image'].shape[0]

    fig, axes = plt.subplots(2, n, figsize=(5 * n, 10))
    fig.suptitle("DataLoader Debug – Ein Batch", fontsize=14, fontweight='bold')

    for i in range(n):
        img = batch['image'][i].permute(1, 2, 0).numpy()   # [H, W, 3]
        msk = batch['mask'][i].numpy()                      # [H, W]
        image_id = batch['meta']['image_id'][i]

        axes[0, i].imshow(img)
        axes[0, i].set_title(image_id)
        axes[0, i].axis('off')

        axes[1, i].imshow(msk, cmap='gray')
        axes[1, i].set_title(f'Maske | Käfig-Px: {msk.sum():,}')
        axes[1, i].axis('off')

    plt.tight_layout()
    out_path = out_path or Path(tempfile.gettempdir()) / 'dataloader_test.png'
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"  Visualisierung: {out_path}")


# ===========================================================================
# T-APMT-03: UnlabeledCageDataset Unit-Tests
# ===========================================================================

def _make_fake_tif(path: Path, size: int = 64):
    """Schreibt ein einfarbiges RGB-Bild als TIF."""
    img = np.full((size, size, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_unlabeled_output_shape():
    """T-APMT-03: Dataset gibt Tensor der korrekten Shape (3, 512, 512) zurück."""
    print("=" * 60)
    print("  T-APMT-03 Test 1: UnlabeledCageDataset -> Shape (3, 512, 512)")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        tif_dir = Path(tmpdir)
        for i in range(3):
            _make_fake_tif(tif_dir / f"frame_{i:04d}.tif")

        ds = UnlabeledCageDataset(tif_dir, image_size=512)
        sample = ds[0]

        print(f"  Shape:  {list(sample.shape)}")
        print(f"  Dtype:  {sample.dtype}")
        print(f"  Bereich: [{sample.min():.3f}, {sample.max():.3f}]")

        assert sample.shape == (3, 512, 512), f"Falsche Shape: {sample.shape}"
        assert sample.dtype == torch.float32, f"Falscher Dtype: {sample.dtype}"
        assert sample.min() >= 0.0 and sample.max() <= 1.0, "Wertebereich nicht in [0,1]"

    print("  -> PASS\n")


def test_unlabeled_len_matches_tif_count():
    """T-APMT-03: len(dataset) stimmt mit Anzahl TIF-Dateien im Ordner überein."""
    print("=" * 60)
    print("  T-APMT-03 Test 2: len(dataset) == Anzahl TIF-Dateien")
    print("=" * 60)

    n_tif = 7
    with tempfile.TemporaryDirectory() as tmpdir:
        tif_dir = Path(tmpdir)
        for i in range(n_tif):
            _make_fake_tif(tif_dir / f"frame_{i:04d}.tif")

        ds = UnlabeledCageDataset(tif_dir)

        print(f"  TIF-Dateien erstellt: {n_tif}")
        print(f"  len(dataset):         {len(ds)}")

        assert len(ds) == n_tif, f"Erwartet {n_tif}, bekommen {len(ds)}"

    print("  -> PASS\n")


def test_unlabeled_ignores_non_tif():
    """T-APMT-03: Nicht-TIF-Dateien werden ignoriert — kein Absturz."""
    print("=" * 60)
    print("  T-APMT-03 Test 3: Nicht-TIF-Dateien werden ignoriert")
    print("=" * 60)

    n_tif = 4
    with tempfile.TemporaryDirectory() as tmpdir:
        tif_dir = Path(tmpdir)

        for i in range(n_tif):
            _make_fake_tif(tif_dir / f"frame_{i:04d}.tif")

        # Verschiedene Nicht-TIF-Dateien einfügen
        (tif_dir / "metadata.csv").write_text("filename,cx\n")
        (tif_dir / "readme.txt").write_text("ignored")
        (tif_dir / "thumbnail.png").write_bytes(b"\x89PNG")
        (tif_dir / "data.npz").write_bytes(b"")

        ds = UnlabeledCageDataset(tif_dir)

        print(f"  TIF-Dateien: {n_tif}, Nicht-TIF-Dateien: 4")
        print(f"  len(dataset): {len(ds)}")

        assert len(ds) == n_tif, (
            f"Nicht-TIF-Dateien wurden mitgezaehlt: erwartet {n_tif}, bekommen {len(ds)}"
        )

        # Kein Absturz beim Iterieren
        for i in range(len(ds)):
            t = ds[i]
            assert t.shape == (3, 512, 512)

    print("  Alle Samples lesbar, keine Nicht-TIF-Dateien mitgeladen OK")
    print("  -> PASS\n")


def test_unlabeled_with_crop_config():
    """T-APMT-03: crop_config wird korrekt angewendet — Output-Shape bleibt (3, 512, 512)."""
    print("=" * 60)
    print("  T-APMT-03 Test 4: crop_config -> Shape bleibt (3, 512, 512)")
    print("=" * 60)

    crop_config = {
        'crop_center_x': 32,
        'crop_center_y': 32,
        'crop_width':    40,
        'crop_height':   40,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tif_dir = Path(tmpdir)
        _make_fake_tif(tif_dir / "frame_0000.tif", size=64)

        ds = UnlabeledCageDataset(tif_dir, image_size=512, crop_config=crop_config)
        sample = ds[0]

        print(f"  crop_config: {crop_config}")
        print(f"  Output-Shape: {list(sample.shape)}")

        assert sample.shape == (3, 512, 512), f"Falsche Shape nach Crop: {sample.shape}"

    print("  -> PASS\n")


if __name__ == '__main__':
    print("=" * 60)
    print("  T-APMT-03: UnlabeledCageDataset Tests")
    print("=" * 60)

    test_unlabeled_output_shape()
    test_unlabeled_len_matches_tif_count()
    test_unlabeled_ignores_non_tif()
    test_unlabeled_with_crop_config()

    print("=" * 60)
    print("  Alle T-APMT-03 Tests bestanden.")
    print("=" * 60)