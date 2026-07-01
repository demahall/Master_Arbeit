"""
Test des Dataset & Dataloader mit synthetischen Daten.
Simuliert die vollständige Daten-Pipeline ohne echte Bilder.
"""

import tempfile
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import csv

# Eigene Module
from Yang_Algorithmus.pipeline.dataset import CageBearingDataset, UnlabeledCageDataset, split_dataset, get_dataloaders


def create_synthetic_dataset(
    base_dir: Path,
    n_configs: int = 3,
    n_images_per_config: int = 20,
    image_size: int = 1024,
):
    """
    Erzeugt einen kompletten synthetischen Datensatz:
    - .tif-Bilder in images/<config>/
    - _mask.png in masks/<config>/
    - Holland-CSV in holland/
    """
    image_dir = base_dir / 'images'
    mask_dir = base_dir / 'masks'
    holland_dir = base_dir / 'holland'

    for d in [image_dir, mask_dir, holland_dir]:
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    all_holland_rows = []

    for cfg_idx in range(n_configs):
        config_name = f'config_{chr(65 + cfg_idx)}'  # config_A, config_B, ...
        (image_dir / config_name).mkdir(exist_ok=True)
        (mask_dir / config_name).mkdir(exist_ok=True)

        # Jede Konfiguration hat leicht andere Geometrie
        base_r_inner = 180 + cfg_idx * 5
        base_r_outer = 210 + cfg_idx * 5
        base_cx = 512 + rng.uniform(-3, 3)
        base_cy = 512 + rng.uniform(-3, 3)

        for img_idx in range(n_images_per_config):
            frame_name = f'frame_{img_idx:04d}'

            # Leichte Frame-zu-Frame-Variation (Exzentrizität, Rauschen)
            cx = base_cx + rng.uniform(-2, 2)
            cy = base_cy + rng.uniform(-2, 2)
            r_inner = base_r_inner + rng.uniform(-1, 1)
            r_outer = base_r_outer + rng.uniform(-1, 1)

            # ── Synthetisches Bild erzeugen ──
            img = _make_simple_bearing_image(
                image_size, cx, cy, r_inner, r_outer,
                noise_std=8 + cfg_idx * 3,  # Mehr Rauschen bei höheren Configs
                rng=rng,
            )

            # ── Maske erzeugen (Holland-Kreisfit) ──
            mask, quality = make_mask_from_params(
                (image_size, image_size),
                cx_inner=cx, cy_inner=cy, r_inner=r_inner,
                cx_outer=cx + 0.3, cy_outer=cy - 0.2, r_outer=r_outer,
                image_id=frame_name,
            )

            # ── Speichern ───────────────────
            img_path = image_dir / config_name / f'{frame_name}.tif'
            mask_path = mask_dir / config_name / f'{frame_name}_mask.png'

            cv2.imwrite(str(img_path), img)
            cv2.imwrite(str(mask_path), mask)  # mask ist schon {0, 255}

            # ── Holland-Daten sammeln ────────
            all_holland_rows.append({
                'image_id': frame_name,
                'config': config_name,
                'cx_inner': f'{cx:.3f}',
                'cy_inner': f'{cy:.3f}',
                'r_inner': f'{r_inner:.3f}',
                'cx_outer': f'{cx + 0.3:.3f}',
                'cy_outer': f'{cy - 0.2:.3f}',
                'r_outer': f'{r_outer:.3f}',
            })

    # ── CSV schreiben ────────────────────
    csv_path = holland_dir / 'all_configs.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'image_id', 'config', 'cx_inner', 'cy_inner', 'r_inner',
            'cx_outer', 'cy_outer', 'r_outer'
        ])
        writer.writeheader()
        writer.writerows(all_holland_rows)

    total = n_configs * n_images_per_config
    print(f"  Synthetischer Datensatz erstellt:")
    print(f"    {n_configs} Konfigurationen × {n_images_per_config} Bilder = {total}")
    print(f"    Bilder:  {image_dir}")
    print(f"    Masken:  {mask_dir}")
    print(f"    Holland: {csv_path}")
    return base_dir


def _make_simple_bearing_image(
    size, cx, cy, r_inner, r_outer, noise_std=10, rng=None
):
    """Einfaches synthetisches Lagerbild."""
    if rng is None:
        rng = np.random.default_rng()

    img = np.full((size, size), 30, dtype=np.float32)
    Y, X = np.ogrid[:size, :size]
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2)

    # Käfig
    cage = (dist >= r_inner) & (dist <= r_outer)
    img[cage] = 140

    # Außenring
    img[(dist > r_outer) & (dist <= r_outer + 30)] = 210

    # Rauschen
    img += rng.normal(0, noise_std, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_dataset():
    """Test: Dataset laden, Samples prüfen, Shapes validieren."""
    print("\n" + "=" * 60)
    print("  Test 1: CageBearingDataset")
    print("=" * 60)

    base_dir = Path('/tmp/cage_cv_test')
    create_synthetic_dataset(base_dir, n_configs=3, n_images_per_config=20)

    ds = CageBearingDataset(
        image_dir=base_dir / 'images',
        mask_dir=base_dir / 'masks',
        holland_csv=base_dir / 'holland' / 'all_configs.csv',
        image_size=512,
        augment=False,
    )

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
    print(f"  Centroid:       {sample['centroid'].tolist()}")
    print(f"  Meta:           {sample['meta']}")

    assert sample['image'].shape == (1, 512, 512)
    assert sample['image'].dtype == torch.float32
    assert sample['mask'].shape == (512, 512)
    assert sample['mask'].dtype == torch.int64
    assert set(torch.unique(sample['mask']).tolist()).issubset({0, 1})
    assert sample['centroid'].shape == (2,)

    print("  → PASS")
    return ds


def test_augmentation():
    """Test: Augmentation ändert Bilder, lässt Masken-Klassen intakt."""
    print("\n" + "=" * 60)
    print("  Test 2: Augmentation")
    print("=" * 60)

    base_dir = Path('/tmp/cage_cv_test')

    ds_no_aug = CageBearingDataset(
        image_dir=base_dir / 'images',
        mask_dir=base_dir / 'masks',
        image_size=512, augment=False,
    )

    ds_aug = CageBearingDataset(
        image_dir=base_dir / 'images',
        mask_dir=base_dir / 'masks',
        image_size=512, augment=True,
    )

    # Gleicher Index, aber augmentierte Version sollte anders aussehen
    s_orig = ds_no_aug[0]
    s_aug = ds_aug[0]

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
    """Test: Train/Val/Test-Split nach Konfiguration."""
    print("\n" + "=" * 60)
    print("  Test 3: Train/Val/Test Split")
    print("=" * 60)

    base_dir = Path('/tmp/cage_cv_test')
    ds = CageBearingDataset(
        image_dir=base_dir / 'images',
        mask_dir=base_dir / 'masks',
        image_size=512,
    )

    train, val, test = split_dataset(
        ds, val_fraction=0.15, test_fraction=0.10,
        seed=42, by_config=True,
    )

    print(f"  Train: {len(train)} Samples")
    print(f"  Val:   {len(val)} Samples")
    print(f"  Test:  {len(test)} Samples")

    # Kein Overlap
    train_ids = set(train.indices)
    val_ids = set(val.indices)
    test_ids = set(test.indices)
    assert len(train_ids & val_ids) == 0, "Overlap Train/Val!"
    assert len(train_ids & test_ids) == 0, "Overlap Train/Test!"
    assert len(val_ids & test_ids) == 0, "Overlap Val/Test!"
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(ds)

    print("  Kein Overlap zwischen Splits ✓")
    print("  → PASS")


def test_dataloader():
    """Test: DataLoader liefert korrekte Batches."""
    print("\n" + "=" * 60)
    print("  Test 4: DataLoader (Batch-Verarbeitung)")
    print("=" * 60)

    base_dir = Path('/tmp/cage_cv_test')

    train_dl, val_dl, test_dl = get_dataloaders(
        image_dir=base_dir / 'images',
        mask_dir=base_dir / 'masks',
        holland_csv=base_dir / 'holland' / 'all_configs.csv',
        image_size=512,
        batch_size=4,
        num_workers=0,      # 0 für Test-Stabilität
        seed=42,
        split_by_config=True,
    )

    # Einen Batch laden
    batch = next(iter(train_dl))

    print(f"\n  Batch-Shapes:")
    print(f"    Images:    {batch['image'].shape}")
    print(f"    Masks:     {batch['mask'].shape}")
    print(f"    Centroids: {batch['centroid'].shape}")
    print(f"    Meta IDs:  {batch['meta']['image_id']}")

    assert batch['image'].shape == (4, 1, 512, 512)
    assert batch['mask'].shape == (4, 512, 512)
    assert batch['centroid'].shape == (4, 2)

    print("  → PASS")
    return train_dl


def test_visualization(train_dl):
    """Visualisiert einen Batch für manuelle Kontrolle."""
    print("\n" + "=" * 60)
    print("  Test 5: Batch-Visualisierung")
    print("=" * 60)

    batch = next(iter(train_dl))

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle("DataLoader Test – Ein Batch (4 Samples)", fontsize=14, fontweight='bold')

    for i in range(4):
        img = batch['image'][i, 0].numpy()    # [512, 512]
        msk = batch['mask'][i].numpy()         # [512, 512]
        cx, cy = batch['centroid'][i].tolist()
        meta = {
            'image_id': batch['meta']['image_id'][i],
            'config_name': batch['meta']['config_name'][i],
        }

        # Bild
        axes[0, i].imshow(img, cmap='gray', vmin=0, vmax=1)
        if cx > 0 and cy > 0:
            axes[0, i].plot(cx, cy, 'r+', ms=12, mew=2)
        axes[0, i].set_title(f"{meta.get('image_id', '?')}\n{meta.get('config_name', '?')}")
        axes[0, i].axis('off')

        # Maske
        axes[1, i].imshow(msk, cmap='gray')
        axes[1, i].set_title(f'Maske | Käfig-Px: {msk.sum():,}')
        axes[1, i].axis('off')

    axes[0, 0].set_ylabel('Bild\n(augmentiert)', fontsize=11)
    axes[1, 0].set_ylabel('Ground Truth\n(Holland-Kreisfit)', fontsize=11)

    plt.tight_layout()
    out_path = Path('/mnt/user-data/outputs/dataloader_test.png')
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Visualisierung: {out_path}")
    print("  → PASS")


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