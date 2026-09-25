"""Dataset- und DataLoader-Klassen für die Käfig-Segmentierung.

Drei Dataset-Varianten: CageBearingDataset (metadata.csv-gekoppelt, Legacy-
Source-Supervised-Pfad), MaterializedSplitDataset (flacher Split-Unterordner
aus datensplit.py::materialize(), Mixed-Ansatz) und UnlabeledCageDataset
(Target-Domain ohne Masken, APMT). Dazu split_dataset()/get_dataloaders()
als DEPRECATED-Legacy-Split-Factory für den Source-Supervised-Pfad.

Importiert von training.py, training_apmt.py sowie diversen Tools/Tests.

Datenstruktur (eine Aufnahme):
    tif_dir/                            ← TIF-Bilder (beliebiger Pfad, per Dialog)
        frame_0001.tif
        frame_0002.tif
        ...

    MASK_DIR / tif_dir.name /           ← Masken + Metadaten (fixiert, aus paths.py)
        masks/
            frame_0001_mask.png
            frame_0002_mask.png
            ...
        metadata.csv                    ← eine CSV für alles (aus mask_generator.py)

metadata.csv-Spalten (gelesene Spalten):
    filename        Bildname ohne Extension
    cx_inner, cy_inner, a_inner, b_inner, alpha_inner   Innenkante [px / rad]
    cx_outer, cy_outer, a_outer, b_outer, alpha_outer   Außenkante [px / rad]
    flag            OK | CHECK          → nur 'OK'-Bilder werden geladen
    problem         Leer oder "1,2,3"   → nur zur Information, nicht genutzt

Augmentation (Yang et al., Abschnitt 2.2.3):
    Augmentation wird AUSSCHLIESSLICH auf Trainingsbilder angewendet.
    Val- und Test-Bilder werden nie augmentiert – immer nur Resize + Normalisierung.
    Die Trennung ist durch zwei separate Dataset-Objekte garantiert (nicht nur ein Flag).

Datenfluss pro Sample:
    .tif (1024×1024, RGB)
        → Crop (crop_width×crop_height aus crop_config, optional)
        → Resize (512×512, bilinear)
        → [nur Training] Augmentation (Flip, Rotation, Rauschen)
        → Normalisierung [0,255] → [0,1]
        → Tensor [3, 512, 512], float32

    _mask.png (1024×1024, binär)
        → Crop (identisch zum Bild, gleicher Ausschnitt)
        → Resize (512×512, nearest-neighbor)  ← kein Interpolations-Artefakt
        → Tensor [512, 512], int64, {0, 1}

Author: Danil Almahalli
Date: September 2026
"""

import csv
import re
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from pathlib import Path
from typing import Optional

from kaefigdynamik.paths import BASE_TIF_DIR, MASK_DIR

# ===========================================================================
# DATASET
# ===========================================================================

class CageBearingDataset(Dataset):
    """PyTorch Dataset für eine Aufnahme (ein TIF-Ordner).

    Koppelt automatisch:
        tif_dir/*.tif    ←→    MASK_DIR/tif_dir.name/masks/*_mask.png
                         ←→    MASK_DIR/tif_dir.name/metadata.csv

    Jedes Sample (ein Bild) enthält:
        'image'    : Tensor [3, 512, 512], float32, Wertebereich [0, 1]
        'mask'     : Tensor [512, 512],   int64,   Werte {0=Hintergrund, 1=Käfig}
        'meta'     : dict mit image_id, tif_path, mask_path

    Parameters
    ----------
    tif_dir : str or Path
        Pfad zum TIF-Bildordner der Aufnahme.
    image_size : int, optional
        Netzwerk-Eingabegröße (Default 512, nach Yang et al.).
    augment : bool, optional
        Augmentation aktivieren? → NUR bei Training=True setzen (Default False).
    aug_config : dict or None, optional
        Augmentation-Parameter (siehe _apply_augmentation).
    crop_config : dict or None, optional
        Crop-Konfiguration (crop_center_x/y, crop_width/height), oder None.
    """

    def __init__(
        self,
        tif_dir: str | Path,
        image_size: int = 512,
        augment: bool = False,
        aug_config: Optional[dict] = None,
        crop_config: Optional[dict] = None,
    ):
        self.tif_dir     = Path(tif_dir)
        self.image_size  = image_size
        self.augment     = augment
        self.crop_config = crop_config
        self.aug_config  = aug_config or {
            'hflip':      True,
            'vflip':      True,
            'rotate90':   True,   # 0°/90°/180°/270° (Yang et al. Abschn. 2.2.3)
            'noise_std':  0.02,   # Gauss-Rauschen (Yang et al. Abschn. 2.2.3)
            'brightness': 0.10,   # ±10% Helligkeitsvariation
        }

        # Masken und Metadaten: fixierter Pfad aus paths.py
        self.aufnahme_dir = BASE_TIF_DIR / self.tif_dir.name
        self.mask_dir     = MASK_DIR / self.tif_dir.name / "masks"
        self.metadata_csv = MASK_DIR/ self.tif_dir.name/ "metadata.csv"

        # Samples laden (nur flag='OK')
        self.samples = self._load_samples()

        if len(self.samples) == 0:
            print(f"[WARN] Keine gültigen Samples gefunden.")
            print(f"       TIF-Ordner:   {self.tif_dir}")
            print(f"       Aufnahme-Dir: {self.aufnahme_dir}")
            print(f"       Prüfe: metadata.csv vorhanden? flag='OK' vorhanden?")

    def _load_samples(self) -> tuple[list[dict], dict]:
        """Liest metadata.csv und koppelt TIF-Bilder mit Masken.

        Gibt nur Samples mit flag='OK' zurück. Prüft ob TIF-Bild und Maske
        existieren.

        Returns
        -------
        samples : list of dict
            Je ein dict mit 'image_id', 'tif_path', 'mask_path'.

        Raises
        ------
        FileNotFoundError
            Wenn metadata.csv nicht existiert.
        """
        if not self.metadata_csv.exists():
            raise FileNotFoundError(
                f"metadata.csv nicht gefunden:\n  {self.metadata_csv}\n"
                f"  -> mask_generator.py zuerst ausführen."
            )

        samples   = []
        # (image_id, tif_exists_on_disk, mask_exists_on_disk, problem_code)
        excluded: list[tuple[str, bool, bool, str]] = []

        with open(self.metadata_csv, newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            reader.fieldnames = [n.strip() for n in reader.fieldnames]

            for row in reader:
                row = {k.strip(): v.strip() for k, v in row.items()}

                image_id = row['filename']

                # Nur OK-Bilder (flag != 'OK' = fehlerhafte Geometrie / CHECK)
                if row.get('flag', '') != 'OK':
                    # Prüfe ob TIF und Maske physisch existieren → werden NICHT geladen
                    excluded.append((
                        image_id,
                        (self.tif_dir  / f"{image_id}.tif").exists(),
                        (self.mask_dir / f"{image_id}_mask.png").exists(),
                        row.get('problem', ''),
                    ))
                    continue

                # TIF-Pfad: metadata.csv speichert Stem ohne Extension
                tif_path = self.tif_dir / f"{image_id}.tif"
                if not tif_path.exists():
                    continue

                # Masken-Pfad
                mask_path = self.mask_dir / f"{image_id}_mask.png"
                if not mask_path.exists():
                    continue

                samples.append({
                    'image_id':  image_id,
                    'tif_path':  tif_path,
                    'mask_path': mask_path,
                })

        if excluded:
            n_tif  = sum(1 for _, t, _, _ in excluded if t)
            n_mask = sum(1 for _, _, m, _ in excluded if m)
            print(
                f"[EXCLUDE] {len(excluded)} Frames mit flag!='OK' ausgeschlossen "
                f"(TIF auf Disk: {n_tif}/{len(excluded)}, "
                f"Masken-PNG auf Disk: {n_mask}/{len(excluded)}) -> werden nicht geladen."
            )

        samples.sort(
            key=lambda s: int(re.search(r'(-?\d+)', s['image_id']).group(1))
        )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]

        # ── Bild laden ───────────────────────
        image = cv2.imread(str(s['tif_path']), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Bild nicht lesbar: {s['tif_path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # ── Maske laden ──────────────────────
        mask = cv2.imread(str(s['mask_path']), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Maske nicht lesbar: {s['mask_path']}")
        mask = (mask > 127).astype(np.uint8)  # → {0, 1}

        # ── Crop ──────────────────────────────
        # crop_config liefert Mittelpunkt + Größe aus crop_selector.py.
        # Bild und Maske werden mit identischem Ausschnitt gecroppt,
        # damit Pixelkorrespondenz erhalten bleibt.
        if self.crop_config:
            H, W = image.shape[:2]
            ccx = self.crop_config['crop_center_x']
            ccy = self.crop_config['crop_center_y']
            cw  = self.crop_config['crop_width']
            ch  = self.crop_config['crop_height']
            x1 = max(0, ccx - cw // 2)
            y1 = max(0, ccy - ch // 2)
            x2 = min(W, x1 + cw)
            y2 = min(H, y1 + ch)
            image = image[y1:y2, x1:x2]
            mask  = mask[y1:y2, x1:x2]

        # ── Resize auf Netzwerkgröße ─────────
        image = cv2.resize(
            image, (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        mask = cv2.resize(
            mask, (self.image_size, self.image_size),
            interpolation=cv2.INTER_NEAREST,
        )

        # ── Augmentation (nur wenn augment=True) ─
        # augment=True wird AUSSCHLIESSLICH für Trainingsbilder gesetzt.
        # Val- und Test-Datasets werden immer mit augment=False erstellt.
        if self.augment:
            image, mask = self._apply_augmentation(image, mask)

        # ── Normalisierung [0,255] → [0,1] ───
        image = image.astype(np.float32) / 255.0

        # ── Tensoren ─────────────────────────
        image_tensor = torch.from_numpy(image).permute(2,0,1)  # [3, H, W]
        mask_tensor  = torch.from_numpy(mask).long()          # [H, W]

        return {
            'image': image_tensor,
            'mask':  mask_tensor,
            'meta': {
                'image_id':  s['image_id'],
                'tif_path':  str(s['tif_path']),
                'mask_path': str(s['mask_path']),
            },
        }

    def _apply_augmentation(
        self,
        image: np.ndarray,
        mask:  np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Geometrische + photometrische Augmentation.

        Geometrisch (synchron auf Bild UND Maske, damit Ausrichtung erhalten bleibt):
            Horizontaler Flip  (50% Wahrscheinlichkeit)
            Vertikaler Flip    (50%)
            90°-Rotation       (0°/90°/180°/270° gleichverteilt)
            → Yang et al. Abschn. 2.2.3: "random 90°, 180°, or 270° rotations"

        Photometrisch (NUR auf Bild, Maske bleibt unverändert):
            Gauss-Rauschen     → Yang et al. Abschn. 2.2.3: "injecting Gaussian noise"
            Helligkeitsvariation

        Parameters
        ----------
        image : np.ndarray
            RGB-Bild nach Resize, vor Normalisierung ([0, 255], uint8).
        mask : np.ndarray
            Binäre Maske, dieselbe räumliche Auflösung wie image.

        Returns
        -------
        image : np.ndarray
            Augmentiertes Bild, gleiche Shape/dtype wie Input.
        mask : np.ndarray
            Augmentierte Maske, gleiche Shape/dtype wie Input.
        """
        cfg = self.aug_config

        # Geometrisch – Bild und Maske synchron
        if cfg.get('hflip', True) and np.random.random() < 0.5:
            image = np.fliplr(image).copy()
            mask  = np.fliplr(mask).copy()

        if cfg.get('vflip', True) and np.random.random() < 0.5:
            image = np.flipud(image).copy()
            mask  = np.flipud(mask).copy()

        if cfg.get('rotate90', True):
            k = np.random.randint(0, 4)      # 0, 1, 2, 3 × 90°
            image = np.rot90(image, k).copy()
            mask  = np.rot90(mask,  k).copy()

        # Photometrisch – nur Bild
        img_f = image.astype(np.float32)

        noise_std = cfg.get('noise_std', 0.02)
        if noise_std > 0:
            img_f += np.random.normal(0, noise_std * 255, img_f.shape).astype(np.float32)

        brightness = cfg.get('brightness', 0.10)
        if brightness > 0:
            img_f *= 1.0 + np.random.uniform(-brightness, brightness)

        image = np.clip(img_f, 0, 255).astype(np.uint8)
        return image, mask


# ===========================================================================
# MATERIALISIERTER SPLIT (Mixed-Ansatz)
# ===========================================================================

class MaterializedSplitDataset(CageBearingDataset):
    """CageBearingDataset-Variante für einen materialisierten Split-Unterordner.

    Liest einen Unterordner aus datensplit.py::materialize() (source/ oder
    val/): Frame + Maske liegen flach im selben Ordner
    ({kurz_id}_frame_{nr}.tif + {kurz_id}_frame_{nr}_mask.png) - keine
    metadata.csv/MASK_DIR-Kopplung wie bei CageBearingDataset.

    Keine zweite Selektionsstufe: ALLE .tif-Dateien im Ordner werden
    verwendet - die Split-Entscheidung (welche Frames überhaupt hier
    liegen) wurde bereits in datensplit.py getroffen.

    __getitem__/_apply_augmentation unverändert von CageBearingDataset
    geerbt - nur die Sample-Discovery (_load_samples) unterscheidet sich.
    """

    def __init__(
        self,
        split_role_dir: str | Path,
        image_size: int = 512,
        augment: bool = False,
        aug_config: Optional[dict] = None,
        crop_config: Optional[dict] = None,
    ):
        self.tif_dir     = Path(split_role_dir)
        self.image_size  = image_size
        self.augment     = augment
        self.crop_config = crop_config
        self.aug_config  = aug_config or {
            'hflip':      True,
            'vflip':      True,
            'rotate90':   True,
            'noise_std':  0.02, #??
            'brightness': 0.10, #??
        }

        self.samples = self._load_samples()
        if len(self.samples) == 0:
            print(f"[WARN] Keine Samples in Split-Ordner: {self.tif_dir}")

    def _load_samples(self) -> list[dict]:
        """Listet *.tif direkt im Ordner, koppelt mit co-lokalisierter {stem}_mask.png.

        Returns
        -------
        samples : list of dict
            Je ein dict mit 'image_id', 'tif_path', 'mask_path'; .tif-Dateien
            ohne zugehörige Maske werden übersprungen (mit Warnung).
        """
        tif_paths = sorted(
            (p for p in self.tif_dir.iterdir() if p.is_file() and p.suffix.lower() == '.tif'),
            key=lambda p: p.name,
        )
        samples = []
        for tif_path in tif_paths:
            mask_path = tif_path.with_name(tif_path.stem + '_mask.png')
            if not mask_path.exists():
                print(f"[WARN] Keine Maske fuer {tif_path.name} gefunden - uebersprungen.")
                continue
            samples.append({
                'image_id':  tif_path.stem,
                'tif_path':  tif_path,
                'mask_path': mask_path,
            })
        return samples


# ===========================================================================
# UNLABELED DATASET
# ===========================================================================

class UnlabeledCageDataset(Dataset):
    """Dataset für unlabeled Target-Domain Bilder.

    Lädt nur TIF-Bilder aus einem Ordner — keine Maske, kein Mittelpunkt,
    kein Split. Alle Bilder werden für APMT als Target-Domain verwendet.
    Augmentation findet NICHT im Dataset statt, sondern im Training-Loop.

    Kopplung und Preprocessing sind identisch zu CageBearingDataset:
        .tif (beliebige Größe, RGB)
            → [optional] Crop (crop_config, identisch zu CageBearingDataset)
            → Resize (image_size × image_size, bilinear)
            → Normalisierung [0,255] → [0,1]
            → Tensor [3, image_size, image_size], float32

    Parameters
    ----------
    tif_dir : str or Path
        Pfad zum TIF-Bildordner (nicht-TIF-Dateien werden ignoriert).
    image_size : int, optional
        Netzwerk-Eingabegröße (Default 512, nach Yang et al.).
    crop_config : dict or None, optional
        Identischer Crop-Dict wie CageBearingDataset.
    transform : optional
        Nicht genutzt, für API-Kompatibilität reserviert.
    allowed_stems : set or None, optional
        Menge von Dateinamen ohne Endung (image_id). Wenn gesetzt, werden nur
        .tif-Dateien geladen, deren Stem enthalten ist (APMT-Split: Target-
        Trainingsmenge auf train_count einschränken).
    """

    def __init__(
        self,
        tif_dir: str | Path,
        image_size: int = 512,
        crop_config: Optional[dict] = None,
        transform=None,
        allowed_stems: Optional[set] = None,
    ):
        self.tif_dir    = Path(tif_dir)
        self.image_size = image_size
        self.crop_config = crop_config

        # Nur .tif-Dateien — andere Dateitypen werden still ignoriert
        self.image_paths = sorted(
            [p for p in self.tif_dir.iterdir() if p.suffix.lower() == '.tif'
             and (allowed_stems is None or p.stem in allowed_stems)],
            key=lambda p: p.name,
        )

        if len(self.image_paths) == 0:
            print(f"[WARN] Keine TIF-Dateien in {self.tif_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Gibt nur den Bild-Tensor zurück: [3, image_size, image_size], float32."""
        path = self.image_paths[idx]

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Bild nicht lesbar: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Crop (identisch zu CageBearingDataset.__getitem__)
        if self.crop_config:
            H, W = image.shape[:2]
            ccx = self.crop_config['crop_center_x']
            ccy = self.crop_config['crop_center_y']
            cw  = self.crop_config['crop_width']
            ch  = self.crop_config['crop_height']
            x1 = max(0, ccx - cw // 2)
            y1 = max(0, ccy - ch // 2)
            x2 = min(W, x1 + cw)
            y2 = min(H, y1 + ch)
            image = image[y1:y2, x1:x2]

        # Resize auf Netzwerkgröße (bilinear, wie CageBearingDataset)
        image = cv2.resize(
            image, (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )

        # Normalisierung [0,255] → [0,1]
        image = image.astype(np.float32) / 255.0

        return torch.from_numpy(image).permute(2, 0, 1)  # [3, H, W]


# ===========================================================================
# SPLIT
# ===========================================================================

def split_dataset(
    dataset: CageBearingDataset,
    val_fraction:   float = 0.15,
    test_fraction:  float = 0.10,
    seed:           int   = 42,
    train_count:    Optional[int] = 900,
) -> tuple[Subset, Subset, Subset]:
    """Teilt das Dataset zufällig in Train / Val / Test auf Bildebene.

    .. deprecated::
        rng.permutation()-basiert - liefert bei identischem Seed eine ANDERE
        Permutation als das choice()-basierte select_frames()/
        select_target_split() (Yang-Reproduktion, Mixed-Ansatz). Für neuen
        Split-Code ausschließlich datensplit.py/select_frames()/
        select_target_split() verwenden. Bleibt hier unverändert für den
        bestehenden Source-Supervised-Legacy-Pfad (get_dataloaders())
        erhalten - keine Verhaltensänderung.

    Nutzt eine fixe Trainingsanzahl statt Prozentsplit, damit die absolute
    Trainingsmenge über Aufnahmen mit unterschiedlich vielen validen Frames
    vergleichbar bleibt.

    Parameters
    ----------
    dataset : CageBearingDataset
        Zu splittendes Dataset.
    val_fraction : float, optional
        Anteil Validierungsbilder an der Gesamtmenge (z.B. 0.15 = 15%).
        Bezieht sich immer auf n = len(dataset), nicht auf den Rest nach
        train_count. Nur im Source-Modus (test_fraction>0) wirksam
        (Default 0.15).
    test_fraction : float, optional
        Modus-Schalter, sofern train_count gesetzt ist:
            > 0  → Source-Modus: Rest nach train_count/val_fraction geht in Test.
            == 0 → Target-Modus: kompletter Rest nach train_count geht in Test,
                   kein Val-Split (leeres Subset) – kein Early-Stopping/Tuning
                   auf Target-Seite.
        Ist train_count=None, wirkt test_fraction wie gehabt als direkter
        Prozentanteil (Legacy-Prozentsplit). Default 0.10.
    seed : int, optional
        Zufallszahl-Startwert – gleicher Seed → identischer Split (Default 42).
    train_count : int or None, optional
        Feste Trainingsbildanzahl (Default 900, Source-Konvention). None →
        Legacy-Prozentsplit (75/15/10 bei den Defaultwerten).

    Returns
    -------
    train_subset : Subset
    val_subset : Subset
    test_subset : Subset
        PyTorch Subset-Objekte; kein Bild ist in zwei Splits (garantiert
        durch disjunkte Index-Mengen).

    Raises
    ------
    ValueError
        Wenn n < train_count, oder train_count + val_fraction die
        verfügbaren Frames übersteigt (Source-Modus).

    Examples
    --------
    Source (train_count=900, val_fraction=0.15, test_fraction=0.10, n=1284):
        train: 900 Bilder
        val:   193 Bilder (15% von n)
        test:  191 Bilder (Rest)

    Target (train_count=1000, test_fraction=0.0, n=1257):
        train: 1000 Bilder
        val:   0 Bilder (kein Val-Split für Target)
        test:  257 Bilder (kompletter Rest)
    """
    rng = np.random.default_rng(seed)
    n = len(dataset)

    # Zufällig mischen
    indices = rng.permutation(n).tolist()

    if train_count is not None:
        if n < train_count:
            raise ValueError(
                f"Nicht genug valide Frames für train_count={train_count}: "
                f"nur {n} valide Frames vorhanden."
            )

        if test_fraction > 0:
            # Source-Modus: fixes Train, 15%-Val, Rest Test
            n_val  = int(round(val_fraction * n))
            n_test = n - train_count - n_val
            if n_test < 0:
                raise ValueError(
                    f"train_count={train_count} + val_fraction={val_fraction} "
                    f"({n_val} Bilder) übersteigt die verfügbaren {n} Frames."
                )
        else:
            # Target-Modus: fixes Train, kompletter Rest als Test, kein Val
            # (kein Early-Stopping/Tuning auf Target-Seite)
            n_val  = 0
            n_test = n - train_count

        train_idx = indices[:train_count]
        val_idx   = indices[train_count : train_count + n_val]
        test_idx  = indices[train_count + n_val : train_count + n_val + n_test]
    else:
        # Legacy-Prozentsplit (Fallback, z.B. für ältere Tests)
        n_test = int(n * test_fraction)
        n_val  = int(n * val_fraction)

        test_idx  = indices[:n_test]
        val_idx   = indices[n_test : n_test + n_val]
        train_idx = indices[n_test + n_val:]

    count_info = f", train_count={train_count}" if train_count is not None else ""
    print(f"  Split (seed={seed}{count_info}):")
    print(f"    Train: {len(train_idx):5d} Bilder ({100*len(train_idx)/n:.1f}%)")
    print(f"    Val:   {len(val_idx):5d} Bilder ({100*len(val_idx)/n:.1f}%)")
    print(f"    Test:  {len(test_idx):5d} Bilder ({100*len(test_idx)/n:.1f}%)")

    return (
        Subset(dataset, train_idx),
        Subset(dataset, val_idx),
        Subset(dataset, test_idx),
    )


# ===========================================================================
# DATALOADER FACTORY
# ===========================================================================

def get_dataloaders(
    tif_dir:        str | Path,
    image_size:     int   = 512,
    batch_size:     int   = 4,
    num_workers:    int   = 4,
    val_fraction:   float = 0.15,
    test_fraction:  float = 0.10,
    seed:           int   = 42,
    train_count:    Optional[int] = 900,
    aug_config:     Optional[dict] = None,
    crop_config:    Optional[dict] = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Erzeugt Train/Val/Test DataLoader für eine Aufnahme.

    AUGMENTATION-GARANTIE:
        Augmentation wird AUSSCHLIESSLICH auf Trainingsbilder angewendet.
        Implementierung: zwei separate Dataset-Objekte.
            - base_dataset  (augment=False) → für Split-Berechnung, Val, Test
            - train_dataset (augment=True)  → nur für Trainings-Indices

        Val und Test verwenden IMMER base_dataset (augment=False).

    Parameters
    ----------
    tif_dir : str or Path
        Pfad zum TIF-Ordner der Aufnahme.
    image_size : int, optional
        Netzwerk-Eingabegröße (Default 512, nach Yang et al.).
    batch_size : int, optional
        Bilder pro Trainingsschritt (Default 4). RTX 3060 (12GB): 4–8 bei
        512×512, Mac (MPS): 2–4.
    num_workers : int, optional
        Parallele Datenlader-Prozesse (Default 4). Windows/Linux RTX: 4,
        Mac MPS: 0 (MPS verlangt num_workers=0).
    val_fraction : float, optional
        Anteil Validierungsbilder an der Gesamtmenge (0.15 = 15%, nur
        Source-Modus, Default 0.15).
    test_fraction : float, optional
        Modus-Schalter für split_dataset (>0 = Source-Modus mit Val+Test-
        Split, 0.0 = Target-Modus: kein Val, Rest komplett in Test).
        Default 0.10.
    seed : int, optional
        Zufallsseed für reproduzierbaren Split (Default 42).
    train_count : int or None, optional
        Feste Trainingsbildanzahl (Default 900). None → Legacy-Prozentsplit.
    aug_config : dict or None, optional
        Augmentation-Parameter, an CageBearingDataset durchgereicht.
    crop_config : dict or None, optional
        Crop-Konfiguration, an CageBearingDataset durchgereicht.

    Returns
    -------
    train_loader : DataLoader
    val_loader : DataLoader
    test_loader : DataLoader

    Examples
    --------
        train_dl, val_dl, test_dl = get_dataloaders(tif_dir, batch_size=4)
        for batch in train_dl:
            images = batch['image']   # [B, 3, 512, 512]
            masks  = batch['mask']    # [B, 512, 512]
    """
    tif_dir = Path(tif_dir)

    # ── Basis-Dataset: KEIN Augmentation ─────────────────────────────────
    # Wird für Split-Berechnung, Val und Test verwendet.
    base_dataset = CageBearingDataset(
        tif_dir=tif_dir,
        image_size=image_size,
        augment=False,           # ← KEIN Augmentation
        crop_config=crop_config,
    )
    print(f"\n  Aufnahme: {tif_dir.name}")
    print(f"  Bilder (flag=OK): {len(base_dataset)}")

    # ── Split ─────────────────────────────────────────────────────────────
    train_subset, val_subset, test_subset = split_dataset(
        base_dataset,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=seed,
        train_count=train_count,
    )

    # ── Trainings-Dataset: MIT Augmentation ──────────────────────────────
    # Separates Dataset-Objekt, damit augment=True nur für Training gilt.
    # Val/Test zeigen weiterhin auf base_dataset (augment=False).
    train_dataset_aug = CageBearingDataset(
        tif_dir=tif_dir,
        image_size=image_size,
        augment=True,            # ← NUR hier True
        aug_config=aug_config,
        crop_config=crop_config,
    )
    # Dieselben Indices wie train_subset, aber mit Augmentation
    train_subset_aug = Subset(train_dataset_aug, train_subset.indices)

    # ── DataLoader ────────────────────────────────────────────────────────
    train_loader = DataLoader(
        train_subset_aug,
        batch_size=batch_size,
        shuffle=True,            # Reihenfolge pro Epoche mischen
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,          # Letzter unvollständiger Batch wird verworfen
    )
    val_loader = DataLoader(
        val_subset,              # ← base_dataset (kein Augmentation)
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_subset,             # ← base_dataset (kein Augmentation)
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    print(f"  Train-Batches: {len(train_loader)} (à {batch_size} Bilder, augmentiert)")
    print(f"  Val-Batches:   {len(val_loader)}   (à {batch_size} Bilder, original)")
    print(f"  Test-Batches:  {len(test_loader)}   (à {batch_size} Bilder, original)")

    return train_loader, val_loader, test_loader