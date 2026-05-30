# CLAUDE.md – Masterthesis almahalli_thesis

## Project Overview

**Author:** Danil Almahalli, TU Darmstadt PTW  
**Supervisor:** Christiane Melzer M.Sc., Prof. Dr.-Ing. M. Weigold  
**Topic:** Optimization of an image-based recognition and evaluation method using computer vision for analyzing and detecting the cage dynamics of angular contact ball bearings in motor spindles.  
**Deadline:** 31.08.2026 | **Zwischenkolloquium:** 22.07.2026

The existing baseline method (**Holland algorithm**) uses a MATLAB-based Zhou Operator's ellipse fit. It stores results in `evalParam.mat` including ellipse parameters (x, y, a, b, θ) for inner and outer cage edges, bearing geometry, and calibration data. Holland is accurate (~0.5 px) but slow (~6 hours for 3000 images) and processes sequentially.

This thesis develops faster alternatives that match or exceed Holland's accuracy. Two replacement algorithms are implemented and validated against Holland as ground-truth:

1. **Yang_Algorithmus** – Deep-learning segmentation (SAM-UNet) based on Yang et al. (2026).  
   Flow: `.tif` RGB images → binary ring mask (from Holland) → U-Net training → segmentation → circle fit → centroid [px].

2. **Ouellet_Algorithmus** – Classical CV ellipse detector based on Ouellet & Hébert (2007).  
   Flow: `.tif` RGB images → ROI definition → preprocessing → gradient lines → dual conic fit → ellipse parameters (x, y, a, b, θ) [px].

Both methods produce CSV files with centroid/ellipse data that feed shared validation scripts comparing Holland ↔ Ouellet ↔ Yang.

---

## Current Phase

**Priority NOW:** Validate both methods as-is on the existing problem. Do not modify the original algorithms (Yang, Ouellet) before confirming they work on our bearing images. The key question is: does the paper's algorithm, applied to our data, detect the cage centroid accurately and robustly?

**Next steps (in order):**
1. Complete RGB migration (code consistency fix)
2. Add outer ring detection to both methods
3. Build inference pipeline for running trained model on arbitrary recordings
4. Run validation: compare Yang and Ouellet against Holland across multiple recordings
5. Implement coordinate system shift (outer ring = origin)
6. Robustness testing across different recordings (varying preload, clearance, etc.)

**Not yet:** CircleFit → EllipseFit migration, Phase 7 (domain adaptation), Kontaktstelle derivation.

---

## Directory Structure

```
almahalli_thesis/
├── paths.py                        # Central path config – ALL modules import this
├── mat_loader/
│   └── mat_loader.py               # HDF5/MATLAB .mat reader (shared by both methods)
│
├── Yang_Algorithmus/
│   ├── config.py                   # Dataclass config: DataConfig, TrainConfig, EvalConfig
│   ├── mask_generator.py           # Phase 0: Holland .mat → binary ring masks + metadata.csv
│   ├── dataset.py                  # Phase 1: CageBearingDataset + train/val/test split + DataLoader
│   ├── model.py                    # Phase 2: SAM-UNet architecture (ConvBlock, SAM, SAMUNet)
│   ├── training.py                 # Phase 3: Training loop (SGD + cosine LR + BCE+Dice loss)
│   ├── evaluate.py                 # Phase 4: Metrics (Acc/Prec/Recall/F1/IoU) + centroid deviation
│   ├── centroid.py                 # Phase 5: Mask → circle contour → least-squares centroid
│   ├── run.py                      # Entry point: trains then evaluates (Windows-compatible)
│   ├── visualisierung.py           # Loads checkpoint, shows prediction vs GT for test samples
│   ├── mittelpunkt_csv.py          # Exports test-set centroids to CSV (→ evolve into inference.py)
│   ├── test_dataset.py             # Unit tests for dataset pipeline (uses synthetic data)
│   ├── test_model.py               # Unit tests for SAM-UNet (shapes, gradients, param count)
│   └── checkpoints/                # Saved model weights (best_model.pt, checkpoint_epoch_N.pt)
│
├── Ouellet_Algorithmus/
│   ├── run.py                      # Interactive entry point (GUI dialogs, 4 pipeline steps)
│   ├── preprocessing.py            # TIF → NPZ (crop to ROI bounding box, one-time)
│   ├── batch_pipeline.py           # NPZ → CSV (parallel Ouellet fit for all frames)
│   ├── test.py                     # Single-image test: loads NPZ + roi_cache → fit + visualize
│   ├── ROI/
│   │   ├── roi_selector.py         # Interactive OpenCV ROI GUI → roi_cache.json; ROIManager class
│   │   └── roi_auto.py             # create_ring_mask, bounding_box, compute_auto_mask (Otsu + dilation)
│   ├── Detector/
│   │   ├── detector.py             # OuelletEllipseDetector: orchestrates gradient→fit→result
│   │   ├── gradient.py             # Gaussian-derivative gradient lines + weights (Eq. 8–9)
│   │   ├── dual_conic_fit.py       # Weighted dual conic fit (Eq. 7)
│   │   └── ellipse_params.py       # EllipseResult, parameter extraction + covariance (Eq. 3, 10–11)
│   └── Visualisierung/
│       ├── visualisierung_komplett.py  # OpenCV video player: NPZ frames + ellipse overlay
│       └── visualisierung_test.py      # Scientific matplotlib viz: gradient, residuals, ROI steps
│
└── Validierung/                    # Shared validation at root level
    ├── validierung_holland_ouellet.py  # 2-method GUI: Holland vs Ouellet
    └── validierung_drei_methoden.py    # 3-method GUI: Holland vs Ouellet vs Yang
```

**Note:** Validierung lives at project root because it serves both methods equally. Both scripts compare against Holland as baseline. The 3-method script additionally includes Yang.

---

## Recording Folder Convention

Recordings are stored in `BASE_TIF_DIR` with structured folder names encoding test parameters:

```
FAG_M_7.5krpm_203NPL_stable_noAir_001
 │   │  │        │      │       │    │
 │   │  │        │      │       │    └── Sequence number [TODO: clarify with Christiane]
 │   │  │        │      │       └── Air excitation: noAir | mitAir
 │   │  │        │      └── Cage behavior: stable | rattling
 │   │  │        └── Axial preload in N (e.g. 203NPL = 203 N preload)
 │   │  └── Spindle speed (e.g. 7.5krpm = 7500 rpm)
 │   └── Clearance size: S | M | L (Führungsspiel / manufacturing tolerance)
 └── Bearing manufacturer (e.g. FAG)
```

Each folder contains thousands of `.tif` images (1024×1024 RGB, up to 5000 or 5100 fps). The method must work robustly across all parameter combinations. Changing axial preload shifts the bearing position slightly (rebuild required), so camera position may vary between recordings.

---

## evalParam.mat – Holland Reference Data

`evalParam.mat` is Holland's output and the single source of truth for ground-truth geometry and calibration. Both methods depend on it.

### Relevant Fields

| Field | Type | Description |
|-------|------|-------------|
| `evalParam.bearing` | struct | Cage info: name, tolerance, outer diameter, Führungsspiel, Taschenspiel [mm] |
| `evalParam.xBearingCenter` | scalar [px] | Outer ring center x-coordinate = bearing center x |
| `evalParam.yBearingCenter` | scalar [px] | Outer ring center y-coordinate = bearing center y |
| `evalParam.outerRingRadius` | scalar [px] | Outer ring radius |
| `evalParam.UmrechenfaktorPx2mm` | scalar | Pixel-to-mm conversion factor |
| `evalParam.imageFrequency` | scalar | Camera frame rate [fps] |
| `evalParam.OuterCageDiameter_mm` | scalar [mm] | Cage outer edge diameter, measured from bearing center |
| `evalParam.GuidboardDiameter_mm` / `_px` | scalar | Führungsbord diameter [mm] and [px] |
| `evalParam.GuidboardClearance_mm` / `_px` | scalar | Führungsspiel: clearance between cage outer edge and Führungsbord [mm] and [px] |

### Key relationships
- **Outer ring** = circle, fixed, not deformed. Center = (`xBearingCenter`, `yBearingCenter`), Radius = `outerRingRadius`.
- **Coordinate origin:** Outer ring center defines (0, 0). All centroid results should be expressed relative to this origin.
- **pixel_to_mm:** `UmrechenfaktorPx2mm` converts pixel measurements to mm. Required for accuracy reporting in mm.
- **Führungsbord ≠ Außenring:** The Führungsbord diameter is slightly smaller than the outer ring diameter. The Führungsspiel is the clearance between the cage outer edge and the Führungsbord, not the outer ring.

### [TODO] Central Dataclass
Both methods currently read `evalParam.mat` raw via `mat_loader.py`. Create a shared `EvalParams` dataclass (e.g. in `mat_loader/eval_params.py`) that both methods import. This prevents each script from doing its own field extraction and ensures consistent access.

---

## Data Flow

### Yang_Algorithmus

```
evalParam.mat + ergebnis.csv  →  mask_generator.py
    ↓ writes
MASK_DIR/<aufnahme>/masks/*.png  +  metadata.csv

TIF images (BASE_TIF_DIR/<aufnahme>/)  +  metadata.csv
    ↓  dataset.py (CageBearingDataset)
[image tensor, mask tensor, centroid]  →  training.py  →  checkpoints/best_model.pt
    ↓  evaluate.py
metrics dict  +  yang_centroids_test.csv
    ↓  Validierung/validierung_drei_methoden.py
3-method comparison plots (.svg)
```

### Ouellet_Algorithmus

```
TIF images  →  ROI/roi_selector.py  →  *_roi_cache.json
TIF images + roi_cache.json  →  preprocessing.py
    ↓ writes
Output_<name>/preprocessed/*.npz  +  meta.json  +  coarse_mask.npy

*.npz  →  batch_pipeline.py  (uses Detector + ROI/roi_auto)
    ↓ writes
<name>_ergebnisse.csv  (x_center, y_center, a, b, angle_deg, ...)
    ↓  Validierung/validierung_holland_ouellet.py
2-method comparison plots (.svg)
```

---

## Shared Dependencies

Both methods share these modules — changes here affect everything:

| Module | Used by |
|--------|---------|
| `paths.py` | Yang: `dataset.py`, `mask_generator.py`, `run.py`, `visualisierung.py`, `mittelpunkt_csv.py`; Ouellet: `run.py` |
| `mat_loader/mat_loader.py` | `mask_generator.py`, both Validierung scripts |

For method-internal import trees: read the source files directly.

---

## Key Configuration (`paths.py`)

### Current (hardcoded)

| Variable | Value | Used for |
|----------|-------|---------|
| `BASE_TIF_DIR` | `D:/Masterthesis/Ausgewertete_Bilder` | Root for all recording folders |
| `TIF_DIR` | hardcoded single recording path | **[TODO] Replace with dynamic selection** |
| `MASK_DIR` | `D:/Masterthesis/Output_Data/Yang_Algorithmus` | Masks and metadata.csv |
| `CHECK_POINT_PATH` | `Yang_Algorithmus/checkpoints/best_model.pt` | Model checkpoint |
| `OUELLET_DIR` | `D:/Masterthesis/Output_Data/Ouellet_Algorithmus` | Ouellet output CSVs |

### [TODO] Target pattern — dynamic path construction

```python
# paths.py — Constants (unchanged)
BASE_TIF_DIR = Path("D:/Masterthesis/Ausgewertete_Bilder")
OUTPUT_DIR   = Path("D:/Masterthesis/Output_Data")

# Dynamic paths (new) — construct from recording name
def get_recording_dir(aufnahme: str) -> Path:
    """Returns path to TIF folder for a given recording."""
    return BASE_TIF_DIR / aufnahme

def get_output_dir(method: str, aufnahme: str) -> Path:
    """Returns output path for a method + recording combination."""
    return OUTPUT_DIR / method / aufnahme
```

All entry points (`run.py`, `preprocessing.py`, etc.) should offer file-dialog selection for the recording folder, then derive all paths via these functions. No more hardcoded `TIF_DIR`.

---

## Running the Pipelines

### Yang_Algorithmus

```powershell
# Step 0: Generate masks (GUI – needs evalParam.mat + ergebnis.csv + TIF folder)
python Yang_Algorithmus/mask_generator.py

# Step 1–4: Train + evaluate
python Yang_Algorithmus/run.py --tif_dir "D:\..." --epochs 600

# Export centroids CSV for validation
python Yang_Algorithmus/mittelpunkt_csv.py

# 3-method validation
python Validierung/validierung_drei_methoden.py
```

### Ouellet_Algorithmus

```powershell
# Full interactive pipeline (ROI → Preprocessing → Batch fit)
python Ouellet_Algorithmus/run.py

# Or step by step:
python Ouellet_Algorithmus/preprocessing.py --input <tif_dir> --output preprocessed/ --roi roi_cache.json
python Ouellet_Algorithmus/batch_pipeline.py --preprocessed preprocessed/ --output ergebnisse.csv

# 2-method validation
python Validierung/validierung_holland_ouellet.py
```

---

## Design Decisions (Non-negotiable)

### Cross-cutting (both methods)

1. **Holland = Ground Truth.** Holland's output (inner + outer cage edge, each with ellipse parameters x, y, a, b, θ) is used directly. No pixel refinement or correction. Holland uses the Zhou Operator's ellipse fit, stored in `evalParam.mat`.

2. **Images are RGB.** Input: 1024×1024 `.tif`, 3-channel RGB. Yang resizes to 512×512 for the network.  
   `config.py` (`n_channels=3`), `dataset.py`, and `model.py` are consistent RGB (3-channel).

3. **Fase (chamfer), not Phase.** The cage outer diameter has a Fase. It is NOT evaluated — only the well-contrasted region of cage and outer ring is processed. The Fase offset is added mathematically after evaluation, assuming constant Fase thickness that does not deform during operation (confirmed by Christiane).

4. **One `metadata.csv` per recording.** Not separate CSVs. Columns: `image_id, cx/cy/r inner+outer, flag, problem`. Problem codes: 1=ring width<5px, 2=center offset>10px, 3=empty mask. Only `flag='OK'` images enter training.

5. **`paths.py` is the single source of truth for all paths.** Every module imports from `paths.py`. Never hardcode paths elsewhere.

6. **Validate methods as-is first.** Do not modify Yang or Ouellet algorithms before confirming they work on our data. The centroid (Mittelpunkt) is the primary output — if that works, other parameters can follow.

### Yang_Algorithmus specific

7. **Masks generated once from Holland.** `mask_generator.py` creates binary ring masks from `evalParam.mat`. Masks are not regenerated per experiment.

8. **Train/val/test split: 75/15/10%, seed=42, at image level.**

9. **Augmentation only on training data.** Two separate Dataset objects: `augment=True` for train, `augment=False` for val/test. This is structural, not just a flag.

10. **Loss = BCE (pos_weight=6.25) + Dice** on cage channel (channel 1 of 2-channel output).

11. **Centroid extraction: outer contour → algebraic least-squares circle fit (SVD).** Currently circle fit — ellipse fit migration is a future step, not current priority.

12. **`run.py` as entry point** with `if __name__ == '__main__':` guard for Windows multiprocessing compatibility.

### Ouellet_Algorithmus specific

13. **One-time preprocessing** crops TIF to ROI bounding box → `.npz` for speed.

14. **Coarse ring mask computed once; fine mask (Otsu + 2× dilation) recomputed per image.**

15. **Coordinate origin: detector works in crop-coordinates.** `batch_pipeline.py` adds bbox offset back to original-image coordinates before CSV output.

16. **Dual conic formulation** (gradient lines, not edge points), following Ouellet & Hébert (2007).

---

## Do NOT

- **Do not bypass `paths.py`.** All file paths come from `paths.py`. No hardcoded paths in other modules.
- **Do not apply augmentation to val/test data.** The structural separation is intentional.
- **Do not modify Holland ground truth.** No pixel refinement, no post-processing corrections.
- **Do not split CSVs.** One `metadata.csv` per recording.
- **Do not implement Phase 7 (APMT-SAM-UNet / Domain Adaptation) before baseline validation.** Domain adaptation is not needed per Christiane — outer ring is fixed per sequence, only cage moves. Model trained on one geometry should generalize.
- **Do not evaluate the Fase region.** Only well-contrasted contour areas. Fase offset is mathematical post-processing.
- **Do not modify Yang or Ouellet core algorithms before validating them as-is.** First confirm they work on our bearing images, then optimize.

---

## Pending Changes

### 1. Outer Ring Detection (from 28.05.2026 meeting)
**Both methods** must be extended to detect the outer ring inner diameter. Holland uses the same procedure. Implementation:
- Add ROI selector for outer ring in both methods
- Outer ring is a circle, fixed and not deformed
- Once detected: set outer ring center as coordinate origin (0,0), shift coordinate system
- evalParam already provides `xBearingCenter`, `yBearingCenter`, `outerRingRadius` as reference

### 2. Inference Pipeline (Yang)
Evolve `mittelpunkt_csv.py` into a general inference script that:
- Takes ANY recording folder (via file dialog) + trained `best_model.pt`
- Runs each `.tif` through the model
- Extracts cage centroid from predicted mask (via `centroid.py`)
- Writes CSV: `image_id, x_center, y_center`
- Must scale to thousands of images per recording, across multiple recordings
- Christiane requires these CSVs for her dissertation

### 3. pixel_to_mm Calibration
`evalParam.UmrechenfaktorPx2mm` provides the conversion. Not yet integrated into evaluation scripts. Required for reporting accuracy in mm.

### 4. CircleFit → EllipseFit (future)
Yang's `centroid.py` currently does circle fit. Holland outputs ellipse parameters. Migration to ellipse fit is planned but NOT current priority — validate centroid accuracy first. When needed, chain effect: `mask_generator.py` → `dataset.py` → `centroid.py` → `evaluate.py`.

### 5. EvalParams Dataclass
Create shared `EvalParams` dataclass in `mat_loader/eval_params.py`. Load all relevant `evalParam.mat` fields once, make available to both methods and Validierung. Prevents duplicated field extraction logic.

### 6. Dynamic TIF_DIR
Replace hardcoded `TIF_DIR` with file-dialog selection + `paths.py` helper functions (see Key Configuration section). All entry points should support this pattern.

### 7. Robustness Testing
No synthetic data needed. Test across different real recordings (varying preload → camera position shift, varying clearance, different days → illumination changes). The method must handle these variations. Use the recording naming convention to systematically select test cases.

---

## Hardware & Platform

| | Setup | Notes |
|---|---|---|
| **Development + Training** | Windows PC, PyCharm, RTX 3060 (12 GB) | All data files managed here, batch_size=4–8 |
| **Remote access** | Mac laptop → Windows via remote | Flexible working, data stays on Windows |
| **Backup** | Uni-PC Linux with Jupyter | If more GPU power needed |

**Data location on Windows:**
- Raw images: `D:/Masterthesis/Ausgewertete_Bilder/<aufnahme>/`
- Output Yang: `D:/Masterthesis/Output_Data/Yang_Algorithmus/`
- Output Ouellet: `D:/Masterthesis/Output_Data/Ouellet_Algorithmus/`

---

## Open TODOs

- [x] **RGB migration:** `config.py`, `dataset.py`, `model.py` aligned to 3-channel RGB.
- [ ] **Inference pipeline:** Evolve `mittelpunkt_csv.py` into general inference script for arbitrary recordings (see Pending Changes §2).
- [ ] **pixel_to_mm:** Integrate `UmrechenfaktorPx2mm` from evalParam into evaluation scripts.
- [ ] **Outer ring detection:** Add to both methods (see Pending Changes §1).
- [ ] **EvalParams dataclass:** Centralize evalParam.mat field access (see Pending Changes §5).
- [ ] **Dynamic TIF_DIR:** File-dialog + `paths.py` functions (see Pending Changes §6).
- [ ] **Validierung scripts:** Move to root `Validierung/` folder, update imports accordingly.
- [ ] **Recording name `001` suffix:** Clarify meaning with Christiane.
- [ ] **`mat_to_csv.py` in `mat_loader/`:** Remove once inference pipeline (§2) is implemented — it is superseded.
- [ ] **APMT-SAM-UNet (Phase 7):** Mean-Teacher + domain adaptation. Only after baseline validated.
- [ ] **`by_config=True`** in `test_dataset.py`: not in actual `split_dataset` signature — verify or remove.
- [ ] **`check_point_path` resume logic** in `run.py`: clarify if always active or only on explicit request.