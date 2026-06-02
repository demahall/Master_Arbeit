# CLAUDE.md – Masterthesis almahalli_thesis

## Project Overview

**Topic:** Optimization of an image-based recognition and evaluation method using computer vision for analyzing and detecting the cage dynamics of angular contact ball bearings in motor spindles.  

Two replacement algorithms for the Holland algorithm (MATLAB, ~6h/3000 images, ~0.5 - 2px accuracy):

This thesis develops faster alternatives that match or exceed Holland's accuracy. Two replacement algorithms are implemented and validated against Holland as ground-truth:

1. **Yang_Algorithmus** – Deep-learning segmentation (SAM-UNet) based on Yang et al. (2026).  
   Flow: `.tif` RGB images → binary ring mask (from Holland) → U-Net training → segmentation → circle fit → centroid [px].

2. **Ouellet_Algorithmus** – Classical CV ellipse detector based on Ouellet & Hébert (2007).  
   Flow: `.tif` RGB images → ROI definition → preprocessing → gradient lines → dual conic fit → ellipse parameters (x, y, a, b, θ) [px].

**Holland = Ground Truth.** Output stored in `evalParam.mat`. Never modify.

---

## Current Phase

Validate both methods as-is on real bearing images. Do not modify algorithms before confirming they work.

**Open TODOs (priority order):**
- [ ] **Outer ring detection** – Add ROI selector to both methods; for Yang algorithmus should have two segmentation mask in one image
- [ ] **pixel_to_mm** – Integrate `UmrechenfaktorPx2mm` from EvalParams into evaluation scripts
- [ ] **`by_config=True`** in `test_dataset.py` – Verify or remove; not in actual `split_dataset` signature
- [ ] **`check_point_path` resume logic** in `run.py` – Clarify: always active or only explicit?

**Not yet:** CircleFit → EllipseFit, Phase 7 (domain adaptation), Kontaktstelle derivation.

---

### Filename-Kollision in Ouellet CSV Output – ⏸ PENDING

**Status:** Pausiert – offene Frage: In welcher Reihenfolge wertet Holland die Bilder aus? Die Antwort bestimmt, wie `filename` korrekt auf den Holland-Array-Index gemappt wird. Sobald Information von Christiane vorliegt, weitermachen.

**Problem:** Aufnahmen enthalten zwei TIF-Namenskonventionen: `Y Camera-000001.tif` (mit Bindestrich) und `Y Camera000000.tif` (ohne Bindestrich). `batch_pipeline.py` extrahiert `frame_number` aus dem Zahlenteil des Dateinamens. Dadurch entstehen doppelte `frame_number`-Einträge in der CSV für verschiedene Bilder. Downstream-Scripts (validierung_drei_methoden.py, validierung_holland_ouellet.py, Visualisierung, usw) joinen auf `frame_number` und erhalten eine Series statt Skalar → TypeError.

**Lösung:** `filename` (Stem der .tif-Datei, ohne Extension) wird primärer Schlüssel in allen CSVs. `frame_number` bleibt als sekundäre Spalte, wird aber nicht für Joins/Lookups verwendet.

**Scope:**
1. ~~`batch_pipeline.py`: Spalte `filename` als ersten Key einfügen.~~ ✅ Erledigt
2. ~~`validierung_drei_methoden.py`: Joins/Lookups auf `filename` umgestellt.~~ ✅ Erledigt – Holland-Index wird per `re.search(r'(\d+)', filename)` abgeleitet; korrektheit hängt von Holland-Reihenfolge ab → nach Klärung verifizieren.
3. `validierung_holland_ouellet.py`: Joins/Lookups von `frame_number` auf `filename` umstellen.
4. Visualisierung Ordner im Ouellet_Algorithmus Folder prüfen: falls `frame_number` als Index verwendet → auf `filename` umstellen.
5. Holland-Referenzdaten: Klären ob `xCenter[i]` zu Bild Nr. `i` oder zu `filename` mit Nummer `i+1` gehört → **blockiert alles weitere**.
6. `mask_generator.py`: Joins/Lookup prüfen und auf `filename` umstellen.
7. `dataset.py`: Joins/Lookup bei mat-, csv-, tif-Dateien auf gleichem Frame prüfen.

**Constraint:** Die Änderung darf keine bestehende CSV-Struktur brechen – `frame_number` Spalte bleibt erhalten, nur der Join-Key ändert sich.

---

### mat_loader.py → eval_params.py Konsolidierung ✅ Erledigt

**Ziel:** `eval_params.py` (mit `EvalParams.from_mat()`) ist die einzige öffentliche Schnittstelle zu `.mat`-Dateien. Kein Script darf `mat_loader.py` direkt importieren.

**Ergebnis:**
- ~~`mask_generator.py`~~ ✅ – nutzt jetzt `EvalParams.from_mat()` / `.close()`
- ~~`validierung_drei_methoden.py`~~ ✅ – nutzt jetzt `EvalParams.from_mat()`, `explore_mat` aus `eval_params`
- ~~`validierung_holland_ouellet.py`~~ ✅ – nutzt jetzt `EvalParams.from_mat()`, `.outer_x_center`, `.outer_cage_edge` usw.

**Was geändert wurde:**
- `EvalParams` um per-Frame-Arrays erweitert: `outer_x_center`, `outer_y_center`, `outer_radius`, `inner_x_center/y_center/radius`
- `LazyEdgeMasks`-Klasse und `explore_mat`-Funktion in `eval_params.py` integriert
- `EvalParams.from_mat()` hält HDF5-Datei offen (für LazyEdgeMasks); `close()` / Context-Manager zum Schließen
- `mat_loader.mat_loader` wird von keinem Skript mehr direkt importiert

**Design Decision:** `mat_loader/eval_params.py` = einzige öffentliche Schnittstelle. `mat_loader/mat_loader.py` = nicht mehr direkt importiert (kann entfernt werden sobald keine Altlasten mehr vorhanden).

---

## Directory Structure

```
almahalli_thesis/
├── paths.py                        # Central path config – ALL modules import this
├── mat_loader/
│   ├── mat_loader.py               # HDF5/MATLAB .mat reader (shared)
│   └── eval_params.py              # EvalParams + BearingInfo dataclasses
│
├── Yang_Algorithmus/
│   ├── config.py                   # DataConfig, TrainConfig, EvalConfig
│   ├── mask_generator.py           # Phase 0: Holland .mat → binary ring masks + metadata.csv
│   ├── dataset.py                  # Phase 1: CageBearingDataset + split + DataLoader
│   ├── model.py                    # Phase 2: SAM-UNet (ConvBlock, SAM, SAMUNet)
│   ├── training.py                 # Phase 3: SGD + cosine LR + BCE+Dice loss
│   ├── evaluate.py                 # Phase 4: Acc/Prec/Recall/F1/IoU + centroid deviation
│   ├── centroid.py                 # Phase 5: Mask → circle contour → least-squares centroid
│   ├── run.py                      # Entry point (Windows-compatible, __main__ guard)
│   ├── visualisierung.py           # Checkpoint → prediction vs GT
│   ├── mittelpunkt_csv.py          # General inference: any recording → CSV (image_id, x, y)
│   ├── test_dataset.py             # Unit tests: dataset pipeline
│   ├── test_model.py               # Unit tests: SAM-UNet shapes + gradients
│   └── checkpoints/                # best_model.pt, checkpoint_epoch_N.pt
│
├── Ouellet_Algorithmus/
│   ├── run.py                      # Interactive entry point (GUI, 4 steps)
│   ├── preprocessing.py            # TIF → NPZ (ROI crop, one-time)
│   ├── batch_pipeline.py           # NPZ → CSV (parallel fit; adds bbox offset → original coords)
│   ├── test.py                     # Single-image test + visualize
│   ├── ROI/
│   │   ├── roi_selector.py         # OpenCV ROI GUI → roi_cache.json; ROIManager
│   │   └── roi_auto.py             # create_ring_mask, bounding_box, compute_auto_mask
│   ├── Detector/
│   │   ├── detector.py             # OuelletEllipseDetector: gradient→fit→result
│   │   ├── gradient.py             # Gaussian-derivative gradient lines + weights (Eq. 8–9)
│   │   ├── dual_conic_fit.py       # Weighted dual conic fit (Eq. 7)
│   │   └── ellipse_params.py       # EllipseResult + covariance (Eq. 3, 10–11)
│   └── Visualisierung/
│       ├── visualisierung_komplett.py  # OpenCV video: NPZ + ellipse overlay
│       └── visualisierung_test.py      # Matplotlib: gradient, residuals, ROI steps
│
└── Validierung/
    ├── validierung_holland_ouellet.py  # 2-method: Holland vs Ouellet
    └── validierung_drei_methoden.py    # 3-method: Holland vs Ouellet vs Yang
```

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

### Central Dataclass
`mat_loader/eval_params.py` provides `EvalParams` and `BearingInfo` dataclasses. Load with `EvalParams.from_mat(mat_path)`. Both methods should import from here instead of extracting fields manually.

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

| Variable | Value |
|----------|-------|
| `BASE_TIF_DIR` | `D:/Masterthesis/Ausgewertete_Bilder` |
| `MASK_DIR` | `D:/Masterthesis/Output_Data/Yang_Algorithmus` |
| `CHECK_POINT_PATH` | `Yang_Algorithmus/checkpoints/best_model.pt` |
| `OUELLET_DIR` | `D:/Masterthesis/Output_Data/Ouellet_Algorithmus` |

Dynamic path helpers (already implemented):
```python
get_recording_dir(aufnahme: str) -> Path   # BASE_TIF_DIR / aufnahme
get_output_dir(method: str, aufnahme: str) -> Path  # OUTPUT_DIR / method / aufnahme
```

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


# 2-method validation
python Validierung/validierung_holland_ouellet.py
```

---

## Design Decisions (Non-negotiable)

### Cross-cutting (both methods)

1. **Holland = Ground Truth.** Holland's output (inner + outer cage edge, each with ellipse parameters x, y, a, b, θ) is used directly. No pixel refinement or correction. Holland uses the Zhou Operator's ellipse fit, stored in `evalParam.mat`.

2. **Images are RGB.** Input: 1024×1024 `.tif`, 3-channel RGB. Yang resizes to 512×512 for the network.  
   `config.py` (`n_channels=3`), `dataset.py`, and `model.py` are consistent RGB (3-channel).

3. **Fase (chamfer) ** The cage outer diameter has a Fase. It is NOT evaluated — only the well-contrasted region of cage and outer ring is processed. The Fase offset is added mathematically after evaluation, assuming constant Fase thickness that does not deform during operation (confirmed by Christiane).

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

- **Do not bypass `paths.py`.** No hardcoded paths anywhere else.
- **Do not augment val/test data.**
- **Do not modify Holland ground truth.**
- **Do not split metadata into multiple CSVs.**
- **Do not implement Phase 7** (domain adaptation) before baseline validation.
- **Do not evaluate the Fase region.**
- **Do not modify Yang/Ouellet algorithms** before as-is validation.

---
