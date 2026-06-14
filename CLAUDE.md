# CLAUDE.md – Masterthesis almahalli_thesis

## Project Overview

**Topic:** Optimization of an image-based recognition and evaluation method using computer vision for analyzing and detecting the cage dynamics of angular contact ball bearings in motor spindles.  

Two replacement algorithms for the Holland algorithm (MATLAB, ~3h/3000 images, ~0.5 - 2px accuracy):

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
- [ ] **Outer ring detection – Yang** – Two segmentation masks in one image (inner cage + outer ring channel)
- [ ] **`by_config=True`** in `test_dataset.py` – Verify or remove; not in actual `split_dataset` signature
- [ ] **Interpretierbarkeit & Diagnostik – Yang** – Siehe `YANG-ANALYSE.md` für Tasks D-1 bis D-5 (Yang SAM-UNet Diagnostik-Pipeline).

**Not yet:** Phase 7 (domain adaptation), Kontaktstelle derivation.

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
│   ├── mittelpunkt_csv.py          # General inference: any recording → CSV (filename, x, y)
│   ├── test_dataset.py             # Unit tests: dataset pipeline
│   ├── test_model.py               # Unit tests: SAM-UNet shapes + gradients
│   └── checkpoints/                # best_model.pt, checkpoint_epoch_N.pt
│
├── Ouellet_Algorithmus/
│   ├── run.py                      # Interactive entry point (GUI, 4 steps)
│   ├── preprocessing.py            # TIF → NPZ (ROI crop, one-time)
│   ├── batch_pipeline.py           # NPZ → CSV (parallel fit; adds bbox offset → original coords)
│   ├── test.py                     # Single-image test + visualize (I/O only)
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
## roi_cache.json File Structure

Einziges Persistenz-Medium für alle ROI- und Außenring-Parameter des Ouellet-Algorithmus. Wird von `roi_selector.py` geschrieben und liegt im Aufnahme-Ausgabeverzeichnis als `{folder.name}_roi_cache.json`. **Wichtig:** Geladen per `glob("*_roi_cache.json")`, nicht per exaktem Namen (siehe Design-Entscheidung #14).

### Schlüssel-Übersicht

| Key | Geschrieben von | Gelesen von | Inhalt |
|-----|----------------|-------------|--------|
| `outer_ring_roi` | `roi_selector.py` (GUI Schritt 1) | `visualisierung_komplett.py` | ROI-Definition Außenring (Konturpunkte + Ellipsen-Fit + Offsets) |
| `bearing_cage_roi` | `roi_selector.py` (GUI Schritt 2) | `preprocessing.py` → `meta.json` → `batch_pipeline.py` | ROI-Definition Käfig |
| `outer_ring_result` | `roi_selector.py` (nach Detektor-Fit auf Frame 1) | `visualisierung_komplett.py`, `validierung_holland_ouellet.py` | Detektor-Ergebnis Außenring in Originalkoordinaten |

### Feldformate

**`ellipse_fit`** — Liste mit exakt 5 Elementen (Reihenfolge ist fix, kein Dict):

| Index | Feld | Einheit | Bedeutung |
|-------|------|---------|-----------|
| `[0]` | `cx` | px | Ellipsenzentrum X (Originalkoordinaten) |
| `[1]` | `cy` | px | Ellipsenzentrum Y (Originalkoordinaten) |
| `[2]` | `a`  | px | Große Halbachse |
| `[3]` | `b`  | px | Kleine Halbachse |
| `[4]` | `angle` | Grad | Rotationswinkel |

**`offset_outer` / `offset_inner`** — Pixel-Abstand der Maske nach außen bzw. innen zur Ellipse.

**`points`** — Liste von `[x, y]`-Paaren (Originalkoordinaten), manuelle Konturpunkte aus der GUI.

**`outer_ring_result`** — flaches Dict mit denselben geometrischen Feldern wie `ellipse_fit`, aber als benannte Keys (`x`, `y`, `a`, `b`, `angle_deg`). Enthält den Ouellet-Fit-Output für den Außenring des ersten Frames.

> **Außenring wird nie in die Ergebnis-CSV geschrieben.** `batch_pipeline.py` erhält den Käfig-Teil über `meta.json` (kopiert aus `bearing_cage_roi`), nicht direkt aus dem Cache.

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
                                         ├── outer_ring_roi   (GUI Schritt 1)
                                         ├── bearing_cage_roi (GUI Schritt 2)
                                         └── outer_ring_result (Ouellet-Fit frame 1)

TIF images + roi_cache.json[bearing_cage_roi]  →  preprocessing.py
    ↓ writes
Output_<name>/preprocessed/*.npz  +  meta.json  +  coarse_mask.npy

*.npz  →  batch_pipeline.py  (uses Detector + ROI/roi_auto)
    ↓ writes
<name>_ergebnisse.csv  (Käfig: x_center, y_center, a, b, angle_deg, ...)

roi_cache.json[outer_ring_result] + *.npz + *_ergebnisse.csv
    →  Visualisierung/visualisierung_komplett.py
    →  Validierung/validierung_holland_ouellet.py
2-method comparison plots (.svg)
```

---

## Shared Dependencies

Both methods share these modules — changes here affect everything:

| Module | Used by |
|--------|---------|
| `paths.py` | Yang: `dataset.py`, `mask_generator.py`, `run.py`, `visualisierung.py`, `mittelpunkt_csv.py`; Ouellet: `run.py` |
| `mat_loader/eval_params.py` | `mask_generator.py`, both Validierung scripts |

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

# Single-image test: Käfig + Außenring (TIF + roi_cache.json per Dialog)
python Ouellet_Algorithmus/test.py

# 2-method validation
python Validierung/validierung_holland_ouellet.py
```

---

## Design Decisions (Non-negotiable)

### Cross-cutting (both methods)

1. **`paths.py` is the single source of truth for all paths.** Every module imports from `paths.py`. Never hardcode paths elsewhere.

2. **Validate methods as-is first.** Do not modify Yang or Ouellet algorithms before confirming they work on our data. The centroid (Mittelpunkt) is the primary output — if that works, other parameters can follow.

### Yang_Algorithmus specific

3. **Masks generated once from Holland.** `mask_generator.py` creates binary ring masks from `evalParam.mat`. Masks are not regenerated per experiment.

4. **Train/val/test split: 75/15/10%, seed=42, at image level.**

5. **Augmentation only on training data.** Two separate Dataset objects: `augment=True` for train, `augment=False` for val/test. This is structural, not just a flag.

6. **Loss = BCE (pos_weight=6.25) + Dice** on cage channel (channel 1 of 2-channel output).

7. **Centroid extraction: outer contour → algebraic least-squares circle fit (SVD).** Currently circle fit — ellipse fit migration is a future step, not current priority.

8. **`run.py` as entry point** with `if __name__ == '__main__':` guard for Windows multiprocessing compatibility. The `__main__` block always passes `--resume str(CHECK_POINT_PATH)` → training continues from the last best checkpoint when run interactively. Pass `--resume` explicitly via CLI to control this; omit it to start from scratch.

### Ouellet_Algorithmus specific

9. **One-time preprocessing** crops TIF to ROI bounding box → `.npz` for speed.

10. **Coarse ring mask computed once; fine mask (Otsu + 2× dilation) recomputed per image.**

11. **Coordinate origin: detector works in crop-coordinates.** `batch_pipeline.py` adds bbox offset back to original-image coordinates before CSV output.

12. **Dual conic formulation** (gradient lines, not edge points), following Ouellet & Hébert (2007).

13. **`roi_cache.json` ist das einzige Persistenz-Medium für Außenring-Parameter.** Drei Keys: `outer_ring_roi` (GUI-Input Außenring), `bearing_cage_roi` (GUI-Input Käfig), `outer_ring_result` (Detektor-Output, Originalkoordinaten). `meta.json` in `preprocessed/` enthält nur den Käfig-Teil (als `roi_data`), damit `batch_pipeline.py` unverändert bleibt. Außenring wird nie in die CSV geschrieben.

14. **Visualisierung lädt Außenring per glob `*_roi_cache.json`**, nicht per `{out_dir.name}_roi_cache.json`. Grund: `get_output_dir('ouellet', ...)` erzeugt `Output_{name}/` als Ordnername, aber `ROIManager.cache_path` nutzt `{folder.name}_roi_cache.json` (ohne `Output_`-Prefix) → Namen stimmen nicht überein.

15. **`show_roi_steps(img_bgr, roi_data)` ist Single Source of Truth für ROI-Visualisierung.** Preprocessing vollständig intern; `test.py` ist reines I/O-Skript. `compute_auto_mask` wird pro Region genau einmal aufgerufen.

### Validierung

16. **Einheitenwahl: RadioButtons, kein Text-Input.** Beide Validierungsskripte bieten "Pixel [px]" / "Millimeter [mm]". Faktor kommt aus `mat_data.pixel_to_mm` (`UmrechenfaktorPx2mm` direkt aus der `.mat`). Kein manuelles Eintippen.

17. **`frame_nr` (signed int) ist primärer Join-Key in allen CSVs.** Alle Pipelines extrahieren `frame_nr` per Regex (`re.search(r'(-?\d+)', filename)`) aus dem Dateinamen und schreiben ihn als zweite Spalte (nach `filename`). `filename` bleibt als Sekundärspalte. Alle Validierungsskripte joinen ausschließlich per `frame_nr`. Holland-Positionsindex (`h_pos`, 0-basiert in Validierung) ist explizit von `frame_nr` getrennt. ✅ Implementiert 08.06.2026.

18. **`EvalParams.from_mat()` liefert ausschließlich NaN/Inf-freie per-Frame-Daten.** `_filter_invalid_frames()` läuft intern in `from_mat()` auf allen zehn Zhou-Ellipsen-Feldern (`cx_outer`, `cy_outer`, `a_outer`, `b_outer`, `alpha_outer`, `cx_inner`, `cy_inner`, `a_inner`, `b_inner`, `alpha_inner`). Downstream-Code (Validierungsskripte) darf **keine eigenen NaN/Inf-Checks** auf den per-Frame-Arrays durchführen — die gefilterten Arrays sind der Vertrag. `valid_frame_indices` (dtype `intp`, 0-basiert) ist das kanonische Mapping von gefiltertem Array-Index → Original-Array-Position. **Ausnahme:** `LazyEdgeMasks` (`outer_cage_edge`, `inner_cage_edge`) wird **nicht** gefiltert; Zugriff immer über `valid_frame_indices[filtered_pos]` als Original-Index. ✅ Aktualisiert 09.06.2026 (Newton → Zhou).

19. **`CageEllipse` ist die kanonische Käfig-Geometrie in `EvalParams`.** Felder: `x_center, y_center, a, b, alpha` (alle `np.ndarray`, N_frames, float64). `cage_outer` ist Pflichtfeld (`from_mat()` wirft `KeyError` wenn fehlend); `cage_inner` ist optional. `alpha` wird **immer in rad** gespeichert (native MATLAB-Einheit) — Konvertierung nach Grad **nur** beim Zeichnen: `np.degrees(alpha)` für `cv2.ellipse` und `matplotlib.patches.Ellipse`. Newton-Felder (`outer_x_center`, `outer_radius` etc.) existieren nicht mehr. ✅ Implementiert 09.06.2026.

20. **metadata.csv-Schema (Yang `mask_generator.py`):** Spalten: `filename, frame_nr, cx_inner, cy_inner, a_inner, b_inner, alpha_inner, cx_outer, cy_outer, a_outer, b_outer, alpha_outer, flag, problem`. `alpha_*` in **rad**. Kein `r_inner`/`r_outer`. Ringmaske mit zwei `cv2.ellipse`-Aufrufen (äußere Ellipse weiß gefüllt, innere schwarz ausgestanzt). `dataset.py` liest nur `cx_inner, cy_inner, cx_outer, cy_outer` für den Mittelpunkt — unverändert. ✅ Implementiert 09.06.2026.

21. **`validierung_holland_ouellet.py`: Nur Mittelpunkt-Vergleich.** Kein RMSE, keine `a/b/alpha`-Vergleiche. Zwei Ausgabe-Plots: `_center_distance.svg` (euklidischer Abstand Zeitverlauf + Histogramm) und `_overlay.svg` (4 gleichmäßig verteilte Frames, 2×2-Grid, Holland-Zhou-Ellipse + implementierte Ellipse). Funktionen `compute_rmse`, `plot_rmse`, `ellipse_point_distances`, `circle_point_distances` entfernt. ✅ Implementiert 09.06.2026.

22. **`Path(__file__).parent` für interne Modul-Pfade in Yang-Dataclass-Defaults.** `TrainConfig.checkpoint_dir` und `TrainConfig.log_dir` (in `training.py`) sowie `TrainConfig.checkpoint_dir` (in `config.py`) verwenden `Path(__file__).parent / 'checkpoints'` bzw. `'runs'`. Nie `Path('./')` verwenden — das löst zum Laufzeit-CWD auf (bei Start aus Projektwurzel: `almahalli_thesis/checkpoints/` statt `Yang_Algorithmus/checkpoints/`). ✅ Implementiert 11.06.2026.

23. **`visualisierung_komplett.py`: Holland-Ellipsen-Overlay via Auto-Mat-Detect.** Mat wird automatisch aus `<tif_dir>/Evaluation/Data/*.mat` geladen (kein dritter Dialog). `build_holland_lookup` sortiert TIF-Dateien nach `frame_nr` → Holland-Array-Index-Mapping; liefert `dict[frame_nr → {'outer': (cx,cy,a,b,ang_deg), 'inner': tuple|None}]` (nur Frames aus `valid_frame_indices`). Video wird auf Holland-valide Frames gefiltert. `C_HOLLAND = (0,0,255)` (rot BGR) für `cage_outer` + `cage_inner`; Ouellet-Ellipse bleibt orange (`C_CAGE`). `cage_inner` ist `None` wenn nicht in mat vorhanden. ✅ Implementiert 15.06.2026.

---

## Do NOT

- **Do not bypass `paths.py`.** No hardcoded paths anywhere else.
- **Do not augment val/test data.**
- **Do not modify Holland ground truth.**
- **Do not split metadata into multiple CSVs.**
- **Do not implement Phase 7** (domain adaptation) before baseline validation.
- **Do not modify Yang/Ouellet algorithms** before as-is validation.
- **Do not import `mat_loader.py` directly.** Use `EvalParams.from_mat()` from `eval_params.py`.

---

## Session End

When asked to archive (trigger: "ARCHIVE SESSION"):
1. Capture new work: add any TODOs or discoveries from this session
   as `- [ ]` entries in Open TODOs before archiving anything.
2. For each finished task: check if the detail block contains a durable rule
   or convention → if yes, promote it to "Design Decisions" first.
3. Before promoting: check for conflicts with existing Design Decisions.
   If a conflict exists, ask explicitly which version applies before writing.
4. Mark finished TODOs: `- [x] **Name** ✅ Erledigt (DD.MM.YYYY) – one-liner`
5. Tag detail blocks: append `— ERLEDIGT DD.MM.YYYY` to their `###` heading.
6. Run: `python claude_tools/archive_session.py`
7. Integrity check: scan CLAUDE.md for ### blocks without a matching [ ] TODO
   → flag any orphaned blocks for manual review.
8. Report: new TODOs added, rules promoted (incl. conflicts resolved), tasks archived.

Do NOT run without explicit instruction.

---