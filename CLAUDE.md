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
- [ ] **Interpretierbarkeit & Diagnostik – Yang** – Siehe `YANG-ANALYSE.md` für Tasks D-1 bis D-5 (Yang SAM-UNet Diagnostik-Pipeline). ✅ D-1 Fehlerkarte erledigt (01.07.2026) – `diagnostics/error_map.py`.
- [ ] **B0 – Housekeeping** – DD-Revisionen einpflegen; SOURCE_RECORDING + TARGET_RECORDINGS in paths.py; alte checkpoints/ + runs/ LÖSCHEN; config.py: split_seed/init_seed entkoppeln, pos_weight=1.0, experiment_name-Pfad (selbst prüfen/ändern)
- [ ] **B1 – confirm_crop() auf allen 7 Aufnahmen** – Crop pro Aufnahme visuell bestätigen (Prüfstand-Umbau → Mittelpunkt verschoben); wo Default danebenliegt → Override in crop_config.json
- [ ] **B2 – Masken für alle 7** – mask_generator.py (Dialog, pro Aufnahme einzeln) → Ellipsen-Ringmasken + metadata.csv; nur Aufnahmen mit Zhou-Params
- [ ] **B3 – Supervised-Baseline, 3× from scratch auf Source** – run.py manuell, nur GMNL_127N_6-5k_noAir, alle validen Frames, fixer Split/variable Init, --resume weglassen, pro Lauf eigener experiments/-Ordner
- [ ] **B4 – Verdeckte Cross-Domain-Eval-Harness (APMT-kompatibel)** – trainiertes Modell (NICHT Teacher) → je Target; Masken-Metrik im 512-Crop, Centroid 512→1024→mm; Holland-Match nur saubere Frames; eval_frame_set-Parameter
- [ ] **B5 – Aggregation für Bewertungsmatrix** – 3 Läufe × (1 In-Domain + 6 Cross-Domain) → avg/min/max/range über Läufe; px UND mm; L→S-Transfer getrennt ausweisen
- [ ] **DEFERRED (bis Christiane)** – APMT-Code + APMT-Decisions NICHT vor validiertem Baseline (CLAUDE.md „Do NOT: Phase 7")

**Ausstehend:** Kontaktstelle-Ableitung (nicht im Scope der aktuellen Validierungsphase).

---

## Beschreibung ToDos T1-T8

### B0 – Housekeeping & Konfiguration

**Problem:** Vor dem Retrain müssen die stale DDs korrigiert, die Aufnahme-Listen
zentralisiert und die confounded Alt-Checkpoints entfernt sein — sonst greift der
--resume-Trap (DD#7) oder es wird mit pos_weight=6.25 trainiert.

**Task:**
- DD-Revisionen (Teil 0) in CLAUDE.md „Design Decisions" einpflegen.
- paths.py: zwei kanonische Listen (DD#1-konform, SSOT):
    SOURCE_RECORDING  = "GMNL_127N_6-5k_noAir"
    TARGET_RECORDINGS = ["GMNS_6_5k_127N_noAir_norattle",  # kontrollierter L→S
                         "GMNL_127N_6-5k_Air", "GMNS_6_5k_127N_withAir_tickle",
                         "GMNS_6_5k_221_noAir", "GMNS_6_5k_221_withAir",
                         "GMNL_127N_7-5k_Air"]
- Alte Yang_Algorithmus/checkpoints/ + runs/ LÖSCHEN (confounded, DD#8-Retrain).
- config.py (selbst prüfen/ändern): split_seed(=42) von init_seed trennen;
  pos_weight=1.0; experiment_name → experiments/<arch>_<methode>/run<k>_seed<s>/.

**Affected files:** CLAUDE.md, paths.py, config.py, Yang_Algorithmus/checkpoints/, runs/

**Test:** paths-Listen importierbar; alte Checkpoints weg; config liefert getrennte
Seeds; checkpoint_dir zeigt in experiments/-Struktur.


### B1 – confirm_crop() auf allen 7 Aufnahmen

**Problem:** Prüfstand wird bei anderer Vorspannung umgebaut (Notiz 28.05 #14) →
Lagermittelpunkt liegt NICHT bei allen 7 Aufnahmen an derselben Pixelposition.
Ein globaler zentrierter 920×920-Default-Crop trifft evtl. nicht alle. Falscher
Crop verfälscht Training (Source) UND Inferenz (Targets).

**Task:**
- confirm_crop() (T8c) pro Aufnahme: Original-Frame mit Crop-Box + gecropptes
  Ergebnis nebeneinander, visuell bestätigen (Ring vollständig im Crop).
- Wo Default danebenliegt → Per-Recording-Override in crop_config.json (T8d).
- Crop quadratisch halten (920×920) → isotroper Scale (920/512) in x und y.
  Falls ein Override nicht-quadratisch nötig wird → Back-Transform muss scale_x
  und scale_y getrennt anwenden (Konsistenzcheck in B4).

**Affected files:** crop_selector.py (confirm_crop), crop_config.json

**Test:** Für alle 7 zeigt der Confirm-Schritt den Ring vollständig; crop_config.json
enthält Default + nötige Overrides; Overrides sind (bevorzugt) quadratisch.


### B2 – Masken für alle 7 Aufnahmen generieren

**Problem:** Cross-Domain-Eval braucht Holland-Ellipsenmasken + metadata.csv für
Source und alle 6 Targets. Nur Aufnahmen mit Zhou-Ellipsenparametern („Ja") sind
verwendbar; 239N (nur Kreisparameter, abgelaufen) und „No eval"-Ordner sind Tier 2
(deferred, qualitativ).

**Task:**
- mask_generator.py Dialog-basiert PRO AUFNAHME einzeln (DD#23 bleibt — Dialog
  verhindert, dass Aufnahmen ohne .mat/Zhou-Params in den Batch geraten).
- Ellipsen-Ringmasken (DD#18: zwei cv2.ellipse, alpha in rad), kein Kreis.

**Affected files:** mask_generator.py, MASK_DIR/<aufnahme>/

**Test:** metadata.csv je Aufnahme; Maskenanzahl == valide Frames (n_frames_raw −
Exklusionen); 3 Frames je Aufnahme visuell (Ring auf Käfigkante).


### B3 – Supervised-Baseline, 3× from scratch auf Source

**Problem:** Baseline trainiert AUSSCHLIESSLICH auf der Source (eine Domäne), alle
validen Frames, fixer Split / variable Init. --resume per Default (DD#7 alt) würde
sonst stillschweigend fortsetzen und die Lauf-Unabhängigkeit brechen.

**Task:**
- run.py manuell auf SOURCE_RECORDING; verifizieren, dass NUR diese Aufnahme
  geladen wird (kein Multi-Recording-Pool → sonst leaken Targets ins Training).
- --resume EXPLIZIT weglassen beim Erststart jedes Laufs → Epoch 0.
- 3 Läufe, split_seed=42 fix, init_seed=1/2/3; Ausgabe je Lauf in
  experiments/sam_unet_supervised/run<k>_seed<init>/{checkpoints,runs}/.
- Bei Early-Stopping/Unterbrechung: --resume NUR auf denselben Lauf-Ordner.

**Affected files:** run.py, training.py, config.py, dataset.py

**Test:** 3 Lauf-Ordner mit best_model.pt; Log zeigt Epoch-0-Start (kein globaler
resume); geladene Frames == valide Source-Frames; Testsplit-frame_nr identisch über
alle 3 Läufe (fixer split_seed verifiziert).


### B4 – Verdeckte Cross-Domain-Eval-Harness (APMT-kompatibel)

**Problem:** K1 (Source-Testsplit) und K3 (6 Targets) brauchen: trainiertes Modell
→ Inferenz → Vergleich gegen verdecktes Holland. APMT-kompatibel via
eval_frame_set-Parameter. Zwei Koordinatenräume (Maske 512-Crop, Centroid 1024/mm)
dürfen nicht vermischt werden.

**Task:**
- mittelpunkt_csv.py manuell je Aufnahme: TRAINIERTES Modell (NICHT Teacher).
- eval_frame_set-Parameter: Source = 10%-Testsplit-frame_nr; Target = alle validen
  frame_nr.
- Holland-Match per frame_nr (DD#15) in BEIDEN Fällen; nur saubere Holland-Frames
  (Invalid/Mask ausgeschlossen) → Yang-Centroid an dieselben sauberen Frames joinen.
- Masken-Metriken (Acc/Prec/Recall/F1/IoU) NATIV im 512-Crop (Pred-512 vs.
  gecroppte+resizte GT-512).
- Centroid: im 512-Crop berechnen → Koordinate nach 1024 transformieren
  (Scale + Crop-Offset, T8b; scale_x/scale_y getrennt falls nicht-quadratisch)
  → mm via aufnahme-EIGENEM UmrechenfaktorPx2mm aus DER Aufnahme-.mat (DD#14).
- Ausgabe px UND mm.

**Affected files:** mittelpunkt_csv.py, evaluate.py, Validierung/validierung_drei_methoden.py

**Test:** 6 Target-Evals + 1 Source-In-Domain; frame_nr-Join ohne Positionsfehler;
Masken-Metrik in 512, Centroid-Abweichung in 1024 UND mm; jede Aufnahme nutzt ihren
eigenen mm-Faktor (nicht den Source-Faktor); Round-Trip eines Testpunkts 512→1024
exakt.

### B5 – Aggregation für Bewertungsmatrix

**Problem:** K1/K2/K3 über die 3 Läufe aggregieren und als Tabelle für
Bewertungsmatrix + Ouellet-Vergleich vorlegen. Kontrollierter L→S-Transfer getrennt.

**Task:**
- Je Aufnahme: die 6 Metriken über Frames gemittelt (ein Wert je Lauf).
- Über die 3 Läufe: avg / min / max / min-max-Range je (Aufnahme, Metrik)
  → Reproduzierbarkeit (Frame-Level-Verteilung liegt bereits in
  validierung_drei_methoden.py).
- Tabelle: Source-In-Domain (K1-Ceiling) getrennt von 6 Targets (K3); L→S-Zwilling
  (127N/6.5k/noAir) markiert, andere 5 als confoundiert gekennzeichnet.
- Centroid-Abweichung in px UND mm; K2 (Laufzeit) je Aufnahme mitloggen.

**Affected files:** neues Skript (z.B. Validierung/aggregate_yang.py), evaluate.py
(Output-Format vereinheitlichen)

**Test:** Tabelle avg/min/max/range für 7 Aufnahmen × {K1, K3, K2} in px+mm; Werte
konsistent mit Einzelläufen; Source-Zeile als In-Domain getrennt.

---

## Directory Structure

```
almahalli_thesis/
├── paths.py                        # Central path config – ALL modules import this
├── mat_loader/
│   ├── __init__.py                 # Re-exports EvalParams + frame_alignment public API
│   ├── mat_loader.py               # HDF5/MATLAB .mat reader (shared)
│   ├── eval_params.py              # EvalParams + BearingInfo dataclasses
│   └── frame_alignment.py          # build_frame_alignment, build_alignment_from_frame_nrs, get_valid_frames
│
├── Yang_Algorithmus/
│   ├── __init__.py
│   ├── config.py                   # TrainConfig (APMT-erweitert): mode, alpha_ema, source/target_recording, eval_mode
│   ├── run.py                      # Entry point: supervised→pipeline.training / apmt→pipeline.training_apmt
│   ├── checkpoints/                # best_model.pt, checkpoint_epoch_N.pt
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── mask_generator.py       # Phase 0: Holland .mat → binary ring masks + metadata.csv
│   │   ├── dataset.py              # Phase 1: CageBearingDataset + UnlabeledCageDataset + split + DataLoader
│   │   ├── model.py                # Phase 2: SAMUNet (use_sam Flag) + MeanTeacherWrapper (EMA)
│   │   ├── training.py             # Phase 3 (supervised): SGD + cosine LR + BCE+Dice loss
│   │   ├── training_utils.py       # Shared: compute_seg_loss, cosine_lr, Checkpoint-I/O (T-APMT-05)
│   │   ├── training_apmt.py        # Phase 3 (APMT/WSMT): APMTTrainer, Algorithm 1, Augmentation
│   │   ├── evaluate.py             # Phase 4: Acc/Prec/Recall/F1/IoU + centroid deviation
│   │   └── centroid.py             # Phase 5: Mask → circle contour → least-squares centroid
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── crop_selector.py        # CropSelector GUI + CropManager + confirm_crop + load_crop_for_recording
│   │   ├── mittelpunkt_csv.py      # General inference: any recording → CSV; APMT Teacher + supervised compat
│   │   └── visualisierung.py       # Checkpoint → prediction vs GT (APMT + supervised)
│   ├── tests/
│   │   ├── __init__.py
│   │   ├── test_config.py          # Unit tests: TrainConfig APMT-Felder + Validierung
│   │   ├── test_dataset.py         # Unit tests: CageBearingDataset + UnlabeledCageDataset
│   │   ├── test_model.py           # Unit tests: SAMUNet shapes + gradients + MeanTeacherWrapper
│   │   ├── test_training_utils.py  # Unit tests: compute_seg_loss, cosine_lr, Checkpoint-I/O
│   │   ├── test_training_apmt.py   # Unit tests: APMTTrainer Augmentation + Threshold + Loss
│   │   ├── test_run.py             # Unit tests: validate_apmt_preconditions eval_mode-Routing
│   │   └── test_mittelpunkt_csv.py # Unit tests: _load_model_from_checkpoint APMT + supervised
│   └── verification/
│       ├── __init__.py
│       ├── verify_algorithm1.py    # Verifikation Algorithm 1 (16 Checks, synthet. Daten, T-APMT-14)
│       └── verify_dataflow.py      # Verifikation Datenfluss end-to-end (37 Checks, T-APMT-15)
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
| `paths.py` | Yang: `pipeline/dataset.py`, `pipeline/mask_generator.py`, `run.py`, `tools/visualisierung.py`, `tools/mittelpunkt_csv.py`, `tools/crop_selector.py`; Ouellet: `run.py` |
| `mat_loader/eval_params.py` | `pipeline/mask_generator.py`, both Validierung scripts |
| `mat_loader/frame_alignment.py` | `pipeline/mask_generator.py`, `visualisierung_komplett.py`, both Validierung scripts |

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

Alle Befehle aus der **Projektwurzel** (`almahalli_thesis/`) ausführen.

```powershell
# Step 0: Generate masks (GUI – needs evalParam.mat + TIF folder)
python -m Yang_Algorithmus.pipeline.mask_generator

# Step 1–4: Train + evaluate (supervised)
python -m Yang_Algorithmus.run --tif_dir "D:\..." --epochs 600

# Step 1–4: Train + evaluate (APMT)
python -m Yang_Algorithmus.run --mode apmt --source_recording GMNL_127N_6-5k_noAir --target_recording GMNS_6_5k_127N_noAir_norattle --epochs 100

# Export centroids CSV for validation
python -m Yang_Algorithmus.tools.mittelpunkt_csv

# Visualise checkpoint predictions
python -m Yang_Algorithmus.tools.visualisierung

# Run unit tests (requires pytest)
python -m pytest Yang_Algorithmus/tests/

# Run verification scripts (no pytest needed)
python -m Yang_Algorithmus.verification.verify_algorithm1
python -m Yang_Algorithmus.verification.verify_dataflow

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

### Yang_Algorithmus specific

2. **Masks generated once from Holland.** `mask_generator.py` creates binary ring masks from `evalParam.mat`. Masks are not regenerated per experiment.

3. **Train/val/test split: 75/15/10%, seed=42, at image level.** Split bleibt random image-level 75/15/10 mit split_seed=42 (FIX über alle Läufe).
NEU entkoppelt: init_seed variiert pro Lauf (Gewichts-Init + Batch-Shuffle).
→ 3 Läufe = identisches Testset, verschiedene Init. Misst Reproduzierbarkeit,
nicht Split-Varianz.

4. **Augmentation only on training data.** Two separate Dataset objects: `augment=True` for train, `augment=False` for val/test. This is structural, not just a flag.

5. **Loss = BCE (pos_weight=1.0) + Dice** (29.06.2026) hat pos_weight via crop-then-resize auf 1.0 gesetzt (FG-Ratio
~12%). Der alte Wert 6.25 war reaktiver Workaround für die 1024→512-Resize-
Imbalance und ist obsolet. Retrain nutzt 1.0.

6. **Centroid extraction: outer contour → algebraic least-squares circle fit (SVD).** Currently circle fit — ellipse fit migration is a future step, not current priority.

7. **`run.py` as entry point** with `if __name__ == '__main__':` guard for Windows multiprocessing compatibility. The `__main__` block always passes `--resume str(CHECK_POINT_PATH)` und ist LAUF-spezifisch, nie global
--resume darf NUR auf experiments/<exp>/run<k>_seed<s>/checkpoints/ zeigen,
NIE auf globale CHECK_POINT_PATH. Erststart jedes Laufs = OHNE --resume
(frische Init, Epoch 0). --resume nur zur Fortsetzung nach Unterbrechung
innerhalb desselben Lauf-Ordners. Sonst bricht die Unabhängigkeit der 3 Läufe.

### Ouellet_Algorithmus specific

8. **One-time preprocessing** crops TIF to ROI bounding box → `.npz` for speed.

9. **Coarse ring mask computed once; fine mask (Otsu + 2× dilation) recomputed per image.**

10. **Coordinate origin: detector works in crop-coordinates.** `batch_pipeline.py` adds bbox offset back to original-image coordinates before CSV output.

11. **Dual conic formulation** (gradient lines, not edge points), following Ouellet & Hébert (2007).

12. **`roi_cache.json` ist das einzige Persistenz-Medium für Außenring-Parameter.** Drei Keys: `outer_ring_roi` (GUI-Input Außenring), `bearing_cage_roi` (GUI-Input Käfig), `outer_ring_result` (Detektor-Output, Originalkoordinaten). `meta.json` in `preprocessed/` enthält nur den Käfig-Teil (als `roi_data`), damit `batch_pipeline.py` unverändert bleibt. Außenring wird nie in die CSV geschrieben.

13. **Visualisierung lädt Außenring per glob `*_roi_cache.json`**, nicht per `{out_dir.name}_roi_cache.json`. Grund: `get_output_dir('ouellet', ...)` erzeugt `Output_{name}/` als Ordnername, aber `ROIManager.cache_path` nutzt `{folder.name}_roi_cache.json` (ohne `Output_`-Prefix) → Namen stimmen nicht überein.

### Validierung

14. **Einheitenwahl: RadioButtons, kein Text-Input.** Beide Validierungsskripte bieten "Pixel [px]" / "Millimeter [mm]". Faktor kommt aus `mat_data.pixel_to_mm` (`UmrechenfaktorPx2mm` direkt aus der `.mat`). Kein manuelles Eintippen.

15. **`frame_nr` (signed int) ist primärer Join-Key in allen CSVs.** Alle Pipelines extrahieren `frame_nr` per Regex (`re.search(r'(-?\d+)', filename)`) aus dem Dateinamen und schreiben ihn als zweite Spalte (nach `filename`). `filename` bleibt als Sekundärspalte. Alle Validierungsskripte joinen ausschließlich per `frame_nr`. Holland-Positionsindex (`h_pos`, 0-basiert in Validierung) ist explizit von `frame_nr` getrennt.

16. **`EvalParams.from_mat()` liefert ausschließlich NaN/Inf-freie per-Frame-Daten.** `_filter_invalid_frames()` läuft intern in `from_mat()` auf allen zehn Zhou-Ellipsen-Feldern (`cx_outer`, `cy_outer`, `a_outer`, `b_outer`, `alpha_outer`, `cx_inner`, `cy_inner`, `a_inner`, `b_inner`, `alpha_inner`). Downstream-Code (Validierungsskripte) darf **keine eigenen NaN/Inf-Checks** auf den per-Frame-Arrays durchführen — die gefilterten Arrays sind der Vertrag. `valid_frame_indices` (dtype `intp`, 0-basiert) ist das kanonische Mapping von gefiltertem Array-Index → Original-Array-Position. **Ausnahme:** `LazyEdgeMasks` (`outer_cage_edge`, `inner_cage_edge`) wird **nicht** gefiltert; Zugriff immer über `valid_frame_indices[filtered_pos]` als Original-Index. **`n_frames_raw`** ist die Rohlänge vor NaN/Inf-Filterung (gesetzt vor `_filter_invalid_frames()` auf `len(cage_outer_raw.x_center)`). `n_frames` (Property) gibt die gefilterte Anzahl zurück. Downstream prüft `n_frames_raw == len(tif_sorted)` als Konsistenzcheck der positionellen Annahme Holland[i] ↔ TIF_sorted[i].

17. **`CageEllipse` ist die kanonische Käfig-Geometrie in `EvalParams`.** Felder: `x_center, y_center, a, b, alpha` (alle `np.ndarray`, N_frames, float64). `cage_outer` ist Pflichtfeld (`from_mat()` wirft `KeyError` wenn fehlend); `cage_inner` ist optional. `alpha` wird **immer in rad** gespeichert (native MATLAB-Einheit) — Konvertierung nach Grad **nur** beim Zeichnen: `np.degrees(alpha)` für `cv2.ellipse` und `matplotlib.patches.Ellipse`.

18. **metadata.csv-Schema (Yang `mask_generator.py`):** Spalten: `filename, frame_nr, cx_inner, cy_inner, a_inner, b_inner, alpha_inner, cx_outer, cy_outer, a_outer, b_outer, alpha_outer, flag, problem`. `alpha_*` in **rad**. Kein `r_inner`/`r_outer`. Ringmaske mit zwei `cv2.ellipse`-Aufrufen (äußere Ellipse weiß gefüllt, innere schwarz ausgestanzt). `dataset.py` liest nur `cx_inner, cy_inner, cx_outer, cy_outer` für den Mittelpunkt — unverändert.

19. **`validierung_holland_ouellet.py`: Nur Mittelpunkt-Vergleich.** Kein RMSE, keine `a/b/alpha`-Vergleiche. Zwei Ausgabe-Plots: `_center_distance.svg` (euklidischer Abstand Zeitverlauf + Histogramm) und `_overlay.svg` (4 gleichmäßig verteilte Frames, 2×2-Grid, Holland-Zhou-Ellipse + implementierte Ellipse).

20. **`Path(__file__).parent` für interne Modul-Pfade in Yang-Dataclass-Defaults.** `TrainConfig.checkpoint_dir` und `TrainConfig.log_dir` (in `training.py`) sowie `TrainConfig.checkpoint_dir` (in `config.py`) verwenden `Path(__file__).parent / 'checkpoints'` bzw. `'runs'`. Nie `Path('./')` verwenden — das löst zum Laufzeit-CWD auf (bei Start aus Projektwurzel: `almahalli_thesis/checkpoints/` statt `Yang_Algorithmus/checkpoints/`). checkpoint_dir/log_dir werden parametrisch:
  Yang_Algorithmus/experiments/<arch>_<methode>/run<k>_seed<s>/{checkpoints,runs}/
Top-Level = Architektur + Methode (sam_unet_supervised, unet_supervised,
sam_unet_apmt, ...). Verhindert Verwechslung welches Modell zu welcher
Architektur/Methode gehört. config.py braucht experiment_name-Feld.

21. **`visualisierung_komplett.py`: Holland-Ellipsen-Overlay via Auto-Mat-Detect.** Mat wird automatisch aus `<tif_dir>/Evaluation/Data/*.mat` geladen (kein dritter Dialog). `load_holland` ruft `build_frame_alignment(mat_data, tif_dir)` auf und konvertiert valide Frames in `dict[frame_nr → {'outer': (cx,cy,a,b,ang_deg), 'inner': tuple|None}]` für `render_frame`. Video wird auf Holland-valide Frames gefiltert. `C_HOLLAND = (0,0,255)` (rot BGR) für `cage_outer` + `cage_inner`; Ouellet-Ellipse bleibt orange (`C_CAGE`). `cage_inner` ist `None` wenn nicht in mat vorhanden.

22. **`paths.py` stellt `find_mat_file()` und `load_mat_from_data_subfolder()` als zentrale Loader-Helfer bereit.** `find_mat_file(recording_dir)` sucht `*.mat` in `<recording_dir>/Evaluation/Data/` (gibt `None` zurück wenn nicht gefunden). `load_mat_from_data_subfolder(recording_dir)` kombiniert find + `EvalParams.from_mat()` und wirft `FileNotFoundError` bei fehlendem `.mat`. Alle Skripte die Holland-Daten laden importieren diese Funktionen aus `paths`. Kein direktes Suchen nach `.mat`-Dateien außerhalb von `paths.py`.

23. **`mask_generator.py:load_from_mat(recording_dir)` ist Dialog-frei.** Einziger Dialog: `get_recording_dir()` in `main()`. `.mat` via `load_mat_from_data_subfolder()`. Frame-Matching via `build_frame_alignment(params, recording_dir)` + `get_valid_frames(alignment)` aus `mat_loader.frame_alignment`. `HollandResult` wird direkt aus `entry["cage_outer/inner"]` befüllt. Keine CSV-Abhängigkeit.

24. **`mat_loader.frame_alignment` ist Single Point of Truth für Holland ↔ Frame-Mapping.** Zwei öffentliche Builder: `build_frame_alignment(eval_params, tif_dir)` für TIF-basiertes Mapping (mask_generator, visualisierung); `build_alignment_from_frame_nrs(eval_params, frame_nrs_sorted)` für CSV-basiertes Mapping (Validierungsskripte ohne TIF-Verzeichnis). `get_valid_frames(alignment)` gibt nur `is_valid=True`-Einträge zurück. Alignment-Dict: `alignment[fnr]["holland_raw_idx"]` = roher Holland-Index (für `LazyEdgeMasks`-Zugriff via `outer_cage_edge[raw_idx]`); `alignment[fnr]["cage_outer/inner"]` = `dict(cx, cy, a, b, alpha)` mit alpha in rad, oder `None`. Kein Downstream-Skript sortiert TIF-Dateien selbst oder baut einen eigenen Holland-Index-Lookup. `mat_loader/__init__.py` exportiert alle drei Funktionen.

25. **SAM SpatialAttention: α auf Gate-Auflösung berechnen, dann hochsampeln (T1).** `SpatialAttention(F_l, F_g, F_int)`: `W_x = Conv2d(F_l, F_int, 1, bias=False)`, `W_g = Conv2d(F_g, F_int, 1, bias=True)`, `F_int = F_l // 2`. Im `forward`: `x_ds = F.max_pool2d(x, 2)` → `alpha_low = sigmoid(psi(relu(W_x(x_ds) + W_g(g))))` auf `[B,1,H/2,W/2]` → `alpha = F.interpolate(alpha_low, size=x.shape[2:], mode='bilinear')`. Gate `g` ist immer das **rohe (NICHT upgesampelte)** tiefere Feature, `F_g = 2·F_l`. ChannelAttention bleibt auf vollaufgelöstem `x`. SAM-Instanzen: `sam4(F_l=128,F_g=256)`, `sam3(F_l=64,F_g=128)`, `sam2(F_l=32,F_g=64)`, `sam1(F_l=16,F_g=32)`. Thesis-Annahmen: Downsampling=MaxPool2d(2), Upsampling=bilinear.

26. **SAMUNet Encoder: Conv→Pool-Reihenfolge (T2).** `e1=enc1(x)`, `e2=pool(enc2(e1))`, `e3=pool(enc3(e2))`, `e4=pool(enc4(e3))`, `bn=pool(bottleneck(e4))`. NICHT `enc(pool(x))`. Entspricht Yangs Legende "(Conv3×3+ReLU)×2 + MaxPool(2×2)" — Conv zuerst, Pool danach. Ändert FLOPs (höher, da Conv auf höherer Auflösung rechnet), NICHT Parameter.

27. **SAMUNet Decoder: Concat-Reihenfolge [SAM-Output, upgesampeltes Gate] (T3).** Alle 4 Stufen: `torch.cat([e*_att, d*_up], dim=1)` — SAM-gefiltertes Skip zuerst, upgesampeltes Gate zweite. Entspricht Fig. 3 Yang (SAM-Output links im Concat-Block). Shapes bleiben identisch.

28. **SAMUNet Decoder: Upsample(bilinear)+Conv3×3 statt ConvTranspose2d (T7).** `_up(in_ch, out_ch)` = `nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False), nn.Conv2d(in_ch, out_ch, 3, padding=1))`. Gilt für up1–up4 (32→16, 64→32, 128→64, 256→128). Ergibt 2.213M Parameter (+0.3% vs Yang 2.207M). Bevorzugt gegenüber ConvTranspose2d wegen Schachbrettartefakt-Vermeidung und Encoder-Symmetrie (MaxPool↔Upsample, Conv3×3↔Conv3×3).

29. **Yang Crop-Pipeline: crop_config.json ist das einzige Persistenz-Medium für Crop-Parameter.** Globale Datei: `MASK_DIR/crop_config.json`; Format: `{"default": {crop_center_x, crop_center_y, crop_width, crop_height}, "overrides": {"recording_id": {...}}}`. `load_crop_for_recording(recording_dir, output_dir)` ist der einzige Loader — Suchreihenfolge: overrides → default → Legacy-Flat (`output_dir/crop_config.json`) → not_found. `CropManager.save()` ist der einzige Schreiber (migert Legacy-Flat automatisch). `confirm_crop()` zeigt OpenCV Side-by-Side (Original+Box | Crop-Ergebnis) vor jedem Training/Inferenz-Lauf; `--skip-crop-confirm` überspringt dies für Batch-Jobs. Centroid-Rückskalierung im Inferenz-Schritt: `cx = cx_net * (act_w / image_size) + x1` mit `act_w = min(orig_w, x1+cw) - x1`.

### APMT-spezifisch

30. **`_load_model_from_checkpoint(path, device)` in `mittelpunkt_csv.py` erkennt Checkpoint-Typ per `'teacher_state_dict'`-Key.** APMT-Checkpoint: liest Architekturparameter aus `ckpt['config']` (`n_classes`, `base_channels`, `use_sam`) und lädt `ckpt['teacher_state_dict']` in frisches `SAMUNet`. Supervised Checkpoint (kein Teacher-Key): lädt `ckpt['model']` (oder `'student_state_dict'`) mit `training.TrainConfig()`-Defaults (base_channels=16). Beide Pfade setzen `model.eval()`. Info-String enthält 'APMT Teacher' bzw. 'Supervised' für Logging.

31. **`validate_apmt_preconditions(source_dir, target_dir, cfg, mask_root=None)` in `run.py` läuft VOR `APMTTrainer`-Instanziierung (vor GPU-Allokation).** Abbruch mit `SystemExit(1)` wenn source `.mat` fehlt. Setzt `cfg.eval_mode = 'quantitative'` wenn target `.mat` vorhanden, sonst `'qualitative'`. `mask_root`-Parameter (Default: `MASK_DIR` aus paths.py) ermöglicht Tests ohne echte Daten. Kein zweiter Dialog — `.mat`-Suche via `find_mat_file()` aus `paths.py`.

32. **`verify_algorithm1.py` und `verify_dataflow.py` sind eigenständige Verifikationsskripte (kein `test_`-Prefix).** Sie verwenden `BASE=4, IMG_SIZE=64`, synthetische Daten, CPU-only und sind jederzeit ausführbar (`python Yang_Algorithmus/verify_algorithm1.py`). Exit-Code 0 = alle Checks bestanden, 1 = mindestens ein FAIL. Sie sind kein Teil der Unit-Test-Suite (`test_*.py`) sondern Algorithmus-Dokumentation in ausführbarer Form.

33. **`SAMUNet.forward()` gibt Sigmoid-Werte [0,1] zurück — kein Softmax intern.** In `training_apmt.py` wird `F.softmax(p_t, dim=1)` explizit auf die Teacher-Ausgabe angewendet, bevor `update_thresholds()` aufgerufen wird. `generate_pseudo_labels` normalisiert ebenfalls intern per Softmax (`softmax(logits / T)`). Das 2-Kanal-Ausgabeformat (Hintergrund + Käfig) macht die Klassen-Summation zu 1 erst durch Softmax sinnvoll — die Sigmoid-Ausgabe der einzelnen Kanäle summiert sich nicht zu 1.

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