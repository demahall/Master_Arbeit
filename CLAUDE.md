# CLAUDE.md – Masterthesis almahalli_thesis

## Project Overview

**Topic:** Optimization of an image-based recognition and evaluation method using computer vision for analyzing and detecting the cage dynamics of angular contact ball bearings in motor spindles.  

Two replacement algorithms for the Holland algorithm (MATLAB, ~3h/3000 images, ~0.5 - 2px accuracy):

This thesis develops faster alternatives that match or exceed Holland's accuracy. Two replacement algorithms are implemented and validated against Holland as ground-truth:

1. **Yang_Algorithmus** – Deep-learning segmentation (SAM-UNet) based on Yang et al. (2026).  
   Flow: `.tif` RGB images → binary ring mask (from Holland) → U-Net training → segmentation → ellipse fit → centroid [px].

2. **Ouellet_Algorithmus** – Classical CV ellipse detector based on Ouellet & Hébert (2007).  
   Flow: `.tif` RGB images → ROI definition → preprocessing → gradient lines → dual conic fit → ellipse parameters (x, y, a, b, θ) [px].

**Holland = Ground Truth.** Output stored in `evalParam.mat`. Never modify.

---

## Current Phase

Validate both methods as-is on real bearing images. Do not modify algorithms before confirming they work.

**Open TODOs (priority order):**
- [ ] **Interpretierbarkeit & Diagnostik – Yang** – Siehe `YANG-ANALYSE.md` für Tasks D-1 bis D-5 (Yang SAM-UNet Diagnostik-Pipeline). ✅ D-1 Fehlerkarte erledigt (01.07.2026) – `diagnostics/error_map.py`.
- [ ] **DEFERRED (bis Christiane)** – APMT-Code + APMT-Decisions NICHT vor validiertem Baseline (CLAUDE.md „Do NOT: Phase 7")
 - [ ] V6 - **Kontaktstellenanalyse (DEFERRED)** – Winkelabhängige Fehleranalyse Ouellet vs. Holland aus Ellipsenparametern; nach Zwischenkolloquium

- [ ] **APMT-Eval-Runner fehlt** – `run.py:run_apmt()` ruft nach dem Training (anders als `run_supervised()`) keine CSV-Export/Auswertung auf. Es gibt noch kein Pendant zu `run_yang_eval.py` für APMT-Checkpoints, das systematisch `mittelpunkt_csv.py --method apmt --eval_frame_set @target_test_split` für alle Target-Aufnahmen aufruft. Bis dahin ist `self.target_test_image_ids` (aus `training_apmt.py`) nur manuell nutzbar. DEFERRED analog zu APMT allgemein (bis Christiane).


**YANG-REPRODUKTION: APMT auf Yangs Originalsetup umstellen**
--------------------------------------------------------------
- [ ]  T1: val_dl in training_apmt.py von Source auf Target umstellen (permanent)
- [ ]  T2: Target-Val-Loader bauen (CageBearingDataset, 30 labeled Target-Frames)
- [ ]  T3: Config-Parameter n_source_frames einführen (None=alle, 60=Yang)
- [ ]  T4: Config-Parameter n_target_val_frames einführen (default 30)
- [ ]  5: Frame-Selection-Logik mit festem Selection-Seed (Source + Target)
- [ ]  T6: Disjointness sicherstellen: 1000 Target-Train ∩ 30 Target-Val = ∅
- [ ]  T7: Checkpoint-Frequenz konfigurierbar (default: alle 10 Epochen)
- [ ]  T8: Best-Model separat speichern (best_teacher.pth), unabhängig von Checkpoint-Frequenz
- [ ]  T9: diagnose_teacher.py Kompatibilität mit neuem Checkpoint-Format verifizieren
- [ ]  T10: 4 Runs konfigurieren und starten (A→B seed1/seed2, B→A seed1/seed2)


---
### T1: val_dl von Source auf Target umstellen
Problem: val_dl in _run_loop() kommt aktuell aus get_dataloaders(source_tif_dir, ...) 
         und evaluiert Teacher auf ~193 Source-Frames. Yang validiert auf Target-Domain.
         Das ist eine strukturelle Abweichung die die Best-Model-Selection beeinflusst.
Task: In training_apmt.py den val_dl durch einen Target-Val-Loader ersetzen.
      _run_loop() soll Teacher-Performance auf Target-Val-Frames messen.
      Änderung ist permanent für alle APMT-Runs.
Affected files: training_apmt.py (_run_loop, get_dataloaders-Aufrufe um Zeile 509-516)
Test: val_dl iterieren, prüfen dass Frames aus Target-Aufnahme kommen und Labels haben.

### T2: Target-Val-Loader bauen
Problem: UnlabeledCageDataset liefert keine Labels. Für Teacher-Evaluation auf Target
         brauchen wir gelabelte Frames → CageBearingDataset auf Target-Aufnahme.
Task: Separaten DataLoader erstellen der CageBearingDataset auf genau die 30 
      Target-Val-Frames instantiiert (Target tif_dir + Holland GT).
      Sicherstellen dass crop_config identisch ist zu den anderen Loadern.
Affected files: training_apmt.py
Test: Loader gibt (image, mask) Tupel zurück. Masken sind nicht leer. 
      crop_config-Assertion greift.

### T3: Config-Parameter n_source_frames
Problem: Aktuell nutzt APMT alle Source-Trainingsframes (900). Yangs Setup braucht 
         exakt 60. Steuerung über val_fraction ist zu implizit.
Task: Config-Parameter n_source_frames einführen (default None = alle verfügbaren).
      Wenn gesetzt: nach Frame-Listing genau N Frames mit Selection-Seed ziehen.
      Kein Val/Test-Split auf Source-Seite — Validation läuft auf Target (T1).
Affected files: training_apmt.py, ggf. config/CLI-Argumente
Test: n_source_frames=60 → genau 60 Frames im train_dl_l. 
      n_source_frames=None → bisheriges Verhalten.

### T4: Config-Parameter n_target_val_frames
Problem: Anzahl Target-Val-Frames muss konfigurierbar sein (Yang: 30).
Task: Config-Parameter n_target_val_frames einführen (default 30).
      Steuert wie viele gelabelte Target-Frames für Validation abgezweigt werden.
Affected files: training_apmt.py, ggf. config/CLI-Argumente
Test: n_target_val_frames=30 → genau 30 Frames im val_dl.

### T5: Frame-Selection-Logik mit Selection-Seed
Problem: 60 Source-Frames und 30 Target-Val-Frames müssen reproduzierbar 
         ausgewählt werden, unabhängig vom Training-Seed.
Task: Eigenen Selection-Seed (z.B. frame_selection_seed, default 42) einführen.
      np.random.default_rng(seed) → choice(N, size=n, replace=False) → sorted.
      Für Source: aus allen verfügbaren Source-Frames.
      Für Target: aus allen verfügbaren Target-Frames, dann Split in 
      1000 Train + 30 Val (disjunkt).
      Selection-Seed in Config und Logging dokumentieren.
Affected files: training_apmt.py
Test: Zweimal mit gleichem Selection-Seed starten → identische Frame-Listen.

### T6: Disjointness Target-Train und Target-Val
Problem: 1000 Target-Trainingsframes und 30 Target-Val-Frames dürfen nicht 
         überlappen, sonst Data Leakage.
Task: Assertion einbauen: set(target_train_frames) ∩ set(target_val_frames) == ∅.
      Frame-Auswahl so strukturieren dass Val zuerst gezogen wird, 
      dann Train aus dem Rest.
Affected files: training_apmt.py
Test: Assertion feuert bei künstlich erzeugtem Overlap.

### T7: Checkpoint-Frequenz konfigurierbar
Problem: Bei 600 Epochen ist jede-Epoche-Speichern zu viel Speicherplatz.
Task: Config-Parameter checkpoint_every einführen (default 10).
      Nur alle N Epochen regulären Checkpoint speichern.
Affected files: training_apmt.py (_run_loop, Checkpoint-Logik)
Test: 600 Epochen mit checkpoint_every=10 → 60 Checkpoints auf Disk.

### T8: Best-Model separat speichern
Problem: Best-Model darf nicht verloren gehen wenn es zwischen zwei 
         Checkpoint-Epochen liegt.
Task: best_teacher.pth wird bei jeder Epoche aktualisiert wenn Teacher-Metrik 
      auf Target-Val sich verbessert — unabhängig von checkpoint_every.
Affected files: training_apmt.py (_run_loop)
Test: Best-Model-Timestamp kann zwischen zwei regulären Checkpoints liegen.

### T9: diagnose_teacher.py Kompatibilität
Problem: Diagnose-Skript lädt Checkpoints an bestimmten Epochen und 
         rekonstruiert threshold_state. Neues Checkpoint-Format und 
         -Frequenz müssen kompatibel bleiben.
Task: Verifizieren dass diagnose_teacher.py mit Checkpoints aus T7 
      funktioniert. Epoch-Nummern an checkpoint_every anpassen 
      (z.B. Epoch 10, 40, 80 → Epoch 10, 100, 300, 600).
Affected files: diagnose_teacher.py
Test: diagnose_teacher.py auf einen Yang-Run-Checkpoint ausführen, 
      keine Fehler, plausible Metriken.

### T10: 4 Runs konfigurieren und starten
Problem: Yang-Reproduktionsexperiment braucht 4 Runs.
Task: Run-Konfigurationen erstellen:
      - A→B seed1, A→B seed2
      - B→A seed1, B→A seed2
      Parameter: n_source_frames=60, n_target_val_frames=30, 
      epochs=600, batch_size=2, checkpoint_every=10,
      frame_selection_seed=42
      --resume NICHT setzen (from-scratch Training).
Affected files: run-Skripte oder CLI-Aufrufe
Test: Alle 4 Runs starten fehlerfrei, Logs zeigen korrekte Frame-Counts 
      (60 Source, 1000 Target-Train, 30 Target-Val).

---

### V6 – Kontaktstellenanalyse (DEFERRED – nach Zwischenkolloquium)

**Problem:** Ouellet liefert vollständige Ellipsenparameter (a, b, θ), Holland ebenso. Aus der winkelabhängigen Abstandsfunktion zwischen beiden Ellipsen könnte abgeleitet werden, ob systematische Fehler an bestimmten Winkelpositionen auftreten (z.B. an der Fase, bei Okklusionen). Ursprünglich nur für Ouellet vorgesehen (Yang hatte Kreisfit) — seit DD#6 liefert auch Yang vollständige Ellipsenparameter (a, b, angle_deg) über `cv2.fitEllipseDirect`, Scope-Erweiterung auf Yang bei Umsetzung neu bewerten.

**Task:**
- Pro Frame: Ouellet-Ellipse und Holland-Ellipse als parametrische Kurven abtasten (φ ∈ [0, 2π], z.B. 360 Punkte)
- Abstand als Funktion von φ berechnen
- Über Frames aggregieren: mittlerer Abstand(φ) → zeigt systematische Schwachstellen
- Visualisierung: Polarplot oder linearer Plot (φ vs. Abstand)

**Affected files:** neues Skript (TBD), Inputs: Ouellet `ergebnisse.csv` + Holland `.mat`

**Test:** Deferred — Kriterien bei Implementierung definieren.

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
│   │   └── centroid.py             # Phase 5: Mask → ring contour (convex hull) → ellipse fit (cv2.fitEllipseDirect) → centroid
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── crop_selector.py        # CropSelector GUI + CropManager + confirm_crop + load_crop_for_recording
│   │   ├── confirm_crop_all.py     # B1: Batch-Crop-Bestätigung für alle 7 Aufnahmen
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
    ├── __init__.py
    ├── validierung_holland_ouellet.py  # 2-method: Holland vs Ouellet
    ├── validierung_drei_methoden.py    # 3-method: Holland vs Ouellet vs Yang
    ├── run_yang_eval.py                # B5: Eval-Runner alle 7 Aufnahmen pro Lauf → yang_eval_summary_run{k}.csv
    └── aggregate_yang.py              # B5: Aggregation 3 Läufe → yang_bewertungsmatrix.csv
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

## Recording Letter Mapping (T1/T7)

Buchstaben-Kürzel für Ordnernamen und CLI-Eingaben (`RECORDING_LETTERS`/`RECORDINGS` in `paths.py`, DD siehe T1/T2). Verwendet u.a. in `Yang_Algorithmus/run.py` (`--source`/`--target` für `--mode apmt/wsmt`, T4).

| Buchstabe | Voller Name | Klasse (S/L) | Rolle |
|-----------|--------------|:---:|--------|
| A | `GMNL_127N_6-5k_noAir_001_OK` | L | Source |
| B | `GMNS_6_5k_127N_noAir_norattle_001_OK` | S | Target (kontrollierter L→S-Zwilling) |
| C | `GMNL_127N_6-5k_Air_001_OK` | L | Target |
| D | `GMNS_6_5k_127N_withAir_tickle_001_OK` | S | Target |
| E | `GMNS_6_5k_221_noAir_001_OK` | S | Target |
| F | `GMNS_6_5k_221_withAir_001_OK` | S | Target |
| G | `GMNL_127N_7-5k_Air_001_OK` | L | Target |

Klasse (S/L) = Führungsspiel, abgeleitet aus dem `GMNS`/`GMNL`-Präfix (`paths.py:_recording_class`). Lookup: `letter_to_path(letter)` → Pfad, `RECORDINGS[letter]` → `{name, path, class, mat_path, role}`, `RECORDINGS_BY_NAME[name]` → derselbe Eintrag über den vollen Namen.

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
metrics dict  +  {aufnahme}_sup_run_{k}.csv  (via mittelpunkt_csv.py, DD#35)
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
| `BASE_TIF_DIR` | `D:/Masterthesis/Ausgewertete_Bilder/GMNS_mit ZhouWerten` |
| `RECORDINGS` | Zentrales Dict `{Buchstabe: {name, path, class, mat_path, role}}` (T2), siehe [Recording Letter Mapping](#recording-letter-mapping-t1t7) |
| `RECORDING_LETTERS` | `{Buchstabe: voller Name}` (T1) – SSOT für die Namen in `RECORDINGS` |
| `ALL_RECORDINGS` | Namensliste, Source zuerst dann Targets (T3), abgeleitet aus `RECORDINGS` |
| `MASK_DIR` | `D:/Masterthesis/Output_Data/Yang_Algorithmus` |
| `CHECK_POINT_PATH` | `Yang_Algorithmus/checkpoints/best_model.pt` |
| `OUELLET_DIR` | `D:/Masterthesis/Output_Data/Ouellet_Algorithmus` |

> `SOURCE_RECORDING`/`TARGET_RECORDINGS` existieren seit T3 nicht mehr (ersetzt durch `RECORDINGS`).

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

# B3: 3× Supervised-Baseline from scratch (split_seed=42 fix, init_seed variiert)
python -m Yang_Algorithmus.run --source_recording GMNL_127N_6-5k_noAir_001_OK --epochs 600 --init_seed 1 --run_index 1 --skip-crop-confirm
python -m Yang_Algorithmus.run --source_recording GMNL_127N_6-5k_noAir_001_OK --epochs 600 --init_seed 2 --run_index 2 --skip-crop-confirm
python -m Yang_Algorithmus.run --source_recording GMNL_127N_6-5k_noAir_001_OK --epochs 600 --init_seed 3 --run_index 3 --skip-crop-confirm
# Ausgabe je Lauf: Yang_Algorithmus/experiments/sam_unet_supervised/run<k>_seed<s>/
# Fortsetzung nach Unterbrechung: --resume experiments/sam_unet_supervised/run1_seed1/checkpoints/best_model.pt

# Step 1–4: Train + evaluate (APMT)
python -m Yang_Algorithmus.run --mode apmt --source_recording GMNL_127N_6-5k_noAir_001_OK --target_recording GMNS_6_5k_127N_noAir_norattle_001_OK --epochs 100

# Export centroids CSV (B4: --recording überspringt Dialog; --eval_frame_set filtert frame_nrs)
# --method und --run_index sind Pflicht (DD#35); Ausgabe: {Aufnahme}_{method}_run_{run_index}.csv
# K1 – Source, nur Test-Split (DD#3: Rest nach train_count=900 + 15% Val):
python -m Yang_Algorithmus.tools.mittelpunkt_csv --checkpoint Yang_Algorithmus/experiments/sam_unet_supervised/run1_seed1/checkpoints/best_model.pt --recording GMNL_127N_6-5k_noAir_001_OK --method sup --run_index 1 --eval_frame_set @test_split --skip-crop-confirm
# K3 – Target (alle validen Frames, kein eval_frame_set):
python -m Yang_Algorithmus.tools.mittelpunkt_csv --checkpoint Yang_Algorithmus/experiments/sam_unet_supervised/run1_seed1/checkpoints/best_model.pt --recording GMNS_6_5k_127N_noAir_norattle_001_OK --method sup --run_index 1 --skip-crop-confirm

# B4 – Cross-Domain Eval (evaluate_recording_cross_domain, aus evaluate.py):
# Direkt aus Python aufrufbar:
#   from Yang_Algorithmus.pipeline.evaluate import evaluate_recording_cross_domain
#   from paths import MASK_DIR
#   result = evaluate_recording_cross_domain(
#       checkpoint_path=Path("Yang_Algorithmus/experiments/sam_unet_supervised/run1_seed1/checkpoints/best_model.pt"),
#       recording_dir=BASE_TIF_DIR / "GMNS_6_5k_127N_noAir_norattle_001_OK",
#       mask_root=MASK_DIR,
#       crop_config=crop_config,   # aus load_crop_for_recording()
#       out_csv=MASK_DIR / "GMNS_6_5k_127N_noAir_norattle_001_OK" / "eval_cross_domain.csv",
#   )

# Visualise checkpoint predictions
python -m Yang_Algorithmus.tools.visualisierung

# Run unit tests (requires pytest)
python -m pytest Yang_Algorithmus/tests/

# Run verification scripts (no pytest needed)
python -m Yang_Algorithmus.verification.verify_algorithm1
python -m Yang_Algorithmus.verification.verify_dataflow

# 3-method validation
python Validierung/validierung_drei_methoden.py

# B5: Eval aller 7 Aufnahmen pro Lauf (nach B3-Training)
python -m Validierung.run_yang_eval --run_index 1
python -m Validierung.run_yang_eval --run_index 2
python -m Validierung.run_yang_eval --run_index 3
# Output: MASK_DIR/yang_eval_summary_run{1,2,3}.csv + MASK_DIR/<aufnahme>/yang_eval_run{k}_perframe.csv

# B5: Aggregation ueber alle 3 Laeufe -> Bewertungsmatrix
python -m Validierung.aggregate_yang
# Output: MASK_DIR/yang_bewertungsmatrix.csv + Konsolentabelle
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

3. **Fixed-frame split (ersetzt 75/15/10%-Split, revidiert 18.07.2026, Target-Semantik korrigiert 18.07.2026).** Source supervised: 900 train, ~195 eval (15% der validen Gesamt-Frames), Rest Test. Source APMT: identisch zu supervised. Target APMT: 1000 train, Rest = Test (alle Frames haben GT-Masken, aber **kein** Val-Split für Target — ohne Early-Stopping/Hyperparameter-Tuning auf Target-Seite wäre ein Val-Split unnötig und würde das Testset nur verdünnen; Konvergenz wird ausschließlich über den Trainings-Loss über die 80 Epochen überwacht). `split_seed=42` bleibt FIX über alle Läufe; `init_seed` variiert weiterhin pro Lauf (Gewichts-Init + Batch-Shuffle) → 3 Läufe = identisches Testset, verschiedene Init, misst Reproduzierbarkeit, nicht Split-Varianz. Begründung: Vergleichbarkeit über Aufnahmen hinweg — 900 ist konservative Untergrenze, abgeleitet aus der Aufnahme mit den meisten ungültigen Frames/Maskenproblemen. Verworfene Alternativen: reiner Prozentsplit (inkonsistente absolute Frame-Zahlen über Experimente hinweg); Drei-Wege-Split (Train/Val/Test) für Target (unnötig ohne Early-Stopping/Tuning). `split_dataset()`/`get_dataloaders()` in `dataset.py` implementiert (Target-Modus: `test_fraction=0.0` → Rest komplett in Test, kein Val). `training_apmt.py`-Verdrahtung: siehe DD#37.

4. **Augmentation only on training data.** Two separate Dataset objects: `augment=True` for train, `augment=False` for val/test. This is structural, not just a flag.

5. **Loss = BCE (pos_weight=1.0) + Dice** (29.06.2026) hat pos_weight via crop-then-resize auf 1.0 gesetzt (FG-Ratio
~12%). Der alte Wert 6.25 war reaktiver Workaround für die 1024→512-Resize-
Imbalance und ist obsolet. Retrain nutzt 1.0.

6. **Centroid extraction: outer contour (convex hull) → ellipse fit via `cv2.fitEllipseDirect` (Fitzgibbon-Pilu-Fisher 1999).** `extract_centroid_from_mask()` gibt `(cx, cy, a, b, angle_deg)` zurück; `mittelpunkt_csv.py` schreibt alle fünf Werte in die CSV. Frühere Design-Entscheidung sah einen algebraischen Kreisfit (SVD) mit späterer Ellipsenfit-Migration vor — die Migration ist bereits umgesetzt, kein offener Punkt mehr.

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

33. **`SAMUNet.forward()` gibt Sigmoid-Werte [0,1] zurück — kein Softmax intern.** In `training_apmt.py` wird `F.softmax(p_t, dim=1)` explizit auf die Teacher-Ausgabe angewendet, bevor `update_thresholds()` aufgerufen wird. `generate_pseudo_labels` normalisiert ebenfalls intern per Softmax (`softmax(logits / T)`). Das 2-Kanal-Ausgabeformat (Hintergrund + Käfig) macht die Klassen-Summation zu 1 erst durch Softmax sinnvoll — die Sigmoid-Ausgabe der einzelnen Kanäle summiert sich nicht zu 1. Für die Maskenbinarisierung bei Inferenz/Eval siehe DD#50 (Arg-Max über beide Kanäle statt fixem Threshold auf Kanal 1).

34. **GT-Centroid für Centroid-Abweichung = `cage_outer.cx/cy` (Holland outer ring center).** Nicht avg(inner, outer). Begründung: `extract_centroid_from_mask()` verwendet `RETR_EXTERNAL` → findet die äußere Kontur des Rings → entspricht dem äußeren Rand. Ouellet fittet ebenfalls die äußere Ellipse. Holland `cage_outer` ist der konsistente Referenzpunkt für alle drei Methoden in der Bewertungsmatrix. `metadata.csv` verwendet avg(inner, outer) als Trainingssupervisions-Centroid — das ist ein separates Konzept. `evaluate_recording_cross_domain()` und `evaluate_model()` joinen immer auf `cage_outer`.

35. **`mittelpunkt_csv.py` Output-CSV: Dateiname kodiert Methode und Lauf-Nummer.** Format: `{recording_name}_{method}_run_{run_index}.csv`. `--method` (choices: `'sup'`|`'apmt'`) und `--run_index` (int) sind Pflichtargumente — kein Default, kein Raten. `run.py` ruft nach erfolgreichem supervised Training automatisch `mittelpunkt_csv.main()` mit `--method sup --run_index {run_index} --eval_frame_set @test_split --skip-crop-confirm` auf, sodass jeder Lauf eine eindeutig benannte CSV erzeugt. Verhindert gegenseitiges Überschreiben bei Run1/2/3.

36. **`inference_ms` = Forward-Pass-Zeit + Ellipsenfit-Zeit, exkl. Preprocessing.** Entscheidung 13.07.2026 (revidiert eine zwischenzeitliche „reiner Forward-Pass"-Definition). Timing = per-Bild-Forward (Batch-Zeit / B, `torch.cuda.synchronize()` vor/nach) **plus** `extract_centroid_from_mask`-Laufzeit. Preprocessing (Resize/Normalisierung im DataLoader) ist **ausgeschlossen**. Gilt konsistent für per-Frame-CSV (`frame_nr, x_center, y_center, inference_ms`) und Summary-Mittel (`inference_ms_mean`). Umgesetzt in `evaluate_recording_cross_domain()` (B5-Pfad in `evaluate.py`) und `mittelpunkt_csv.run_inference()`.

37. **`training_apmt.py` Target-Split-Verdrahtung (Anwendung von DD#3, 18.07.2026).** `APMTTrainer.train()` baut zusätzlich zum `UnlabeledCageDataset` für die Target-Aufnahme ein `CageBearingDataset` auf, um via `split_dataset(train_count=1000, test_fraction=0.0, seed=cfg.split_seed)` den kanonischen Train/Test-Split zu berechnen. Nur die Trainingsframes werden über `allowed_stems` (neuer `UnlabeledCageDataset`-Parameter, Menge von image_id-Stems) als unlabeled Daten ins Pseudo-Label-Training geladen; der Rest landet unberührt in `self.target_test_image_ids` (image_id-Strings, keine frame_nrs) für spätere Auswertung. Source-Split nutzt `get_dataloaders(seed=cfg.split_seed)` — **nicht** `cfg.init_seed` (Bugfix: hätte sonst pro Lauf einen anderen Testsplit erzeugt, Verstoß gegen die DD#3-Invariante „split_seed FIX über alle Läufe").

38. **`mittelpunkt_csv.py`: `--eval_frame_set` unterstützt `@test_split` (K1 Source) und `@target_test_split` (K3 Target/APMT), 18.07.2026.** `_get_test_split_frames()` ist generalisiert um `train_count`/`test_fraction`-Parameter (Source-Default 900/0.10; Target 1000/0.0). `@target_test_split` berechnet exakt denselben Split, den `training_apmt.py` beim Training zurückhält (`self.target_test_image_ids`) — gedacht für die Auswertung von **APMT-Checkpoints**. **Nicht verwenden für die supervised-Baseline-Cross-Domain-Eval** (`run_yang_eval.py`s K3): der supervised Checkpoint sieht nie Target-Daten, dort bleibt `eval_frame_set=None` (alle validen Frames) korrekt — keine Leckage-Gefahr, da keine Trainingsberührung.

39. **`validierung_drei_methoden.py`: `get_canonical_test_fnrs(mat_path)` filtert Ouellet+Yang-CSV vor dem Plot auf denselben Test-Split (18.07.2026, Source/Target-Erkennung aktualisiert 19.07.2026 nach T3).** Leitet die Aufnahme automatisch aus dem `.mat`-Pfad ab (`<recording_dir>/Evaluation/Data/*.mat`, DD#22-Konvention — kein zusätzliches GUI-Feld nötig, robuster als manuelle Ordnerauswahl im Batch-Modus). Erkennt Source/Target via `paths.RECORDINGS_BY_NAME[name]['role']` (DD#45/#46; ersetzt das seit T3 entfernte `paths.SOURCE_RECORDING`/`TARGET_RECORDINGS`) und ruft `mittelpunkt_csv._get_test_split_frames()` mit den passenden Parametern auf. Filtert `ouellet_df`/`yang_df` per `frame_nr`-Zugehörigkeit VOR `build_aligned_arrays()`. Unbekannte Aufnahme oder fehlende `metadata.csv` → Warnung, kein Filtern (Fallback: CSVs unverändert wie übergeben).

40. **`TrainConfig` (config.py, mode=apmt/wsmt) Epoch/Iteration-Defaults 1:1 zu Yang (18.07.2026).** `batch_size=4`, `n_iter=225` (= `n_labeled_train/batch_size` bei `n_labeled_train=900`, konservativer Sicherheitswert nach Abzug invalider/Masken-Problem-Frames), `epochs=80` (= 18000/225; 18000 = Yangs Gesamt-Iterationsbudget `n_iter=30 × epochs=600` bei Yangs `n_labeled=60`). Dadurch entspricht ein "Epoch" — wie bei Yang — exakt einem vollständigen Pass durch die gelabelten Trainingsdaten (900/4 = 225, kein Rest). `save_every_n=5` (statt 10) für feinere Checkpoint-Granularität bei nur 80 Epochs (16 Snapshots ≈ 425 MB, gegenüber 8 Snapshots bei `save_every_n=10`). Gilt nur für `config.py`s `TrainConfig` (APMT/WSMT) — die separate `TrainConfig` in `pipeline/training.py` (Supervised, Default `epochs=200`) ist davon unberührt.

41. **`run.py`: `--epochs`/`--n_iter` Argparse-Default = `None` statt fixem Wert.** `run_supervised()`/`run_apmt()` befüllen `cfg_kwargs` conditional (`if args.epochs is not None: cfg_kwargs['epochs'] = args.epochs`), sodass ohne explizites CLI-Flag der jeweils **eigene** `TrainConfig`-Default greift (Supervised: `pipeline/training.py` Default 200; APMT/WSMT: `config.py` Default 80/225, DD#40). Verhindert, dass ein globaler Argparse-Default den anderen Modus überschreibt.

42. **`run.py` `__main__`-Block: `sys.argv`-Weiche (`if len(sys.argv) > 1: main() else: <hartkodierter B3-Fallback>`), 18.07.2026.** Vorher hat der `__main__`-Block IMMER eine hartkodierte Argument-Liste an `main()` übergeben und damit jede CLI-Eingabe stillschweigend ignoriert (`python -m Yang_Algorithmus.run --mode apmt ...` hätte den B3-Supervised-Batch-Lauf gestartet statt der übergebenen Flags). Fallback (nur bei 0 Argumenten, z.B. Doppelklick) bleibt der ursprüngliche hartkodierte Supervised-B3-Batch-Lauf (DD#7).

43. **`run_yang_eval.py`/`aggregate_yang.py`: `--method` (Default `'sup'`, choices `sup`/`apmt`) taggt alle Output-Dateinamen, 18.07.2026.** `sup` bleibt untagged (Rückwärtskompatibilität zu bereits abgeschlossenen B5-Läufen: `yang_eval_run{k}_perframe.csv`, `yang_eval_summary_run{k}.csv`, `yang_bewertungsmatrix.csv` unverändert). `apmt` erhält Suffix `_apmt`: `yang_eval_apmt_run{k}_perframe.csv`, `yang_eval_summary_apmt_run{k}.csv`, `yang_bewertungsmatrix_apmt.csv`. `find_checkpoint(run_index, method)` sucht je nach `method` in `experiments/sam_unet_supervised/` bzw. `experiments/sam_unet_apmt/`. **Wichtig:** Für `method='apmt'` + `eval_split='K3_target'` wird `eval_frame_set` zwingend auf das Target-Testset gesetzt (`_get_target_test_split()`, äquivalent zu `@target_test_split`, train_count=1000, DD#37/#38) statt `None` — sonst würde K3 auf Frames auswerten, die der APMT-Teacher bereits als unlabeled Input trainiert hat (Leckage). Für `method='sup'` bleibt `eval_frame_set=None` korrekt (DD#38: kein Leckage-Risiko, Supervised-Checkpoint sieht Target nie). `plot_results.py` kennt das `_apmt`-Tag noch **nicht** — liest weiterhin nur die untagged (`sup`) Dateien; Erweiterung für APMT-Plots ist offen.

44. **Labeled-Daten-Zyklus in `training_apmt.py` (`itertools.cycle(train_dl_l)`, T-APMT-09) mischt nur EINMAL zu Trainingsbeginn, nicht pro Epoche — bewusst so belassen (18.07.2026).** `itertools.cycle` iteriert den DataLoader (`shuffle=True`) genau einmal vollständig, cached alle Batches und wiederholt danach exakt dieselbe Reihenfolge endlos (kein Reshuffle pro Epoche). Da `n_iter` jetzt exakt `n_labeled_train/batch_size` entspricht (DD#40, keine krumme Division), deckt der erste — einzige gemischte — Durchlauf bereits exakt eine komplette Epoche ab; jede weitere Epoche wiederholt dieselbe (einmal zufällige) Reihenfolge 1:1, was der Yang-Semantik entspricht (1 Epoch = 1 exakter Pass). Kein Fix nötig, solange `n_iter × batch_size == n_labeled_train` gilt. Das Target/Unlabeled-DataLoader (`train_dl_u`) ist davon nicht betroffen — dort wird pro Epoche ein neuer, frisch gemischter Iterator erzeugt (`for batch_u in train_dl_u:`).

45. **`RECORDING_LETTERS`/`RECORDINGS` in `paths.py`: Buchstaben-Kürzel als SSOT für Aufnahme-Metadaten (T1/T2, 19.07.2026).** `RECORDING_LETTERS` (`{Buchstabe: voller Name}`, A=Source, B–G=Targets) ist die Basis; `RECORDINGS` (`{Buchstabe: {name, path, class, mat_path, role}}`) wird daraus abgeleitet — `class` (S/L) aus dem `GMNS`/`GMNL`-Präfix (`_recording_class()`), `role` (`"source"`/`"target"`) aus Buchstabe A vs. B–G, `mat_path` via `find_mat_file()`. `RECORDINGS_BY_NAME` (`{voller Name: Eintrag}`) ist der Reverse-Lookup für Skripte, die mit Namen statt Buchstaben arbeiten (z.B. Domain-Erkennung über `RECORDINGS_BY_NAME[name]['role']`). `letter_to_path(letter)` löst direkt zum Pfad auf; unbekannte Buchstaben werfen `KeyError` mit Klartext-Meldung. Mapping-Tabelle: siehe [Recording Letter Mapping](#recording-letter-mapping-t1t7).

46. **`SOURCE_RECORDING`/`TARGET_RECORDINGS` existieren seit T3 (19.07.2026) nicht mehr — vollständig durch `RECORDINGS`/`ALL_RECORDINGS` ersetzt, keine deprecated Views.** `ALL_RECORDINGS` (Namensliste, Source zuerst dann Targets, abgeleitet aus `RECORDINGS`) ersetzt das vormals 4× duplizierte lokale `_ALL_RECORDINGS`-Pattern in `aggregate_yang.py`, `aggregate_ouellet.py`, `plot_results.py`, `confirm_crop_all.py`. Domain-/Source-Erkennung (vormals `rec == SOURCE_RECORDING`) läuft jetzt über `RECORDINGS_BY_NAME[rec]['role'] == 'source'` (`plot_results.py`, `validierung_drei_methoden.py`, DD#39). `run_yang_eval.py` iteriert direkt über `RECORDINGS.values()` (ein gemeinsamer Loop für K1 Source + K3 Targets statt vormals zwei getrennten Codepfaden).

47. **`run.py` `--mode apmt/wsmt`: `--source`/`--target` (Buchstaben, T4, 19.07.2026) ersetzen `--source_recording`/`--target_recording` für diese Modi.** `--source_recording` bleibt ausschließlich für `--mode supervised` gültig. `experiment_name` trägt für apmt/wsmt zusätzlich die Source/Target-Buchstaben: `f"{arch}_{mode}/{source}_nach_{target}"` → `experiments/sam_unet_apmt/A_nach_B/run<k>_seed<s>/` (verhindert Kollisionen zwischen mehreren Transfer-Tasks mit unterschiedlichem Target; ergänzt das Pfadschema aus DD#20). `resolve_source_dir(args)` in `run.py` kapselt die modusabhängige Pfad-Auflösung (supervised: `BASE_TIF_DIR / args.source_recording`; apmt/wsmt: `RECORDINGS[args.source]['path']`, `None` bei fehlendem/unbekanntem Buchstaben) — wird sowohl von `main()` (Crop-Konfiguration) als auch von `test_run.py` genutzt.

48. **`write_run_config()` (`training_utils.py`, T5, 19.07.2026) schreibt eine menschenlesbare `config.json` in jeden Run-Ordner.** Serialisiert die komplette `TrainConfig`-Instanz per `dataclasses.asdict()` (funktioniert für beide `TrainConfig`-Varianten: supervised aus `pipeline/training.py` und APMT/WSMT aus `config.py`; `Path`-Felder werden über `json.dump(..., default=str)` serialisiert). `mode` wird immer explizit gesetzt/überschrieben, da die supervised-`TrainConfig` kein eigenes `mode`-Feld besitzt. `run_supervised()` schreibt direkt nach `cfg`-Erstellung (mit `extra={'source_recording': ...}`, da das dort kein Dataclass-Feld ist); `run_apmt()` schreibt NACH `validate_apmt_preconditions()`, damit der Snapshot den tatsächlich ermittelten `eval_mode` zeigt statt nur den Dataclass-Default. Zielordner: `cfg.checkpoint_dir.parent` (der Run-Ordner selbst, nicht `checkpoints/`).

49. **`get_transfer_output_dir(source_letter, target_letter)` (`paths.py`, T6, 19.07.2026) ist der zentrale Pfad-Helfer für APMT-Transfer-Task-Ergebnisse.** Löst zu `MASK_DIR/Transfer_Aufgaben/<SOURCE>_nach_<TARGET>/` auf (Buchstaben aus `RECORDINGS`, `KeyError` bei unbekanntem Buchstaben). `mittelpunkt_csv.py` erhält `--source`/`--target` (müssen zusammen angegeben werden, sonst `ValueError`) und routet die Per-Frame-CSV dann nach `{transfer_dir}/{Buchstabe}_{method}_run_{run_index}.csv` statt nach `MASK_DIR/<aufnahme>/...` — `out_dir` (für `metadata.csv`/`crop_config.json`) bleibt davon unberührt, nur das Ziel der Ergebnis-CSV wechselt. `evaluate.py` liefert `SUMMARY_COLS` + `append_summary_row()` (Format identisch zu `run_yang_eval.py`s Summary, DD#43) für die wachsende `eval_summary_{source}_nach_{target}.csv`; das automatische Aufrufen dieser Funktion nach einem APMT-Run ist noch **nicht** verdrahtet — das ist Teil des offenen TODOs "APMT-Eval-Runner fehlt" (Pendant zu `run_yang_eval.py` für APMT-Checkpoints).

50. **Finale Segmentierungsmaske wird per Arg-Max über die 2 Ausgabekanäle bestimmt, nicht per festem 0.5-Threshold auf dem Käfig-Kanal (20.07.2026, Korrektur vorheriger Praxis).** `SAMUNet.forward()` liefert pro Kanal unabhängige Sigmoid-Werte (DD#33) — `(cage_prob > 0.5)` ignorierte dabei den Hintergrund-Kanal vollständig. Korrekt: `pred.argmax(dim=1)` vergleicht beide Kanäle pixelweise; da Sigmoid streng monoton ist, liefert das dasselbe Ergebnis wie Arg-Max auf den rohen Logits oder auf softmax-normierten Werten (Algorithm 1, `training_apmt.py` Gl. 16 `yhat = argmax(q, dim=1)`) — kein separater Softmax-Schritt nötig. Umgesetzt in: `mittelpunkt_csv.py::run_inference()`, `evaluate.py::evaluate_model()` + `evaluate_recording_cross_domain()`, `training.py::validate_one_epoch()`, `training_apmt.py::_validate_model()`, `tools/visualisierung.py`, `tools/analyze_inference_ellipsefit.py`. Der dadurch funktionslos gewordene `threshold`-Parameter (inkl. CLI-Flag `--threshold` in `mittelpunkt_csv.py`) wurde komplett entfernt statt nur ungenutzt belassen. **Unberührt:** `training_utils.py::compute_seg_loss()` (BCE+Dice rechnet weiterhin auf dem kontinuierlichen Sigmoid-Kanal `pred[:, 1, :, :]`, nie auf der binarisierten Maske) und die Pseudo-Label-Generierung in `training_apmt.py` (nutzte bereits vorher `argmax` auf softmax-normierten Werten mit adaptivem `τ^c_t`-Confidence-Gating, DD#33/#7 — ein separater Mechanismus, keine einfache Maskenbinarisierung). Kein Einfluss auf Modellgewichte oder bereits trainierte Checkpoints, da alle betroffenen Stellen unter `@torch.no_grad()`/`model.eval()` liegen — Arg-Max ist zudem nicht differenzierbar und fließt nirgends in `.backward()` ein.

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