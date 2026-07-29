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

 **ToDos Mixed Ansatz**

**MIXED-ANSATZ: Stabilitäts-Kontrollexperiment über alle Aufnahmen**
--------------------------------------------------------------
- [ ] **T11: Aufnahmen-Registry** – `aufnahmen_registry.csv` für alle 16 Aufnahmen; erweitert RECORDINGS in paths.py, dokumentiert Original-mat-Zuordnung.
- [ ] **T12: mat-Validierungs-Gate** – Zhou-Parameter- + Plausibilitätscheck (tif-Anzahl vs. mat-Einträge) via EvalParams.from_mat(); schreibt valide-Flag in Registry. Pflicht vor jedem Split.
- [ ] **T13: paths.py Konvention** – get_aufnahme(kurz_id): tif nur aus Aufnahme-Ordner, mat nur aus mat/{name}.mat; Registry-basiert.
- [ ] **T14: datensplit.py** – Strategy-Pattern (split_transfer, split_mixed) als Wrapper um select_frames()/select_target_split() (DD#54); materialisiert Splits + split_manifest.csv.
- [ ] **T15: Training auf materialisierten Split umstellen** – training_apmt.py konsumiert Split-Ordner statt Laufzeit-Selektion; Regressionscheck gegen T10-Dateilisten; DD#58-Sync aller Downstream-Konsumenten auf Manifest.
- [ ] **T16: Val-Monitoring + zentrale Zentrums-Funktion** – Mittelpunktabweichung pro Epoche als zweite TensorBoard-Kurve; Checkpoint-Kriterium bleibt Val-IoU; eine mask_to_center()-Implementierung für Val/Test/Supervised/APMT.
- [ ] **T17: Supervised SAM-UNet auf Split-Kontrakt** – konsumiert denselben materialisierten Split, identische Checkpoint-Selektion und Monitoring wie APMT (Ablation-Fairness).
- [ ] **T18: Test-Auswertung per Aufnahme + APMT-Eval-Runner** – Mittelpunktabweichung vs. Holland auf Test-Rest, per Kurz-ID aufgeschlüsselt; führt den bestehenden offenen TODO „APMT-Eval-Runner fehlt" mit aus.

- [ ] **APMT-Eval-Runner fehlt** – `run.py:run_apmt()` ruft nach dem Training (anders als `run_supervised()`) keine CSV-Export/Auswertung auf. Es gibt noch kein Pendant zu `run_yang_eval.py` für APMT-Checkpoints, das systematisch `mittelpunkt_csv.py --method apmt --eval_frame_set @target_test_split` für alle Target-Aufnahmen aufruft. Bis dahin ist `self.target_test_image_ids` (aus `training_apmt.py`) nur manuell nutzbar. DEFERRED analog zu APMT allgemein (bis Christiane).


**YANG-REPRODUKTION: APMT auf Yangs Originalsetup umstellen**
--------------------------------------------------------------
- [ ] **T10: 4 Runs konfigurieren und starten** – Konfiguriert + gestartet (`--experiment_tag yang_repro`, DD#57): A→B seed1 läuft (Epoche ~414/600 zum Zeitpunkt der Archivierung 28.07.2026), A→B seed2 / B→A seed1 / B→A seed2 folgen sequentiell danach (verkettet, brechen bei Fehler ab statt weiterzulaufen). Noch nicht abgeschlossen — Status in `Yang_Algorithmus/experiments/sam_unet_apmt_yang_repro/logs/_chain.log`.


---
### T11: Aufnahmen-Registry
Problem: 16 Aufnahme-Ordner mit uneinheitlicher Historie; mat-Dateien wurden
      manuell nach mat/{aufnahme_name}.mat kopiert+umbenannt. Zuordnung
      Original ↔ Kurz-ID existiert nur implizit. paths.py hat bereits ein
      RECORDINGS-Mapping (DD#49) – Registry muss es erweitern, nicht duplizieren.
Task: aufnahmen_registry.csv unter /Ausgewertete_Bilder/ mit Spalten:
      kurz_id, original_ordner, original_mat_filename, mat_pfad,
      n_frames_tif, valide (leer, befüllt T12), kommentar.
      Für Ordner mit noch vorhandenem /Evaluation/Data/: Original-mat-Namen
      per Skript rekonstruieren (Abgleich Dateigröße/Hash gegen mat/-Kopie);
      Rest manuell nachtragen (User). RECORDINGS aus der Registry ableiten
      oder konsistent halten – eine Wahrheitsquelle, kein Parallelbestand.
Affected files: neu: aufnahmen_registry.csv, build_registry.py; paths.py (RECORDINGS)
Test: 16 Zeilen; jede mat_pfad-Datei existiert; keine kurz_id doppelt;
      RECORDINGS und Registry widerspruchsfrei.

---

### T12: mat-Validierungs-Gate
Problem: mat-Dateien wurden manuell umbenannt – eine Vertauschung crasht
      nicht, sondern erzeugt still falsche Labels, die als „instabile
      Betriebsbedingung" fehlinterpretiert würden. Zhou-Parameter-Vorhandensein
      über alle 16 Ordner ungeprüft.
Task: validate_mat.py, pro Registry-Eintrag: (a) mat ladbar via
      EvalParams.from_mat() (NIE mat_loader.py direkt – Do-NOT-Regel),
      (b) Zhou-Parameter vorhanden, (c) Plausibilität: Anzahl tif-Frames
      vs. Anzahl mat-Einträge (Toleranzregel explizit definieren und
      dokumentieren). Ergebnis → Spalte valide. datensplit.py konsumiert
      ausschließlich valide==True; n dynamisch abgeleitet.
      Harter Gate: Split-Erzeugung verweigert Lauf bei fehlendem/veraltetem
      Validierungsergebnis.
Affected files: neu: validate_mat.py; schreibt aufnahmen_registry.csv
Test: Läuft über alle 16 Ordner ohne Crash; Testfall mit bewusst
      vertauschter mat-Datei wird als invalide erkannt.

---

### T13: paths.py auf flache Konvention umstellen
Problem: Bisherige Pfadlogik erwartet teils Aufnahme_Ordner/Evaluation/Data/;
      Struktur existiert nicht überall. Neue Struktur: tif direkt im
      Aufnahme-Ordner, mat unter mat/{aufnahme_name}.mat.
Task: get_aufnahme(kurz_id) → (frames_dir, mat_path), Registry-basiert.
      Frames-Listing filtert strikt auf *.tif, ignoriert Unterordner/
      Fremddateien ohne Fehler. Alte Evaluation/Data-Pfadlogik deprecaten.
      Keine hartkodierten Pfade außerhalb paths.py (Do-NOT-Regel).
Affected files: paths.py
Test: Jede valide kurz_id liefert existierende Pfade; Ordner mit
      Rest-Unterordnern liefern korrekte tif-Liste.

---

### T14: datensplit.py mit Strategy-Pattern
Problem: Zwei Experimente (Transfer, Mixed) mit identischem Trainingssetup,
      unterschiedlicher Dateiselektion. Selektion darf nicht im Training
      leben; Ablation braucht beweisbar identische Daten. DD#54 verbietet
      einen dritten RNG-Mechanismus.
Task: datensplit.py:
      - EINHEITLICHER Mechanismus: ausschließlich select_frames()/
        select_target_split() (DD#54, choice-basiert). split_dataset()
        für neue Splits deprecated (Kommentar im Code + DD-Eintrag bei
        Archivierung).
      - split_transfer(source_id, target_id, seed): ruft bestehende
        Funktionen mit identischen Parametern wie training_apmt.py auf
        → bit-identisch zu T10-Läufen.
      - split_mixed(seed): pro validem Ordner dieselben Primitiven;
        Quoten als absolute Zahlen pro Ordner (n=16: 4 Source / 63 Target /
        2 Val, Rest → Test → 64/1008/32 gesamt). Disjunktheit strukturell
        (eine Ordnung pro Ordner, Rollen als disjunkte Slices) +
        assert_disjoint-Prüfung analog DD#55 über alle vier Rollen.
      - Bad-Frame-Filterung (bestehende Funktion) VOR Selektion.
      - Masken-Generierung (bestehende generische Funktion) für Source+Val.
      - materialize(): Kopie mit Herkunfts-Prefix ({kurz_id}_frame_{nr}.tif),
        Output-Kontrakt: out_dir/source/ (Frames+Masken), target/ (Frames),
        val/ (Frames+Masken), test/ als Manifest-Referenzen (kein
        Massenkopieren); split_manifest.csv: original_pfad, kurz_id, rolle,
        neuer_name, seed, strategie.
      - frame_selection_seed=42 fest je Experiment; Trainings-Seed separat.
Affected files: neu: datensplit.py; nutzt paths.py, Registry,
      Filter-/Maskenfunktionen, select_frames()/select_target_split()
Test: Zwei Läufe gleicher Seed → identisches Manifest (Diff leer);
      kein Frame in zwei Rollen; Mixed liefert exakt 64/1008/32 bei n=16;
      split_transfer-Manifest == Dateilisten eines T10-Laufs bei
      gleichem Seed.

---

### T15: training_apmt.py auf materialisierten Split + DD#58-Sync
Problem: training_apmt.py selektiert Frames zur Laufzeit
      (build_source_train_loader/build_target_val_loader, DD#51/52).
      Mind. 5 Downstream-Konsumenten berechnen den Split unabhängig nach
      (DD#58) – bekannte Leckage-Fehlerklasse. Materialisierter Split
      löst das strukturell: eine Wahrheitsquelle auf Platte.
Task: - training_apmt.py erhält Split-Ordner-Pfad; source/, target/, val/
        werden direkt gelesen, keine zweite Selektionsstufe
        (n_source_frames-Pfad wird obsolet, crop_config-Assert nach
        DD#29/51 beibehalten).
      - DD#58-Merksatz ausführen: grep -rn "train_count=1000\|
        target_test_split\|split_dataset" --include="*.py" . – ALLE
        Treffer (mittelpunkt_csv.py, run_yang_eval.py,
        validierung_drei_methoden.py, diagnose_teacher.py,
        analyze_inference_ellipsefit.py) auf Manifest-Lesen umstellen.
      - Regressionscheck: split_transfer-Dateilisten vs. tatsächliche
        T10-Lauf-Frame-IDs (aus Logs/Config) diffen; Ergebnis in
        claude_log.md. Refactor erst nach bestandenem Check freigegeben.
Affected files: training_apmt.py, datensplit.py, mittelpunkt_csv.py,
      Validierung/run_yang_eval.py, Validierung/validierung_drei_methoden.py,
      diagnose_teacher.py, tools/analyze_inference_ellipsefit.py, claude_log.md
Test: Diff leer; Kurzlauf (wenige Epochen) startet fehlerfrei auf
      materialisiertem Split; grep zeigt keine verbliebene
      Laufzeit-Split-Berechnung in Konsumenten.

---

### T16: Val-Monitoring Mittelpunkt + zentrale mask_to_center()
Problem: Val-IoU zeigt nicht, ob die Zielmetrik (Käfigmittelpunkt, K1)
      sich verbessert. Getrennte Zentrums-Implementierungen würden
      Vergleichbarkeit zerstören (ConvexHull-Bias-Frage offen).
Task: Eine Funktion mask_to_center(pred_mask) → (x, y) an zentraler
      Stelle (evaluate.py oder neu postprocessing.py); bestehende Methode
      beibehalten (argmax-Maske gemäß DD#50 als Input), bewusst einzige
      Austauschstelle für spätere Postprocessing-Iterationen.
      Val-Loop: pro Epoche mittlere Mittelpunktabweichung vs. Holland
      auf Val-Frames als zweite TensorBoard-Kurve.
      Checkpoint-Kriterium bleibt Val-IoU (DD#51-Mechanik unverändert).
      Divergenz beider Kurven = Befund, kein Bug.
Affected files: training_apmt.py (Val-Loop), evaluate.py bzw. neu
      postprocessing.py, training.py (Supervised-Val analog)
Test: TensorBoard zeigt beide Kurven; Val- und Test-Pfad importieren
      dieselbe Funktion (ein Importpfad, grep-verifiziert).

---

### T17: Supervised SAM-UNet auf Split-Kontrakt
Problem: Ablation Supervised vs. APMT nur fair bei identischen Daten,
      identischer Checkpoint-Selektion, identischem Monitoring.
      Bestehendes Supervised-Skript (training.py) nutzt altes Setup
      (get_dataloaders, Source-Val).
Task: Supervised-Training konsumiert denselben materialisierten Split:
      source/ als Training, val/ zur Checkpoint-Selektion via Val-IoU,
      loggt IoU + Mittelpunktabweichung via mask_to_center() (T16).
      Läuft mit denselben Trainings-Seeds wie APMT (inkl. seed2 –
      bekannte Init-Sensitivität mittesten).
Affected files: training.py bzw. Supervised-Pfad in run.py
Test: Supervised- und APMT-Lauf auf demselben Split-Ordner referenzieren
      identische Source-Dateien (Manifest-Abgleich).

---

### T18: Test-Auswertung per Aufnahme + APMT-Eval-Runner
Problem: Kernbefund des Mixed-Experiments ist Stabilität über
      Betriebsbedingungen – Aggregate verdecken einbrechende Ordner.
      Holland ist auf Bad Frames selbst fehlzentriert. Zudem existiert
      der offene TODO „APMT-Eval-Runner fehlt" (kein Pendant zu
      run_yang_eval.py für APMT-Checkpoints) – wird hier miterledigt.
Task: Eval-Runner für APMT-Checkpoints (Pendant zu run_yang_eval.py,
      nutzt SUMMARY_COLS/append_summary_row aus evaluate.py, DD#49):
      Mittelpunktabweichung Prediction vs. Holland auf Test-Frames aus
      split_manifest.csv, Bad Frames ausgeschlossen (Anzahl pro Ordner
      dokumentiert). Ausgabe: pro kurz_id Median/Mittel/Max + Verteilung,
      Gesamtaggregat, Delta Supervised vs. APMT pro Ordner.
      Diagnose-Entscheidungsdiagramm im Log referenzieren:
      Kollaps trotz Mixed → APMT-Mechanik; kein Kollaps + gute Werte →
      Transfer-Setting war Ursache; kein Kollaps, Supervised gleichauf →
      Mean-Teacher trägt nichts bei.
Affected files: evaluate.py, neu: run_apmt_eval.py (o.ä.),
      Validierung/validierung.py
Test: Für jeden validen Ordner eine Ergebniszeile; ausgewertete Frames +
      ausgeschlossene Bad Frames = Test-Gesamtzahl laut Manifest.

---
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
│   ├── config.py                   # TrainConfig (APMT-erweitert): mode, alpha_ema, source/target_recording, eval_mode, n_source_frames/n_target_val_frames/frame_selection_seed (T3–T5)
│   ├── run.py                      # Entry point: supervised→pipeline.training / apmt→pipeline.training_apmt; --experiment_tag (T10)
│   ├── checkpoints/                # LEGACY Fallback-Default (CHECK_POINT_PATH, paths.py) – aktuell leer; echte Checkpoints liegen unter experiments/ (DD#20/47/57)
│   ├── experiments/                 # Trainings-Output je Lauf (DD#20/47/48/57): <arch>_<mode>[_<tag>]/[<source>_nach_<target>/]run<k>_seed<s>/{checkpoints,runs,config.json}
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── mask_generator.py       # Phase 0: Holland .mat → binary ring masks + metadata.csv
│   │   ├── dataset.py              # Phase 1: CageBearingDataset + UnlabeledCageDataset + split_dataset + get_dataloaders (Source-Legacy-Split)
│   │   ├── model.py                # Phase 2: SAMUNet (use_sam Flag) + MeanTeacherWrapper (EMA)
│   │   ├── training.py             # Phase 3 (supervised): SGD + cosine LR + BCE+Dice loss
│   │   ├── training_utils.py       # Shared: compute_seg_loss, cosine_lr, Checkpoint-I/O, write_run_config (T-APMT-05, DD#48)
│   │   ├── training_apmt.py        # Phase 3 (APMT/WSMT): APMTTrainer, Algorithm 1, Augmentation, build_source_train_loader/build_target_val_loader, select_frames/select_target_split, assert_disjoint_train_val (T1–T6, DD#51/#52/#54/#55)
│   │   ├── evaluate.py             # Phase 4: Acc/Prec/Recall/F1/IoU + centroid deviation
│   │   └── centroid.py             # Phase 5: Mask → ring contour (convex hull) → ellipse fit (cv2.fitEllipseDirect) → centroid
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── crop_selector.py        # CropSelector GUI + CropManager + confirm_crop + load_crop_for_recording
│   │   ├── confirm_crop_all.py     # B1: Batch-Crop-Bestätigung für alle 7 Aufnahmen
│   │   ├── mittelpunkt_csv.py      # General inference: any recording → CSV; APMT Teacher + supervised compat; _get_test_split_frames (K1) + _get_target_test_split_frames (K3, DD#58)
│   │   ├── visualisierung.py       # Checkpoint → prediction vs GT (APMT + supervised)
│   │   ├── diagnose_teacher.py     # DIAG-1: APMT-Teacher Pseudo-Label-Diagnostik (tau_c, Precision/Recall, valid_ratio) → CSV je Checkpoint-Epoche
│   │   ├── analyze_apmt_adaptation.py    # Reine Diagnostik: Teacher-Konfidenz/tau_c/KL-Gewichte auf Target (kein pytest)
│   │   ├── analyze_inference_ellipsefit.py # Reine Diagnostik: Teacher-Segmentierung + Ellipsenfit-Visualisierung auf @test_split/@target_test_split (kein pytest)
│   │   └── debug_teacher_heatmap.py      # Reine Diagnostik: rohe Teacher-Wahrscheinlichkeitskarte (Teacher-Kollaps-Check, kein pytest)
│   ├── tests/
│   │   ├── __init__.py
│   │   ├── test_config.py          # Unit tests: TrainConfig APMT-Felder + Validierung
│   │   ├── test_dataset.py         # Unit tests: CageBearingDataset + UnlabeledCageDataset
│   │   ├── test_deviation_mm.py    # Unit tests: Centroid-Abweichung [mm] Holland/Yang/Ouellet – konsistente mm-Werte über alle 3 Methoden
│   │   ├── test_model.py           # Unit tests: SAMUNet shapes + gradients + MeanTeacherWrapper
│   │   ├── test_training_utils.py  # Unit tests: compute_seg_loss, cosine_lr, Checkpoint-I/O
│   │   ├── test_training_apmt.py   # Unit tests: APMTTrainer Augmentation + Threshold + Loss + Loader-Builder (T1–T8)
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
    ├── validierung_drei_methoden.py    # 3-method: Holland vs Ouellet vs Yang; get_canonical_test_fnrs (DD#39/#58)
    ├── run_yang_eval.py                # B5: Eval-Runner alle 7 Aufnahmen pro Lauf → yang_eval_summary_run{k}.csv (--method sup/apmt, DD#43)
    ├── aggregate_yang.py                # B5: Aggregation Yang-Läufe → yang_bewertungsmatrix[_apmt].csv
    ├── aggregate_ouellet.py             # Aggregation Ouellet-Ergebnisse → ouellet_bewertungsmatrix.csv (deterministisch, kein Multi-Run)
    └── plot_results.py                  # Ergebnisvisualisierung Yang vs. Ouellet vs. Holland (liest _apmt-Tag noch nicht, DD#43)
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

### Yang_Algorithmus – supervised (Baseline)

```
evalParam.mat + ergebnis.csv  →  mask_generator.py
    ↓ writes
MASK_DIR/<aufnahme>/masks/*.png  +  metadata.csv

TIF images (BASE_TIF_DIR/<aufnahme>/)  +  metadata.csv
    ↓  dataset.py (CageBearingDataset)
[image tensor, mask tensor, centroid]  →  training.py  →  experiments/sam_unet_supervised/run<k>_seed<s>/checkpoints/best_model.pt
    ↓  evaluate.py
metrics dict  +  {aufnahme}_sup_run_{k}.csv  (via mittelpunkt_csv.py, DD#35)
    ↓  Validierung/validierung_drei_methoden.py
3-method comparison plots (.svg)
```

### Yang_Algorithmus – APMT/WSMT (T1–T10, Yang-Reproduktion)

```
Source-TIF (BASE_TIF_DIR/<source>/) + metadata.csv
    ↓  training_apmt.py::build_source_train_loader()  (DD#52)
    │     n_source_frames=None → get_dataloaders()/split_dataset() (Legacy, DD#3)
    │     n_source_frames=60   → select_frames()/frame_selection_seed (DD#54, Yang-Setup)
    ↓
train_dl_l (gelabelt, augmentiert)

Target-TIF (BASE_TIF_DIR/<target>/) + metadata.csv
    ↓  training_apmt.py::build_target_val_loader()  (DD#51)
    │     select_target_split(train_count=1000, val_count=n_target_val_frames,
    │                         seed=frame_selection_seed)  (DD#54)
    │     assert_disjoint_train_val()  (DD#55, Data-Leakage-Guard)
    ↓
train (→ UnlabeledCageDataset via allowed_stems, ungelabelt)
val_dl (gelabelt, für Best-Model-Selection in _run_loop())
test (→ self.target_test_image_ids, für spätere K3-Auswertung zurückgehalten)

train_dl_l + train_dl_u + val_dl
    ↓  APMTTrainer._run_loop()  (Algorithm 1)
    │     Best-Model: JEDE Epoche bei Teacher-IoU-Verbesserung (DD#56)
    │     Periodisch: alle save_every_n Epochen (DD#40, Default 10)
    ↓
experiments/<arch>_apmt[_<tag>]/<source>_nach_<target>/run<k>_seed<s>/
    checkpoints/{best_model.pt, checkpoint_epoch_NNNN.pt}  +  config.json  (DD#48, #57)

    ↓  diagnose_teacher.py (Pseudo-Label-Diagnostik, kein pytest)      → diagnose_teacher.csv
    ↓  mittelpunkt_csv.py --method apmt --eval_frame_set @target_test_split (DD#38/#58)
       (nutzt _get_target_test_split_frames(), select_target_split() – identisch zum Trainings-Split)
    ↓
{aufnahme}_apmt_run_{k}.csv
    ↓  Validierung/run_yang_eval.py --method apmt
eval_summary CSVs (K1 Source + K3 Target)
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

# Step 1–4: Train + evaluate (APMT/WSMT) – --source/--target sind Buchstaben-Kürzel (DD#45/#47),
# NICHT --source_recording/--target_recording (die gelten nur für --mode supervised, DD#47):
python -m Yang_Algorithmus.run --mode apmt --source A --target B --epochs 100 --skip-crop-confirm

# Yang-Reproduktion (T1–T10, 600 Epochen, Yangs Originalsetup): 4 Runs, je Source→Target x 2 Seeds.
# --experiment_tag trennt diese Run-Familie von evtl. vorhandenen anderen Läufen desselben
# Source/Target-Paars (DD#57). --resume NICHT setzen (from-scratch Training, DD#7/#47).
python -m Yang_Algorithmus.run --mode apmt --source A --target B --n_source_frames 60 --n_target_val_frames 30 --epochs 600 --batch_size 2 --init_seed 1 --run_index 1 --experiment_tag yang_repro --skip-crop-confirm
python -m Yang_Algorithmus.run --mode apmt --source A --target B --n_source_frames 60 --n_target_val_frames 30 --epochs 600 --batch_size 2 --init_seed 2 --run_index 2 --experiment_tag yang_repro --skip-crop-confirm
python -m Yang_Algorithmus.run --mode apmt --source B --target A --n_source_frames 60 --n_target_val_frames 30 --epochs 600 --batch_size 2 --init_seed 1 --run_index 1 --experiment_tag yang_repro --skip-crop-confirm
python -m Yang_Algorithmus.run --mode apmt --source B --target A --n_source_frames 60 --n_target_val_frames 30 --epochs 600 --batch_size 2 --init_seed 2 --run_index 2 --experiment_tag yang_repro --skip-crop-confirm
# Ausgabe je Lauf: Yang_Algorithmus/experiments/sam_unet_apmt_yang_repro/<source>_nach_<target>/run<k>_seed<s>/
# frame_selection_seed (DD#54) nutzt den TrainConfig-Default 42 – kein CLI-Flag nötig, sofern unveraendert.

# APMT-Teacher-Diagnostik (DIAG-1, kein pytest) – Epochen an checkpoint_every anpassen (DD#40):
python -m Yang_Algorithmus.tools.diagnose_teacher --run_dir Yang_Algorithmus/experiments/sam_unet_apmt_yang_repro/A_nach_B/run1_seed1 --target_tif_dir "D:/Masterthesis/Ausgewertete_Bilder/GMNS_mit ZhouWerten/GMNS_6_5k_127N_noAir_norattle_001_OK" --epochs 10 100 300 600
# Output: <run_dir>/diagnose_teacher.csv

# Export centroids CSV (B4: --recording überspringt Dialog; --eval_frame_set filtert frame_nrs)
# --method und --run_index sind Pflicht (DD#35); Ausgabe: {Aufnahme}_{method}_run_{run_index}.csv
# K1 – Source, nur Test-Split (DD#3: Rest nach train_count=900 + 15% Val):
python -m Yang_Algorithmus.tools.mittelpunkt_csv --checkpoint Yang_Algorithmus/experiments/sam_unet_supervised/run1_seed1/checkpoints/best_model.pt --recording GMNL_127N_6-5k_noAir_001_OK --method sup --run_index 1 --eval_frame_set @test_split --skip-crop-confirm
# K3 – Target (alle validen Frames, kein eval_frame_set):
python -m Yang_Algorithmus.tools.mittelpunkt_csv --checkpoint Yang_Algorithmus/experiments/sam_unet_supervised/run1_seed1/checkpoints/best_model.pt --recording GMNS_6_5k_127N_noAir_norattle_001_OK --method sup --run_index 1 --skip-crop-confirm
# K3 – Target, APMT-Checkpoint (--eval_frame_set @target_test_split zwingend, DD#38/#58 – sonst Leckage):
python -m Yang_Algorithmus.tools.mittelpunkt_csv --checkpoint Yang_Algorithmus/experiments/sam_unet_apmt_yang_repro/A_nach_B/run1_seed1/checkpoints/best_model.pt --recording GMNS_6_5k_127N_noAir_norattle_001_OK --method apmt --run_index 1 --eval_frame_set @target_test_split --skip-crop-confirm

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

3. **Fixed-frame split (ersetzt 75/15/10%-Split, revidiert 18.07.2026, Target-Semantik korrigiert 18.07.2026, Target-APMT-Split erneut revidiert 28.07.2026 — Yang-Reproduktion T1/T2, siehe DD#51).** Source supervised: 900 train, ~195 eval (15% der validen Gesamt-Frames), Rest Test — via `split_dataset()`/`get_dataloaders()`, unverändert. Source APMT: identisch zu supervised, sofern `n_source_frames=None` (Legacy-Pfad); für die Yang-Reproduktion (`n_source_frames=60`) siehe DD#52. **Target APMT (revidiert 28.07.2026):** 1000 Train / 30 Val / Rest Test — der Val-Split wird seit T1 doch benötigt, weil die Best-Model-Selection (Teacher-IoU) jetzt auf Target statt Source läuft (DD#51); die ursprüngliche Begründung „kein Val-Split ohne Early-Stopping/Tuning" gilt für diesen Anwendungsfall nicht mehr (Val dient hier der Checkpoint-Selection, nicht Hyperparameter-Tuning). Berechnet über `select_target_split()` (DD#51/#54), **nicht mehr** über `split_dataset()` — beide RNG-Verfahren liefern bei identischem Seed-Wert unterschiedliche Permutationen (DD#54). `split_seed=42` bleibt FIX über alle Läufe für den Source-Legacy-Pfad; `init_seed` variiert weiterhin pro Lauf (Gewichts-Init + Batch-Shuffle) → mehrere Läufe = identisches Testset, verschiedene Init, misst Reproduzierbarkeit, nicht Split-Varianz. Begründung Source-900: Vergleichbarkeit über Aufnahmen hinweg — 900 ist konservative Untergrenze, abgeleitet aus der Aufnahme mit den meisten ungültigen Frames/Maskenproblemen. Verworfene Alternativen: reiner Prozentsplit (inkonsistente absolute Frame-Zahlen über Experimente hinweg).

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

37. **`training_apmt.py` Source/Target-DataLoader-Verdrahtung (revidiert 28.07.2026 im Rahmen der Yang-Reproduktion T1–T5; ersetzt die ursprüngliche `split_dataset()`-basierte Fassung vom 18.07.2026).** `APMTTrainer.train()` baut Source-Train über `build_source_train_loader()` (DD#52) und Target-Train/Val/Test über `build_target_val_loader()` (DD#51) auf. Der Target-Split läuft seit T5 über `select_target_split()` (DD#54, `frame_selection_seed`) statt `split_dataset()`/`split_seed` — **`np.random.default_rng(seed).permutation(n)` und `.choice(n, size=n, replace=False)` liefern bei identischem Seed-Wert unterschiedliche Permutationen** (empirisch verifiziert bei T9), die beiden Ansätze sind NICHT austauschbar. Jeder Downstream-Code, der den Target-Split von `training_apmt.py` reproduzieren muss (K3-Auswertung, Diagnostik), MUSS `select_target_split()` verwenden — siehe DD#58 für die beim Archive-Audit gefundenen betroffenen Call-Sites und den Bugfix. `UnlabeledCageDataset` erhält weiterhin nur die Trainings-Stems über `allowed_stems`; `self.target_test_image_ids` (image_id-Strings, keine frame_nrs) bleibt für spätere Auswertung erhalten. Source-Split nutzt weiterhin `cfg.split_seed` — **nicht** `cfg.init_seed` (Bugfix vom 18.07.2026: hätte sonst pro Lauf einen anderen Testsplit erzeugt, Verstoß gegen die DD#3-Invariante „split_seed FIX über alle Läufe").

38. **`mittelpunkt_csv.py`: `--eval_frame_set` unterstützt `@test_split` (K1 Source) und `@target_test_split` (K3 Target/APMT), 18.07.2026 (Split-Algorithmus für Target revidiert 28.07.2026, DD#58).** `@test_split` ruft `_get_test_split_frames()` auf (Source-Default 900/0.10, `split_dataset()`/`split_seed`, unverändert). `@target_test_split` ruft seit dem Archive-Audit `_get_target_test_split_frames()` auf (`select_target_split()`/`frame_selection_seed`, train_count=1000/val_count=30, DD#51/#54/#58) — berechnet exakt denselben Split, den `training_apmt.py::build_target_val_loader()` beim Training zurückhält (`self.target_test_image_ids`) — gedacht für die Auswertung von **APMT-Checkpoints**. **Nicht verwenden für die supervised-Baseline-Cross-Domain-Eval** (`run_yang_eval.py`s K3): der supervised Checkpoint sieht nie Target-Daten, dort bleibt `eval_frame_set=None` (alle validen Frames) korrekt — keine Leckage-Gefahr, da keine Trainingsberührung.

39. **`validierung_drei_methoden.py`: `get_canonical_test_fnrs(mat_path)` filtert Ouellet+Yang-CSV vor dem Plot auf denselben Test-Split (18.07.2026, Source/Target-Erkennung aktualisiert 19.07.2026 nach T3).** Leitet die Aufnahme automatisch aus dem `.mat`-Pfad ab (`<recording_dir>/Evaluation/Data/*.mat`, DD#22-Konvention — kein zusätzliches GUI-Feld nötig, robuster als manuelle Ordnerauswahl im Batch-Modus). Erkennt Source/Target via `paths.RECORDINGS_BY_NAME[name]['role']` (DD#45/#46; ersetzt das seit T3 entfernte `paths.SOURCE_RECORDING`/`TARGET_RECORDINGS`) und ruft `mittelpunkt_csv._get_test_split_frames()` mit den passenden Parametern auf. Filtert `ouellet_df`/`yang_df` per `frame_nr`-Zugehörigkeit VOR `build_aligned_arrays()`. Unbekannte Aufnahme oder fehlende `metadata.csv` → Warnung, kein Filtern (Fallback: CSVs unverändert wie übergeben).

40. **`TrainConfig` (config.py, mode=apmt/wsmt) Epoch/Iteration-Defaults 1:1 zu Yang (18.07.2026).** `batch_size=4`, `n_iter=225` (= `n_labeled_train/batch_size` bei `n_labeled_train=900`, konservativer Sicherheitswert nach Abzug invalider/Masken-Problem-Frames), `epochs=80` (= 18000/225; 18000 = Yangs Gesamt-Iterationsbudget `n_iter=30 × epochs=600` bei Yangs `n_labeled=60`). Dadurch entspricht ein "Epoch" — wie bei Yang — exakt einem vollständigen Pass durch die gelabelten Trainingsdaten (900/4 = 225, kein Rest). `save_every_n=5` (statt 10) für feinere Checkpoint-Granularität bei nur 80 Epochs (16 Snapshots ≈ 425 MB, gegenüber 8 Snapshots bei `save_every_n=10`). Gilt nur für `config.py`s `TrainConfig` (APMT/WSMT) — die separate `TrainConfig` in `pipeline/training.py` (Supervised, Default `epochs=200`) ist davon unberührt. **Default revidiert 5→10 (T7, 28.07.2026):** der Yang-Reproduktions-Umfang (T10, 600 statt 80 Epochen) ist jetzt der relevante Referenzfall — 60 Snapshots bei 600 Epochen statt vormals 16 bei 80. Kein separates `checkpoint_every`-Feld eingeführt, da `save_every_n` bereits exakt diese Funktion erfüllt (bereits vor T7 in `_run_loop()` verdrahtet).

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

### Yang-Reproduktion (T1–T10, 28.07.2026)

51. **`build_target_val_loader()` (T1/T2) ist der alleinige Verdrahtungspunkt für Target-Train/Val/Test in `training_apmt.py`.** Ersetzt die frühere direkte `split_dataset()`-Verwendung in `APMTTrainer.train()` (vormals DD#37, Stand 18.07.2026). Val-Loader validiert Teacher/Student in `_run_loop()` auf Target-Domain statt Source (Yang-Vorgabe) — `best_teacher_iou`/Best-Model-Selection basiert seither auf Target-Teacher-IoU statt Source-Teacher-IoU. Nutzt `select_target_split()` (DD#54) statt `split_dataset()`. `crop_config` wird per `assert` gegen `target_ds.crop_config` geprüft (verhindert abweichenden Crop zwischen Loadern, DD#29). Rückgabe: `(val_loader, train_sub, val_sub, test_sub)` — `train_sub` liefert `allowed_stems` für `UnlabeledCageDataset`, `test_sub` füllt `self.target_test_image_ids`.

52. **`build_source_train_loader()` + `TrainConfig.n_source_frames` (T3).** `n_source_frames=None` (Default): unverändertes DD#3-Verhalten über `get_dataloaders()` (`train_count=900`, `split_seed`). `n_source_frames=N` (Yang-Vorgabe: 60): exakt N Frames via `select_frames()` (DD#54, `frame_selection_seed`), kein Val/Test-Split auf Source-Seite mehr — Validation läuft ausschließlich auf Target (DD#51). CLI: `--n_source_frames` in `run.py`, Default `None`.

53. **`TrainConfig.n_target_val_frames`, Default 30 (T4).** Steuert `val_count` in `build_target_val_loader()` (DD#51). CLI: `--n_target_val_frames` in `run.py`, Default `None` → TrainConfig-Default 30 (Muster analog DD#41: Argparse-Default `None`, damit kein globaler CLI-Default den TrainConfig-eigenen Default überschreibt).

54. **`select_frames()`/`select_target_split()` (T5) sind die kanonischen Frame-Selektions-Funktionen für Source-`n_source_frames` und Target-Train/Val/Test — NICHT `split_dataset()`.** Eigener `TrainConfig.frame_selection_seed` (Default 42), bewusst entkoppelt von `split_seed`/`init_seed`, damit die Frame-Auswahl unabhängig von künftigen Änderungen an diesen beiden bleibt. Implementierung: `np.random.default_rng(seed).choice(n, size=k, replace=False)`, aufsteigend sortiert (Sortierung wirkt NUR auf die Darstellung, nicht auf die zufällige Auswahl selbst). **Wichtig, nicht austauschbar mit `split_dataset()`:** `rng.permutation(n)` (von `split_dataset()` verwendet) und `rng.choice(n, size=n, replace=False)` (von `select_target_split()` verwendet) liefern bei identischem Seed-Wert unterschiedliche Permutationen (empirisch verifiziert bei T9) — jeder Code, der den Trainings-Split von `training_apmt.py` reproduzieren muss, MUSS `select_target_split()`/`select_frames()` verwenden. Siehe DD#58 für betroffene Call-Sites und den beim Archive-Audit gefundenen Bugfix.

55. **`assert_disjoint_train_val()` (T6) ist ein expliziter Data-Leakage-Guard in `build_target_val_loader()`.** Prüft `set(train_idx) & set(val_idx) == ∅` nach jedem `select_target_split()`-Aufruf — strukturell durch die Permutations-basierte Konstruktion bereits garantiert (beide Gruppen stammen aus disjunkten Positionen derselben Permutation), die Assertion schützt zusätzlich vor künftigen Refactorings, die diese Invariante versehentlich brechen könnten.

56. **Best-Model-Speicherung ist strukturell unabhängig von der periodischen Checkpoint-Frequenz (T8; war bereits vor T8 so implementiert — T8 macht die Garantie explizit und testet sie).** `_run_loop()` prüft `t_m['iou'] > best_teacher_iou` JEDE Epoche (nicht nur an `save_every_n`-Vielfachen, DD#40) — ein Verbesserungs-Peak zwischen zwei regulären Checkpoints geht dadurch nicht verloren.

57. **`run.py --experiment_tag` (T10) erweitert das DD#47-Pfadschema um ein optionales Suffix: `experiments/<arch>_<mode>_<tag>/<source>_nach_<target>/run<k>_seed<s>/`.** Verhindert, dass eine neue Run-Familie (z.B. `yang_repro`, 600 Epochen) denselben `run<k>_seed<s>`-Ordner wie eine bestehende Run-Familie desselben Source/Target-Paars trifft und deren Checkpoints überschreibt (konkret aufgetreten: die alten 80-Epochen-Läufe `A_nach_B/run1_seed1` etc. existierten bereits, bevor die 600-Epochen-Yang-Repro-Läufe gestartet wurden). Ohne `--experiment_tag`: Pfad unverändert wie DD#47.

58. **Jede Änderung an `training_apmt.py`s Target-Split-Algorithmus muss in ALLEN Downstream-Konsumenten synchron nachgezogen werden — Lehre aus dem Archive-Audit vom 28.07.2026.** Der T5-Wechsel von `split_dataset()`/`split_seed` auf `select_target_split()`/`frame_selection_seed` (DD#54) wurde ursprünglich nur in `training_apmt.py` selbst umgesetzt. Beim Audit wurde festgestellt, dass `diagnose_teacher.py` (vor dem T9-Fix), `mittelpunkt_csv.py::_get_test_split_frames()` (Aufrufer von `@target_test_split`), `Validierung/run_yang_eval.py::_get_target_test_split()`, `Validierung/validierung_drei_methoden.py::get_canonical_test_fnrs()` sowie `Yang_Algorithmus/tools/analyze_inference_ellipsefit.py` weiterhin den ALTEN Split berechneten. Da beide RNG-Verfahren bei identischem Seed-Wert unterschiedliche Permutationen liefern (DD#54), wäre eine K3-APMT-Auswertung auf einem Testset gelaufen, das teilweise mit den tatsächlichen Trainingsframes des Teachers überlappt (Leckage). Fix: neue dedizierte Funktion `mittelpunkt_csv._get_target_test_split_frames()` (nutzt `select_target_split()`); alle genannten Call-Sites darauf umgestellt, `_get_test_split_frames()` bleibt unverändert für den Source-Fall (`@test_split`, K1) zuständig. **Merksatz:** Wer `training_apmt.py`s Split-Logik ändert, sollte `grep -rn "train_count=1000\|target_test_split\|split_dataset" --include="*.py" .` über das gesamte Repo laufen lassen, nicht nur `training_apmt.py` selbst patchen.

59. **`Yang_Algorithmus/training_utils.py` (Top-Level-Duplikat von `pipeline/training_utils.py`) wurde beim Archive-Audit vom 28.07.2026 als toter Code identifiziert und gelöscht.** Stammte aus der Zeit vor der Paketrestrukturierung — `pipeline/training_utils.py` ist seither die einzige gültige Version (u.a. mit `write_run_config()`, DD#48, die im Top-Level-Duplikat fehlte). Keine Imports referenzierten die Top-Level-Datei (verifiziert per `grep -rn` über das gesamte Repo); `git log` zeigt keine Änderung seit der Restrukturierung. Ein künftiger Import `from Yang_Algorithmus.training_utils import ...` (ohne `.pipeline.`) ist kein gültiger Pfad mehr.

60. **`run.py` reconfiguriert `sys.stdout`/`sys.stderr` explizit auf UTF-8 beim Modul-Import (gefunden beim T10-Start, 28.07.2026).** Nicht-interaktive/umgeleitete Läufe (`python -m Yang_Algorithmus.run ... > log.txt`, z.B. die verkettete T10-Batch-Ausführung) erben unter Windows sonst `cp1252` als Stream-Encoding statt UTF-8 — die zahlreichen Box-Drawing-Trennzeichen (`'─'*60`) und Umlaute in `run.py`/`training_apmt.py` lösten dann einen sofortigen `UnicodeEncodeError` aus (reproduziert: erster T10-Lauf brach nach 6s ab). Fix: `sys.stdout.reconfigure(encoding='utf-8', errors='replace')` (Python ≥3.7, No-Op falls der Stream bereits UTF-8-fähig ist, z.B. interaktives Terminal mit UTF-8-Codepage) direkt nach den Standard-Imports in `run.py`, vor jedem `print()`.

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