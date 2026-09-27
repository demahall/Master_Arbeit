# claude_log.md – Abgeschlossene Entscheidungen & erledigte Tasks

## Erledigte TODOs

| Task | Abgeschlossen | Details |
|------|--------------|---------|
| **RGB Migration** | Session ~29.05 | `config.py` n_channels=3, `dataset.py`, `model.py` konsistent 3-Kanal |
| **EvalParams Dataclass** | Session ~29.05 | `mat_loader/eval_params.py` mit `EvalParams` + `BearingInfo`; `EvalParams.from_mat(path)` |
| **Dynamic TIF_DIR** | Session ~29.05 | File-Dialog + `get_recording_dir()` / `get_output_dir()` in `paths.py` |
| **Validierung-Scripts nach Root** | Session ~29.05 | Beide Scripts in `Validierung/` auf Root-Ebene; Imports gefixt |
| **Inference Pipeline** | Session ~29.05 | `mittelpunkt_csv.py` → generelles Inference-Script; `InferenceDataset` (ohne Masken); Koordinaten in Original-Bildraum [px] |
| **Frame-Sortierung & Index-Ableitung** | 08.06.2026 | Signed-int frame index per Regex (`-?\d+`) extrahiert, numerisch sortiert; `frame_nr` als primärer Join-Key in allen CSVs; 9 Dateien umgestellt; behebt Bindestrich-Kollisionsbug. Dauerhafte Regel = Design-Entscheidung #15 in CLAUDE.md. Details unten. |
| **Visualisierung_test Erweiterung (Ouellet)** | 08.06.2026 | `show_gradient`, `show_weighted_tangenten_linien`, `show_residuals` implementiert; `test.py` als tkinter-GUI mit Checkbox-Auswahl. Details unten. |
| **NaN/Inf-Filterung mat_loader** | 08.06.2026 | `eval_params.py`: `_filter_invalid_frames()` + `valid_frame_indices` in `EvalParams`; Downstream-Fix in beiden Validierungsskripten. Details unten. |
| **Circle Fit -> Ellipse Fit** | 09.06.2026 | EvalParams/CageEllipse, mask_generator (Ellipsenringe + neues CSV-Schema), beide Validierungsskripte umgestellt. DD #17 in CLAUDE.md. |
| **`checkpoint_path` resume logic** | 11.06.2026 | `__main__` resumet immer von CHECK_POINT_PATH; CLI `--resume` optional. `Path(__file__).parent` statt `Path('./')`. DD #20 in CLAUDE.md. |
| **visualisierung_komplett.py – Holland-Overlay** | 15.06.2026 | `cage_outer` + `cage_inner` (rot BGR) per Frame; mat-Autodetect aus `<tif_dir>/Evaluation/Data/`. DD #21 in CLAUDE.md. |
| **paths.py – Recording-Loader-Helfer** | 15.06.2026 | `find_mat_file()` + `load_mat_from_data_subfolder()` in `paths.py`. DD #22 in CLAUDE.md. |
| **mask_generator.py – Dialog-Konsolidierung** | 15.06.2026 | `get_recording_dir()` als einziger Dialog; `.mat` automatisch via `load_mat_from_data_subfolder()`. DD #23 in CLAUDE.md. |
| **eval_params.py – n_frames_raw** | 15.06.2026 | `EvalParams.n_frames_raw` als int-Feld vor NaN/Inf-Filterung; `n_frames` (Property) bleibt gefiltert. DD #16 in CLAUDE.md. |
| **mat_loader/frame_alignment.py** | 15.06.2026 | `build_frame_alignment`, `build_alignment_from_frame_nrs`, `get_valid_frames`; `mat_loader/__init__.py` exportiert alle drei. DD #24 in CLAUDE.md. Details unten. |
| **Downstream-Skripte auf frame_alignment** | 15.06.2026 | `mask_generator.py`, `visualisierung_komplett.py`, beide `validierung.py` nutzen `build_frame_alignment` / `build_alignment_from_frame_nrs`. |
| **Ausschluss in Trainings-Pipeline absichern** | 16.06.2026 | flag!='OK'-Ausschluss in `dataset.py` verifiziert (1272/1288 Frames GMNL); kein Code-2-Frame in train/val/test. Unicode-Bug (`->`) behoben. |
| **T1** | 22.06.2026 | SpatialAttention auf Gate-Auflösung; α via MaxPool2d(2)+bilinear; F_g=2·F_l |
| **T2** | 22.06.2026 | Encoder Conv→Pool; bn=pool(bottleneck(e4)); FLOPs steigen, Parameter gleich |
| **T3** | 22.06.2026 | Concat in allen 4 Decoder-Stufen auf [e*_att, d*_up] getauscht |
| **T4** | 22.06.2026 | out_conv bias=True explizit gesetzt |
| **T5** | 22.06.2026 | Gap 0.211 M auf up1–4 lokalisiert; submodule_parameter_breakdown() in model.py |
| **T6** | 22.06.2026 | thop: T2=49.5 G > pool→conv=27.7 G; Yangs 16.917 G-Methodik für Thesis klären |
| **T7** | 29.06.2026 | ConvTranspose2d → Upsample+Conv3×3, 2.213M Parameter (+0.3% vs Yang 2.207M) |
| **T7-Validierung** | 29.06.2026 | Parameter-Match 2.213M bestätigt; FLOPs als eigenes TODO ausgelagert |
| **T8a** | 29.06.2026 | CropSelector GUI in crop_selector.py, 2-Klick-OpenCV-Interface |
| **T8b** | 29.06.2026 | Crop-then-resize in dataset.py, pos_weight=1.0, Mittelpunkt-Back-Scaling mit Crop-Offset |
| **T8c** | 29.06.2026 | confirm_crop() in crop_selector.py, --skip-crop-confirm in run.py + mittelpunkt_csv.py |
| **T8d** | 29.06.2026 | Globale crop_config.json mit default+overrides, load_crop_for_recording() als einziger Loader |
| **T-APMT-01** | 29.06.2026 | `MeanTeacherWrapper` in model.py: Student+Teacher EMA-Wrapper mit freeze, `ema_update(step, alpha_ema)` und `forward_student/te... |
| **T-APMT-02** | 29.06.2026 | `use_sam: bool` Flag in `SAMUNet.__init__`: SAM-Gates optional, Plain-U-Net Ablation-Baseline ohne Duplikation |
| **T-APMT-03** | 29.06.2026 | `UnlabeledCageDataset` in dataset.py: TIF-only Dataset ohne Masken für APMT-Target-Domain, gibt bare Tensor zurück |
| **T-APMT-04** | 29.06.2026 | `TrainConfig` in config.py erweitert: mode, APMT-Hyperparameter, source/target_recording, eval_mode, Validierung in `__post_ini... |
| **T-APMT-05** | 29.06.2026 | `training_utils.py` neu: `compute_seg_loss`, `cosine_lr`, Checkpoint-I/O aus training.py extrahiert; training.py importiert davon |
| **T-APMT-06** | 29.06.2026 | `strong_augment`, `weak_augment`, `inverse_transform` in training_apmt.py; Roundtrip-Identität verified |
| **T-APMT-07** | 29.06.2026 | Adaptive Threshold-Logik (Gl. 5–7) als `APMTTrainer`-Instanzvariablen `tau_t` + `p_c_t`; `update_thresholds()` Method |
| **T-APMT-08** | 29.06.2026 | `generate_pseudo_labels` + `compute_rectified_loss` mit KL-Rektifikation (Algorithm 1, Lines 16–19); WSMT-Fallback via Flags |
| **T-APMT-09** | 29.06.2026 | `APMTTrainer.train()` Hauptschleife: vollständiger Algorithm 1, WSMT/APMT via Flags, zyklischer DataLoader_l |
| **T-APMT-10** | 29.06.2026 | Erweitertes Checkpointing: Student+Teacher+Optimizer+Threshold+Iteration im Dict; Backward compat für supervised Checkpoints |
| **T-APMT-11** | 29.06.2026 | run.py erweitert: --mode/--source_recording/--target_recording/--use_sam, Routing supervised→training.py / apmt→training_apmt.py |
| **T-APMT-12** | 30.06.2026 | `validate_apmt_preconditions()` in run.py: .mat-Check VOR GPU-Allokation, eval_mode='quantitative'|'qualitative', testbarer mas... |
| **T-APMT-13** | 30.06.2026 | `_load_model_from_checkpoint()` in mittelpunkt_csv.py: APMT Teacher via 'teacher_state_dict'-Key, supervised backward compat vi... |
| **T-APMT-14** | 30.06.2026 | `verify_algorithm1.py`: 16 Checks für Algorithm-1-Tensor-Shapes, Loss-Terme, EMA-Verhalten; alle 16 PASS |
| **T-APMT-15** | 30.06.2026 | `verify_dataflow.py`: 37 Checks end-to-end APMT-Datenfluss in 7 Sektionen (Dataset → Training → EMA → Checkpoint → Inferenz); a... |
| **analyse_fg_bg_ratio.py entfernen** | 01.07.2026 | Einmalige T8-Diagnostik, Ergebnis in Design Decision #5 dokumentiert; Datei gelöscht. |
| **visualisierung.py reparieren** | 01.07.2026 | `get_recording_dir()` in `__main__`-Block verschoben; APMT-Checkpoint-Support (`teacher_state_dict`) ergänzt. |
| **- [x] T1  Import-Mechanismus verifizieren ✅ Erledigt (01.07.2026) – Explizites `sys.path.insert(0, .parent.parent)` in jedem Entry-Point; Modul-Ansatz (`python -m`) gewählt für T2+** | 01.07.2026 | Explizites `sys.path.insert(0, .parent.parent)` in jedem Entry-Point; Modul-Ansatz (`python -m`) gewählt für T2+ |
| **- [x] T2  Ordner pipeline/ tools/ tests/ verification/ anlegen (+ __init__.py falls Paket-Ansatz) ✅ Erledigt (01.07.2026) – 4 Unterordner + __init__.py + Yang_Algorithmus/__init__.py; Modul-Ansatz (python -m) gewählt** | 01.07.2026 | 4 Unterordner + __init__.py + Yang_Algorithmus/__init__.py; Modul-Ansatz (python -m) gewählt |
| **- [x] T3  Pipeline-Module verschieben + Intra-Package-Imports umschreiben ✅ Erledigt (01.07.2026) – 8 Module nach pipeline/, sys.path.insert entfernt, alle Flat-Imports auf relativ umgestellt** | 01.07.2026 | 8 Module nach pipeline/, sys.path.insert entfernt, alle Flat-Imports auf relativ umgestellt |
| **- [x] T4  Tools verschieben + Imports auf pipeline.* + paths anpassen ✅ Erledigt (01.07.2026) – crop_selector, mittelpunkt_csv, visualisierung nach tools/; sys.path.insert entfernt; Pipeline-Imports auf Yang_Algorithmus.pipeline.*** | 01.07.2026 | crop_selector, mittelpunkt_csv, visualisierung nach tools/; sys.path.insert entfernt; Pipeline-Imports auf Yang_Algorithmus.pip... |
| **- [x] T5  Design Decision #20 fixen: training.py Path(__file__).parent → .parent.parent ✅ Erledigt (01.07.2026) – checkpoint_dir/log_dir zeigen korrekt auf Yang_Algorithmus/checkpoints/ und runs/** | 01.07.2026 | checkpoint_dir/log_dir zeigen korrekt auf Yang_Algorithmus/checkpoints/ und runs/ |
| **- [x] T6  run.py-Imports auf from pipeline.X umstellen ✅ Erledigt (01.07.2026) – sys.path.insert entfernt; crop_selector, training, evaluate, dataset, config, training_apmt auf Yang_Algorithmus.pipeline.*/tools.* umgestellt** | 01.07.2026 | sys.path.insert entfernt; crop_selector, training, evaluate, dataset, config, training_apmt auf Yang_Algorithmus.pipeline.*/too... |
| **- [x] T7  Tests + Verifikation verschieben + Discovery/Imports fixen ✅ Erledigt (01.07.2026) – 7 Tests → tests/, 2 Verify → verification/; alle Imports auf Yang_Algorithmus.*; verify_dataflow 37/37, verify_algorithm1 16/16** | 01.07.2026 | 7 Tests → tests/, 2 Verify → verification/; alle Imports auf Yang_Algorithmus.*; verify_dataflow 37/37, verify_algorithm1 16/16 |
| **- [x] T8  CLAUDE.md-Doku nachziehen (Directory Structure, Shared Dependencies, Data Flow, Running the Pipelines) ✅ Erledigt (01.07.2026) – Alle vier Abschnitte auf neue pipeline/tools/tests/verification-Struktur + python -m Aufrufstil aktualisiert** | 01.07.2026 | Alle vier Abschnitte auf neue pipeline/tools/tests/verification-Struktur + python -m Aufrufstil aktualisiert |
| **B0 – Housekeeping** | 01.07.2026 | Housekeeping** paths.py: SOURCE_RECORDING+TARGET_RECORDINGS; config.py+training.py: split_seed/init_seed getrennt, experiment_n... |
| **B2 – Masken für alle 7** | 01.07.2026 | Masken für alle 7** Masken + metadata.csv vorhanden; DD#18-Schema korrekt (Ellipse, alpha rad); 3853 Stale-`.tif_mask.png` bere... |
| **B4 – Verdeckte Cross-Domain-Eval-Harness (APMT-kompatibel)** | 01.07.2026 | Verdeckte Cross-Domain-Eval-Harness (APMT-kompatibel)** evaluate.py: _centroid_512_to_1024 Helper, evaluate_recording_cross_dom... |
| **B5 – Aggregation für Bewertungsmatrix** | 02.07.2026 | Aggregation für Bewertungsmatrix** evaluate.py: inference_ms_mean (K2) in evaluate_recording_cross_domain(); Validierung/run_ya... |
| **CSV-Namenskonvention** | 03.07.2026 | `--method` + `--run_index` als Pflichtargs in `mittelpunkt_csv.py`; Dateiname → `{Aufnahme}_{method}_run_{run_index}.csv`; `run... |
| **Downstream-CSV-Kompatibilität** | 03.07.2026 | Kein Skript sucht nach `*_yang_inference.csv` per Name; `run_yang_eval` + `evaluate_recording_cross_domain` laufen unabhängig; ... |
| **aggregate_yang.py Spaltenbereinigung** | 13.07.2026 | `aggregate_yang.py` auf 36-Spalten-Schema (V1); `global_min/global_max` = Lauf-zu-Lauf-Spanne der Frame-Mittel; `n_frames` als ... |
| **Yang Inferenzzeit in CSV prüfen/ergänzen und unnötige Spalten entfernen** | 13.07.2026 | `evaluate.py` B5-CSV auf 4 Spalten (`frame_nr, x_center, y_center, inference_ms`); `inference_ms` = Forward-Pass + Kreisfit; to... |
| **Yang CSV Spalten harmonisieren** | 13.07.2026 | Verifikation: Code bereits konform; `x_center`, `y_center`, `frame_nr` in `evaluate.py` (B5), `mittelpunkt_csv.py` (B4) und Oue... |
| **aggregate_ouellet.py erstellen** | 13.07.2026 | `Validierung/aggregate_ouellet.py`; TIF-basiertes Holland-Join; 14 Output-Spalten; `Output_Data/Ergebnisse/ouellet_bewertungsma... |
| **plot_results.py erstellen** | 13.07.2026 | `Validierung/plot_results.py`; Plot 1 (14 Balken, Whiskers), Plot 2 (LaTeX 7×6), Plot 3 (Käfigorbit 2×2); Frame-Matching Source... |
| **V5 – plot_results.py: Plot 1 als Boxplot** | 14.07.2026 | plot_results.py: Plot 1 als Boxplot** 28 Boxen (7×4: 3 Yang-Läufe + Ouellet); Frame-Matching Intersection aller Läufe ∩ Holland... |
| **V5 – plot_results.py: Plot 2 in zwei Tabellen** | 14.07.2026 | plot_results.py: Plot 2 in zwei Tabellen** `plot2a_yang_segmentierung.tex` (7×5, avg (min–max)) + `plot2b_inferenzzeit.tex` (7×... |
| **V5 – plot_results.py: Plot 3 Orbit-Feinschliff** | 14.07.2026 | plot_results.py: Plot 3 Orbit-Feinschliff** absolute px-Achsen, Lagerzentrum-Marker (`+`, s=180), Markerformen `o`/`^`, kein Ti... |
| **DD#3: Design Decision für neuen fixe-Frameanzahl-Split dokumentieren** | 18.07.2026 | DD#3 revidiert (ersetzt 75/15/10%-Split durch feste Frame-Zahlen), Platzhalter-Block entfernt. |
| **Split-Logik in dataset.py anpassen** | 18.07.2026 | `split_dataset()`/`get_dataloaders()` unterstützen `train_count` (Default 900), Source-Modus (test_fraction>0, Rest→Val+Test) u... |
| **APMT-Split in training_apmt.py / dataset.py vorsehen** | 18.07.2026 | `training_apmt.py: APMTTrainer.train()` splittet Source via `get_dataloaders(seed=cfg.split_seed)` (Bugfix: vorher fälschlich `... |
| **Auswertungsseite: Target-Testsplit für K3/APMT konsumierbar machen** | 18.07.2026 | `mittelpunkt_csv.py:_get_test_split_frames()` generalisiert (`train_count`/`test_fraction`-Parameter statt hartem 900/0.10). Ne... |
| **Visualisierungsseite: gleiche Testdateien für Holland/Ouellet/Yang vor dem Plot** | 18.07.2026 | `Validierung/validierung_drei_methoden.py`: neue Funktion `get_canonical_test_fnrs(mat_path)` leitet die Aufnahme automatisch a... |
| **T1: paths.py Buchstaben-Mapping** | 19.07.2026 | RECORDING_LETTERS-Dict + letter_to_path() in paths.py; siehe DD#45. |
| **T2: paths.py RECORDINGS-Dict** | 19.07.2026 | Zentrales RECORDINGS-Dict (name/path/class/mat_path/role) + RECORDINGS_BY_NAME; siehe DD#45. |
| **T3: Downstream-Refactor RECORDINGS-Dict** | 19.07.2026 | Alle 7 Skripte umgestellt, SOURCE_RECORDING/TARGET_RECORDINGS vollständig aus paths.py entfernt; siehe DD#46. |
| **T4: run.py APMT-Ordnerstruktur** | 19.07.2026 | --source/--target (Buchstaben) + experiment_name=A_nach_B-Unterordner; siehe DD#47. |
| **T5: run.py config.json speichern** | 19.07.2026 | write_run_config() in training_utils.py, für supervised + apmt/wsmt; siehe DD#48. |
| **T7: Dokumentation Mapping-Tabelle** | 19.07.2026 | Recording Letter Mapping Tabelle in CLAUDE.md (Buchstabe→Name→Klasse→Rolle), stimmt 1:1 mit RECORDINGS überein. |
| **T6: Evaluation-Pfade für Transfer-Tasks** | 19.07.2026 | `get_transfer_output_dir()` (paths.py) + `mittelpunkt_csv.py --source/--target` legen Per-Frame-CSVs unter MASK_DIR/Transfer_Au... |
| **T1: val_dl Source→Target** | 28.07.2026 | `build_target_val_loader()` validiert Teacher/Student auf Target-Domain statt Source (DD#51). |
| **T2: Target-Val-Loader bauen** | 28.07.2026 | `build_target_val_loader()` als eigenständige, testbare Funktion mit `crop_config`-Assertion (DD#51). |
| **T3: n_source_frames Config** | 28.07.2026 | `build_source_train_loader()` + `TrainConfig.n_source_frames` (DD#52). |
| **T4: n_target_val_frames Config** | 28.07.2026 | `TrainConfig.n_target_val_frames`, Default 30 (DD#53). |
| **T5: Frame-Selection-Logik mit Selection-Seed** | 28.07.2026 | `select_frames()`/`select_target_split()` + `TrainConfig.frame_selection_seed` (DD#54). |
| **T6: Disjointness Target-Train/Val** | 28.07.2026 | `assert_disjoint_train_val()` als Data-Leakage-Guard (DD#55). |
| **T7: Checkpoint-Frequenz konfigurierbar** | 28.07.2026 | bestehendes `save_every_n` wiederverwendet statt neuem Feld, Default 5→10 revidiert (DD#40). |
| **T8: Best-Model separat speichern** | 28.07.2026 | war strukturell bereits vorhanden, jetzt explizit dokumentiert + getestet (DD#56). |
| **T9: diagnose_teacher.py Kompatibilität** | 28.07.2026 | Audit deckte Split-Algorithmus-Divergenz zwischen `training_apmt.py` und 5 Downstream-Konsumenten auf, alle gefixt (DD#58). |
| **T15 (Mixed-Ansatz): Regressionscheck vor Refactor** | 29.07.2026 | `split_transfer('A','B',seed=42)` gegen echte `build_source_train_loader()`/`build_target_val_loader()`-Aufrufe (exakte T10-`config.json`-Parameter) diffen: Source/Target/Val/Test-frame_nr-Mengen 100% identisch. Details unten. |
| **T15 (Mixed-Ansatz): training_apmt.py auf materialisierten Split + DD#58-Sync** | 29.07.2026 | `MaterializedSplitDataset` (dataset.py) + `APMTTrainer.train(split_dir=...)` (additiv, `source_tif_dir`/`target_tif_dir`-Pfad fuer run.py/T10 unveraendert); `target_test_manifest.csv` pro Aufnahme (`build_target_test_manifests.py`) ersetzt Live-Neuberechnung in `mittelpunkt_csv.py`/`run_yang_eval.py`/`validierung_drei_methoden.py`/`analyze_inference_ellipsefit.py`; `diagnose_teacher.py` bewusst ausgenommen (rekonstruiert Train- statt Test-Menge, config-abhaengig). Details unten. |
| **T16 (Mixed-Ansatz): Val-Monitoring Mittelpunkt + zentrale mask_to_center()** | 29.07.2026 | `evaluate.mask_to_center()` (Wrapper um `centroid.extract_centroid_from_mask()`) + `evaluate.batch_centroid_deviation()`; `training.py`/`training_apmt.py`-Val-Loops importieren beide denselben Pfad (`from .evaluate import batch_centroid_deviation`, grep-verifiziert) und loggen `CentroidDev_val` als zweite TensorBoard-Kurve neben `IoU_val`; Checkpoint-Kriterium unveraendert. Details unten. |
| **T17 (Mixed-Ansatz): Supervised SAM-UNet auf Split-Kontrakt** | 29.07.2026 | `training.train(split_dir=...)` (additiv, `tif_dir`-Pfad unveraendert): `source/` als Training, `val/` fuer Checkpoint-Selektion via Val-IoU statt Val-Loss (Ablation-Fairness zu `training_apmt.py`, DD#51/56); IoU/CentroidDev-Logging (T16) unveraendert wiederverwendet. Manifest-Abgleich empirisch verifiziert: Supervised und APMT sehen auf demselben Split-Ordner identische Source-Dateien. Details unten. |
| **T18 (Mixed-Ansatz): Test-Auswertung per Aufnahme + APMT-Eval-Runner** | 29.07.2026 | Neu: `run_apmt_eval.py` (Pendant zu `run_yang_eval.py`, schliesst den alten TODO "APMT-Eval-Runner fehlt") - wertet Test-Rollen-Frames aus `split_manifest.csv` aus, GT-Maske/Zentrum frisch aus der Holland-`.mat` generiert (funktioniert fuer neue Aufnahmen ohne vorhandene Masken, z.B. L/M), Bad-Frame-Filterung vor der Auswertung, `evaluate.SUMMARY_COLS` unveraendert. Neu: `Validierung/validierung.py` berechnet Delta Supervised vs. APMT aus zwei Summary-CSVs. Details unten. |
| **T11: Aufnahmen-Registry** | 29.07.2026 | `aufnahmen_registry.csv` (15 Aufnahmen, kurz_id A-O) via `build_registry.py`; `RECORDING_LETTERS`/`RECORDINGS` bewusst NICHT er... |
| **T12: mat-Validierungs-Gate** | 29.07.2026 | `validate_mat.py`; Ergebnis: nur 9 von 15 Aufnahmen valide (H,I,J,K,O,N ungültig, siehe DD#62). |
| **T13: paths.py Konvention** | 29.07.2026 | `get_aufnahme()`/`list_tif_frames()` in `paths.py`, additiv zu `RECORDINGS` (siehe DD#63). |
| **T14: datensplit.py** | 29.07.2026 | `split_transfer()`/`split_mixed()`/`materialize()`; Quoten pro Ordner (10/120/5), nicht global (siehe DD#64). |
| **T15: Training auf materialisierten Split umstellen** | 29.07.2026 | `APMTTrainer.train(split_dir=...)` additiv; `target_test_manifest.csv` löst DD#58 strukturell (siehe DD#65). |
| **T16: Val-Monitoring + zentrale Zentrums-Funktion** | 29.07.2026 | `evaluate.mask_to_center()`/`batch_centroid_deviation()`, `CentroidDev_val`-TensorBoard-Kurve (siehe DD#66). |
| **T17: Supervised SAM-UNet auf Split-Kontrakt** | 29.07.2026 | `training.train(split_dir=...)` additiv, Checkpoint-Kriterium Val-IoU für diesen Pfad (siehe DD#67). |
| **T18: Test-Auswertung per Aufnahme + APMT-Eval-Runner** | 29.07.2026 | `run_apmt_eval.py` + `Validierung/validierung.py` (Delta Sup vs. APMT), schließt zugleich den TODO „APMT-Eval-Runner fehlt" mit... |
| **APMT-Eval-Runner fehlt** | 29.07.2026 | `run_apmt_eval.py` (Pendant zu `run_yang_eval.py` für APMT-Checkpoints) im Rahmen von T18 implementiert. |
| **T10: 4 Runs konfigurieren und starten** | 29.07.2026 | Alle 4 Läufe (A→B seed1/seed2, B→A seed1/seed2, `--experiment_tag yang_repro`) tatsächlich abgeschlossen: `_chain.log` zeigt `C... |
| **DEFERRED (bis Christiane)** | 30.07.2026 | APMT-Code ist implementiert (Yang-Reproduktion T1–T10, Mixed-Ansatz T11–T18) und die Baseline ist mit Christiane abgestimmt. De... |
| **BASE_TIF_DIR zeigt auf nicht mehr existierenden Pfad** | 30.07.2026 | `paths.py:BASE_TIF_DIR` zeigte auf `Ausgewertete_Bilder/GMNS_mit ZhouWerten`, das seit der T11-Vorbereitung nicht mehr existier... |
| **CLAUDE.md Directory Structure/Data Flow veraltet** | 30.07.2026 | Directory Structure um `build_registry.py`, `validate_mat.py`, `datensplit.py`, `run_apmt_eval.py`, `run_mixed_apmt.py`, `Valid... |
| **ConvexHull durch Raw Contour ersetzen (Postprocessing)** | 30.07.2026 | `centroid.extract_ring_contour()` nutzt jetzt `max(contours, key=cv2.contourArea)` direkt statt `cv2.convexHull()`; DD#6 aktual... |
| **Boundary IoU in Test-Eval integrieren** | 30.07.2026 | `fill_outer_contour()`/`boundary_iou()` in evaluate.py, in `evaluate_recording_cross_domain()` eingehängt (neue Spalten `bounda... |
| **centroid_dev_std in Aggregation** | 30.07.2026 | centroid_dev_std existierte in beiden Skripten bereits (unter leicht anderem Namen, siehe DD#71); tatsächlich neu ergänzt: `bou... |
| **Full-Recording Eval-Modus** | 30.07.2026 | neues Skript `Yang_Algorithmus/tools/eval_full_recording.py` (DD#72), wiederverwendet `mittelpunkt_csv.py`s Inferenz-Infrastruk... |
| **aggregate_yang.py Kontaminationsschutz** | 30.07.2026 | Bestandsaufnahme: kein Glob-Pattern vorhanden (Dateinamen werden deterministisch gebaut), daher kein aktives Risiko; `_is_full_... |
| **Orbit-Plot-Skript erstellen** | 30.07.2026 | neues Skript `Validierung/plot_orbit.py` (DD#74), eigenständig, ein Aufruf pro Aufnahme; Koordinatenraum-Korrektur ggü. Task-No... |
| **T19: run_apmt_eval.py – Boundary IoU + --recording-Filter** | 30.07.2026 | Boundary IoU + --recording-Filter** `boundary_iou()` aus evaluate.py importiert (keine Kopie), rechnet auf derselben GT-Maske w... |
| **Mixed-Ansatz: reale Trainingsläufe** | 02.08.2026 | Split materialisiert (`Mixed_Ansatz/split_seed42/`, 10 Source/120 Target/5 Val pro Ordner, 9 valide Ordner) und trainiert: Chec... |
| **T20: _boundary_band() symmetrisch (Boundary-IoU-Fix)** | 02.08.2026 | `evaluate._boundary_band()` auf Modulebene + `dilate XOR erode` statt inner-only (Cheng et al. 2021, beidseitig); Referenz-Fram... |
| **Ellipsenparameter aus centroid.py exponieren** | 03.08.2026 | `extract_centroid_from_mask()` gibt `(cx, cy, a, b, angle_deg)` bzw. `(None, None, None, None, None)` zurück; alle Call-Sites (... |
| **mask_to_center() in evaluate.py anpassen** | 03.08.2026 | run_apmt_eval.py ruft jetzt `extract_centroid_from_mask()` direkt auf (5-Tupel, konsistent zu evaluate_recording_cross_domain);... |
| **Per-Frame-CSV in run_apmt_eval.py erweitern** | 03.08.2026 | Spalten `a, b, angle_deg` (1024-Space, `_scale`-skaliert) nach x_center/y_center ergänzt; `single_contour` aus per-Frame entfer... |
| **Per-Frame-CSV in evaluate_recording_cross_domain() erweitern** | 03.08.2026 | `a, b, angle_deg` waren bereits vorhanden; `single_contour` aus per-Frame entfernt, `single_contour_pct` intern berechnet und a... |
| **Summary-CSV: single_contour_pct ergänzen** | 03.08.2026 | `SUMMARY_COLS` um `single_contour_pct` (nach `boundary_iou_avg`) erweitert; append_summary_row()-Schema-Guard greift automatisc... |
| **Bestehende Tests anpassen** | 03.08.2026 | test_run_apmt_eval.py (per-Frame ohne single_contour, mit a/b/angle_deg; result hat single_contour_pct), test_evaluate_summary_... |
| **U0 – Abgabestand sichern + Referenzen erzeugen** | 27.09.2026 | Git-Tag `abgabe-2026-08-31` gesetzt, `referenz/apply_ref.csv`/`eval_ref.csv`/`README.txt` außerhalb des Repos erzeugt |
| **U1 – Löschliste abarbeiten** | 27.09.2026 | Artefakte, Ouellet_Algorithmus/, Transfer-/Repro-Legacy, nicht-finale Experimente (10 finale Läufe extern gesichert), verwaiste Tests entfernt |
| **U2 – Paketstruktur per git mv** | 27.09.2026 | Yang_Algorithmus/ + mat_loader/ + Root-Module per `git mv` nach kaefigdynamik/, Imports repariert, Tests zusammengeführt |
| **U3 – Inferenzkern extrahieren** | 27.09.2026 | model_loading.py/dataset.py/predict.py aus mittelpunkt_csv.py extrahiert, run_apmt_eval umgehängt, mittelpunkt_csv/eval_full_recording/RECORDINGS gelöscht |
| **U4 – Pfade aus YAML** | 27.09.2026 | kaefigdynamik/paths.py liest config/paths.yaml (PEP 562 lazy `__getattr__`, `KAEFIGDYNAMIK_CONFIG`-Override) statt fester D:/-Pfade |
| **U5 – Einstiegsskripte prepare/apply/train** | 27.09.2026 | scripts/{prepare,apply,train}/*.py, predict_centroids mit Ordnerpfad, Crop-Bestätigung als Default, Dateinamen-Prüfung |
| **U6 – README, environment.yml, Doku** | 27.09.2026 | deutsches README (Anwenden-Pfad zuerst, Checkpoint-Tabelle, Mapping alt→neu), environment.yml, requirements.txt korrigiert |
| **U7 – Regressionstests + Abnahme** | 27.09.2026 | verify_handover_regression.py (apply bit-exakt, evaluate mit dokumentierter GPU-Nichtdeterminismus-Toleranz), Tag `uebergabe-v1.0` gesetzt und gepusht |
| **U8 – CLAUDE.md-Altlasten bereinigen** | 27.09.2026 | Supersession-Banner in Project Overview/Directory Structure/Data Flow/Shared Dependencies/Key Configuration/Running the Pipelines/Design Decisions ergänzt, statt die Historie zu löschen; Inline-Pointer auf mat_loader.py/mittelpunkt_csv.py/RECORDINGS-Einträgen; Do-NOT-Regel zu mat_loader.py korrigiert |

---

## Detaillierte abgeschlossene Tasks

> Aus CLAUDE.md ausgelagert am 08.06.2026. Reine Archiv-Referenz – wird von Claude Code nicht automatisch geladen.

### ✅ Frame-Sortierung und Index-Ableitung — ERLEDIGT 08.06.2026

**Warum:** Die Pipeline verarbeitete Frames ab Index 0, während MATLAB von negativen Indizes ausgeht (Trigger-Punkt = Frame 0). Dateinamen kamen in zwei Konventionen (mit/ohne Bindestrich), was zu Duplikaten im CSV führte.

Christiane bestätigt (05.06.2026): `xCenter[i]` in Holland entspricht dem Frame mit signed index `i` (0-basiert ab Trigger), nicht der Array-Position.

**Implementierte Lösung:**
- Signed integer per Regex: `re.search(r'(-?\d+)', filename)` → `int` → aufsteigend sortiert
- `frame_nr` (signed int) ist primärer Join-Key in allen CSVs; `filename` bleibt Sekundärspalte
- Holland-Positionsindex (`h_pos`, 0-basiert) explizit von `frame_nr` getrennt

---

### ✅ NaN/Inf-Filterung in mat_loader — ERLEDIGT 08.06.2026

**Kern-Invariante:** `LazyEdgeMasks` (`outer_cage_edge`, `inner_cage_edge`) wird **nicht** gefiltert (lazy-geladen). Zugriff immer über `valid_frame_indices[filtered_pos]` → Original-Index. Diese Unterscheidung gilt in allen Downstream-Skripten.

---

### Visualisierung_test (Ouellet) – `show_weighted_tangenten_linien` (umgesetzt 08.06.2026)

Signatur: `show_weighted_tangenten_linien(gray, result, mask, roi_data, n_show=400, seg_len=14)`

**Kernlogik:** Linien direkt aus `compute_gradient_lines()` (keine Nachrechnung). Gewichte ωᵢ = ‖∇I‖² per 99%-Perzentil-Clipping normiert. Normiertes Gewicht steuert Farbe (Colormap inferno), Alpha (0.1–0.7) und Linienbreite (0.6–1.8 px) via `LineCollection`.

**Layout 1×2:**
- **Links (Übersicht):** Bis zu `n_show` zufällig subgesampelte Segmente der Länge `seg_len`. Subsampling-frei von Gewichtsbias — Gewicht steckt im Alpha, nicht in der Auswahl. Finale Ellipse als grüne Referenz.
- **Rechts (Zoom):** Ellipsenbogenausschnitt um fixen Winkel θ₀. Linien in der Box werden lang gezeichnet → Tangentialität zur Ellipse sichtbar (lᵢᵀ C* lᵢ = 0).

---

### ✅ mat_loader/frame_alignment.py – Zentrales Frame-Matching — ERLEDIGT 15.06.2026

**Mapping-Regel (verbindlich):** Holland `.mat`-Array-Index `i` entspricht dem `i`-ten TIF-Bild in aufsteigend nach `frame_nr` sortierter Reihenfolge. Index 0 = kleinste (negativste) Framenummer. Rein positionell — unabhängig von absoluten Framenummern oder Gesamtanzahl. Kein Downstream-Skript sortiert TIF-Dateien selbst oder baut einen eigenen Holland-Index-Lookup.


---

### T1 – SAM-Resolution-Fix (Spatial Attention auf Gate-Auflösung) — ERLEDIGT 22.06.2026
**Problem:** Aktuell wird das Gate g vor SAM hochgesampelt (d4_up, 128/64), die
Attention also auf hoher Auflösung berechnet. Yang berechnet α auf der niedrigen
Gate-Auflösung (Fig. 3: Resampler upsampled die 1-Kanal-Maske α, nicht das
mehrkanalige g). Abweichung bestätigt.
**Task:**
  - g = rohes tieferes Feature (NICHT upgesampelt) an SAM übergeben:
      sam4: g=bn (256/32) | sam3: g=d4 (128/64) | sam2: g=d3 (64/128) | sam1: g=d2 (32/256-Skala)
      → generell F_g = 2 * F_l
  - SpatialAttention: Signatur auf (F_l, F_g, F_int) erweitern.
      W_x = Conv2d(F_l, F_int, 1, bias=False)   # F_l = Encoder-Kanäle
      W_g = Conv2d(F_g, F_int, 1, bias=True)     # F_g = Gate-Kanäle (Yang-Formel, KEINE Annahme)
      F_int = F_l // 2                           # Bottleneck, konsistent zu Channel Attention
  - x (Encoder-Skip) im forward auf Gate-Auflösung runtersampeln:
      x_ds = MaxPool2d(2)(x)   # Prio MaxPool, dokumentiert als Annahme – offen für AvgPool/strided
  - α auf Gate-Auflösung berechnen, dann hochsampeln:
      alpha_low = sigmoid(psi(relu(W_x(x_ds) + W_g(g))))   # [B,1,H_g,W_g]
      alpha = interpolate(alpha_low, size=x.shape[2:], mode='bilinear')
  - ChannelAttention bleibt auf vollaufgelöstem x (F_l), unverändert.
  - SAM.__init__ und SAMUNet-Instanziierung an (F_l, F_g) anpassen:
      sam4=SAM(F_l=128,F_g=256) ... sam1=SAM(F_l=16,F_g=32)
**Affected files:** model.py (SpatialAttention, SAM, SAMUNet.__init__, SAMUNet.forward)
**Test:** forward([1,1,512,512]) läuft fehlerfrei; Output [1,2,512,512];
          alle SAM-Stufen ohne Shape-Mismatch; model_summary() läuft durch.
**Annahme dokumentieren (Thesis):** Downsampling-Methode von x (MaxPool) + Upsampling von α (bilinear).

---

### T2 – Encoder-Reihenfolge Conv→Pool (Yangs roter Pfeil) — ERLEDIGT 22.06.2026
**Problem:** Legende "(Conv3×3+ReLU)(×2)+Maxpool(2×2)" = erst Conv, dann Pool.
Code macht enc(pool(x)) = pool-then-conv. Numerisch verschieden (pool(conv) != conv(pool)).
Ändert FLOPs, NICHT Parameter.
**Task:** forward() umstellen auf:
      e1 = enc1(x)
      e2 = pool(enc2(e1))
      e3 = pool(enc3(e2))
      e4 = pool(enc4(e3))
      bn = pool(bottleneck(e4))
  Kanaldefinitionen der ConvBlocks bleiben identisch (nur Reihenfolge).
**OFFEN:** Bottleneck-Lesart – Conv@64→256 dann Pool→32 (pool(bottleneck(e4))),
  oder separate Conv auf 32? Diagramm nicht eindeutig. Vor Implementierung klären.
**Affected files:** model.py (SAMUNet.forward)
**Test:** Skip-Tensoren weiterhin 512/16, 256/32, 128/64, 64/128; bn 32/256.
          Validiert final über FLOPs (T6).

---

### T3 – Concat-Reihenfolge tauschen — ERLEDIGT 22.06.2026
**Problem:** Fig. 3 zeigt SAM-Output links, upgesampeltes Gate rechts.
Code: torch.cat([d4_up, e4_att]) – Reihenfolge umgekehrt zu Yang.
**Task:** In allen 4 Decoder-Stufen tauschen auf:
      torch.cat([e4_att, d4_up], dim=1)   # [SAM-Output, upgesampeltes Gate]
**Affected files:** model.py (SAMUNet.forward, dec1–dec4)
**Test:** Shapes unverändert; Modell trainiert from scratch (Reihenfolge funktional
          unkritisch, aber 1:1-Treue zu Yang).

---

### T4 – Output-Conv Bias explizit — ERLEDIGT 22.06.2026
**Problem:** out_conv ohne bias-Argument (Default True), zur Klarheit explizit machen.
**Task:** self.out_conv = nn.Conv2d(ch[0], n_classes, kernel_size=1, bias=True)
**Affected files:** model.py (SAMUNet.__init__)
**Test:** Parameteranzahl unverändert; bias-Tensor in out_conv vorhanden.

---

### T5 – Submodul-Parameter-Breakdown (Prio 2) — ERLEDIGT 22.06.2026
**Problem:** Modell hat 1.985 M vs. Yang 2.207 M (-10%, 0.222 M Lücke). Strukturell,
NICHT durch Conv/Pool-Reihenfolge erklärbar. Quelle unbekannt.
**Task:** count_parameters pro Submodul ausgeben (enc1–4, bottleneck, up1–4,
  sam1–4, dec1–4, out_conv). Gegen erwartete Yang-Werte abgleichen, Lücke lokalisieren.
**Voraussetzung:** ERST nach T1–T4 (SAM-Fix ändert W_g-Eingangskanäle → Parameter
  verschieben sich; vorher zählen = bewegliches Ziel).
**Affected files:** model.py (model_summary erweitern) oder separates Analyse-Skript.
**Test:** Summe der Submodul-Params == Gesamtparameter; Lücke einem Modul zuordenbar.
**Ergebnis (22.06.2026):** Nach T1–T4: 1.996 M vs. Yang 2.207 M (Lücke 0.211 M).
  `submodule_parameter_breakdown()` in model.py; Lücke in up1–4 lokalisiert.
  ConvTranspose2d liefert 174.3k, Upsample+Conv3×3 käme auf 391.7k → Differenz 217.6k ≈ Lücke.
  Residual nach hypothetischer T7-Korrektur: −6.7k (−0.007 M). → T7 unblockiert.

---

### T6 – FLOPs-Vergleich gegen 16.917 G (Prio 3) — ERLEDIGT 22.06.2026
**Problem:** Conv/Pool-Reihenfolge (T2) verifizieren – höhere Auflösung = mehr FLOPs.
**Task:** FLOPs der aktuellen und der Conv→Pool-Variante berechnen, gegen Yangs
  16.917 G vergleichen. Wenn eigene FLOPs ~10% niedrig → bestätigt Conv-auf-höherer-
  Auflösung-Hypothese.
**Affected files:** test_model.py (test_flops_count via thop).
**Test:** FLOPs-Zahl plausibel; Abweichung zu 16.917 G dokumentiert.
**Ergebnis (22.06.2026):** T2 (conv→pool) @ 512×512: 49.5 GFLOPs (24.7 GMACs).
  Pool→Conv (alt): 27.7 GFLOPs. Zunahme durch T2: +21.7 G → T2 bestätigt.
  Absolute Abweichung zu Yang 16.917 G: +192%. Ursache unklar – Yang nutzt 768×768 Input
  und möglicherweise andere Zählmethodik (nur Encoder? MACs ohne ×2?). Für Thesis klären.

---

### T7: Replace ConvTranspose2d with Upsample+Conv3×3 in decoder — ERLEDIGT 29.06.2026
- **Problem:** Parameter count is 1.996M vs Yang's 2.207M (-9.6%). 
  Hypothesis T7 predicts that replacing ConvTranspose2d(C_in, C_out, 2, 2) 
  with nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True) + 
  nn.Conv2d(C_in, C_out, 3, padding=1) closes the gap to within ~0.3%. 
  Method is additionally preferred: avoids checkerboard artifacts.
- **Task:**
  1. Replace ConvTranspose2d in up1, up2, up3, up4 with Upsample+Conv3×3
  2. Conv3×3 input channels = previous ConvTranspose input channels,
     output channels = previous ConvTranspose output channels
  3. Verify forward pass produces correct output shape
- **Affected files:** model definition (SAM-UNet architecture)
- **Test:** Model forward pass on dummy input [1, 3, 512, 512] produces 
  correct output shape. All 4 decoder stages use new upsampling.

---

### T7-Validation: Re-measure parameters and FLOPs after T7 — ERLEDIGT 29.06.2026
- **Problem:** Need to confirm T7 closes parameter gap to Yang's 2.207M 
  and document new FLOPs value for thesis.
- **Task:**
  1. Run submodule parameter breakdown script
  2. Verify total ≈ 2.214M (±0.5% of Yang's 2.207M)
  3. Run FLOPs measurement (Conv->Pool config) at 512×512
  4. Document new parameter total and FLOPs in Projektstatus 
- **Affected files:** parameter breakdown script, FLOPs measurement script,
  Projektstatus document
- **Test:** Parameter total within ±0.5% of 2.207M. FLOPs value logged
  with explicit input resolution and counting method (MACs vs FLOPs).

---

### T8a: Crop selector GUI for one-time bounding box determination — ERLEDIGT 29.06.2026
- **Problem:** Crop center and size must be determined once and persisted
  for deterministic preprocessing. Manual selection on first frame of
  labeled recording is preferred over automatic detection (heterogeneous
  background makes Otsu+contour unreliable).
- **Task:**
  1. Implement simple GUI: load first frame of labeled recording (TIF)
  2. User clicks once approximately at bearing center (sets rectangle center)
  3. User moves cursor to rectangle corner; rectangle grows symmetrically
     around center; visual overlay shows current box
  4. User clicks again to fix box size
  5. Backend computes center coordinates (x_c, y_c), width, height
  6. Persist to config file (JSON/YAML): 
     {"recording_id": ..., "crop_center_x": ..., "crop_center_y": ..., 
      "crop_width": 920, "crop_height": 920}
  7. Initial default: 920×920 centered on user-clicked point
- **Affected files:** new preprocessing module (e.g., crop_selector.py), 
  config file (e.g., crop_config.yaml)
- **Test:** GUI launches, user can select box, config file written with 
  correct format. Re-running with same config reproduces identical crop.

---

### T8b: Crop-then-resize preprocessing pipeline — ERLEDIGT 29.06.2026
- **Problem:** Current pipeline resizes 1024×1024 → 512×512, yielding FG 
  ratio ~9.88%. Yang's 768×768 crop is physically infeasible (outer ring 
  half-axis 453.4 px > 384 px limit). Global fixed crop of 920×920 yields 
  FG ratio ~12.1% and is feasible for all recordings (same test stand, 
  fixed camera position, one bearing type).
- **Task:**
  1. Load crop configuration from config file (from T8a)
  2. Apply centered crop using (crop_center, crop_width, crop_height)
  3. Apply identical crop to ground truth mask (if available)
  4. Resize cropped region to 512×512 (bilinear for image, nearest for mask)
  5. Remove pos_weight from BCE loss function (set to 1.0 or remove arg)
  6. Verify FG ratio of cropped+resized masks ≈ 12%
- **Affected files:** dataset/preprocessing pipeline, training config, 
  loss function
- **Test:** Visual inspection of cropped masks (ring fully visible, no 
  clipping). FG ratio ≈ 12% ± 1%. Training starts without collapse for 
  ≥30 epochs (model does not predict all-background). If collapse occurs:
  reintroduce pos_weight as documented deviation, value derived from 
  actual crop FG ratio (~7.2 for 12% FG).
- **Dependency:** T8a must be completed first (config file must exist).

---

### T8c: Pre-run crop confirmation step — ERLEDIGT 29.06.2026
- **Problem:** Before each training or inference run, the operator should
  visually confirm that the configured crop correctly covers the bearing
  for the current recording. This replaces the separate visual validation
  step per recording.
- **Task:**
  1. At start of training/inference script: load first frame, apply 
     configured crop, display via matplotlib or similar
  2. Show original frame with crop box overlay AND cropped result side by side
  3. Prompt user: "Crop covers bearing correctly? [y/n]"
  4. On "y": continue with training/inference
  5. On "n": exit with message instructing user to either re-run crop 
     selector (T8a) or set special crop config (T8d)
  6. Add CLI flag --skip-crop-confirm to bypass for batch jobs
- **Affected files:** training entry script (run.py or equivalent), 
  inference script (mittelpunkt_csv.py or equivalent)
- **Test:** With default crop config, confirmation prompt appears and 
  proceeds on "y". With --skip-crop-confirm, no prompt. On "n" response,
  script exits cleanly with informative message.

---

### T8d: Per-recording special crop config (fallback) — ERLEDIGT 29.06.2026
- **Problem:** Global 920×920 crop is expected to work for all recordings,
  but if pre-run confirmation (T8c) fails for a specific recording, a 
  per-recording crop override must be possible.
- **Task:**
  1. Extend crop config format to support per-recording overrides:
     {"default": {...}, "overrides": {"recording_id_X": {...}}}
  2. Load logic: check overrides first by recording_id, fall back to default
  3. Re-running T8a GUI on a specific recording writes to overrides section
  4. Log which crop config was used (default vs override) at start of run
- **Affected files:** crop config file, crop loading utility, 
  crop selector GUI (T8a)
- **Test:** With override set for recording X, that recording uses override
  crop; other recordings use default. Log message clearly indicates which
  config was applied. Existing default-only configs remain backward-compatible.

---

## T-APMT-01: MeanTeacherWrapper in model.py — ERLEDIGT 29.06.2026

**Problem:** APMT requires a Teacher model (EMA copy of Student) with frozen gradients. 
Currently model.py only contains SAMUNet. Teacher instantiation, parameter sync, gradient 
freezing, and EMA update must be encapsulated for reuse across ablation variants.

**Task:**
- Create class `MeanTeacherWrapper` in model.py
- __init__(self, base_model_class, **model_kwargs):
  - Instantiate Student = base_model_class(**model_kwargs)
  - Instantiate Teacher = base_model_class(**model_kwargs)
  - Copy Student params to Teacher: Teacher.load_state_dict(Student.state_dict())
  - Freeze Teacher: Teacher.requires_grad_(False)
- Method `ema_update(self, step: int, alpha_ema: float = 0.999)`:
  - Compute dynamic alpha: α = min(1 - 1/(step+1), alpha_ema)  [Algorithm 1, Line 26]
  - For each (θ_t, θ_s) pair: θ_t = α·θ_t + (1-α)·θ_s       [Algorithm 1, Line 27]
- Method `forward_student(self, x)` → returns raw logits
- Method `forward_teacher(self, x)` → returns raw logits (torch.no_grad())
- Teacher.eval() always; Student switches train/eval per phase

**Affected files:** model.py
**Test:** 
- Unit test: after ema_update(step=0), Teacher params == Student params (α=0 → full copy)
- Unit test: after ema_update(step=999), Teacher params ≈ 0.999·old_teacher + 0.001·student
- Unit test: Teacher.requires_grad is False for all parameters
- Unit test: forward_student and forward_teacher produce correct output shapes

---

## T-APMT-02: use_sam flag in model.py — ERLEDIGT 29.06.2026

**Problem:** Ablation study requires plain U-Net (no SAM-Gates) as baseline. Currently 
model.py only implements SAM-UNet. Need to make SAM-Gates optional without duplicating 
the encoder/decoder structure.

**Task:**
- Add parameter `use_sam: bool = False` to SAMUNet.__init__
- When use_sam=False: skip-connections pass encoder features directly to decoder (plain concat)
- When use_sam=True: existing SAM attention mechanism applies (Gl. 1–3)
- Rename class to reflect dual capability, or keep SAMUNet with flag — decide during implementation
- Ensure parameter count difference is documented (U-Net vs SAM-UNet)

**Affected files:** model.py
**Test:**
- Unit test: use_sam=False produces valid output, correct shape
- Unit test: use_sam=True matches current behavior (regression test)
- Unit test: parameter count with use_sam=False < parameter count with use_sam=True

---

## T-APMT-03: UnlabeledCageDataset in dataset.py — ERLEDIGT 29.06.2026

**Problem:** APMT training requires a second DataLoader for unlabeled target-domain images.
Current CageBearingDataset expects masks and metadata.csv. Need a lightweight dataset 
that loads only images from a TIF folder.

**Task:**
- Create class `UnlabeledCageDataset(Dataset)` in dataset.py
- __init__(self, tif_dir: Path, transform=None): scans TIF folder, loads image paths
- __getitem__ returns: image tensor only (no mask, no centroid)
- Resize to 512×512 (matching CageBearingDataset preprocessing)
- Apply global crop if configured (same crop config as labeled dataset)
- No train/val/test split — all images used for training
- No augmentation in dataset (handled in training loop)

**Affected files:** dataset.py
**Test:**
- Unit test: dataset returns tensor of correct shape (3, 512, 512)
- Unit test: len(dataset) matches number of TIF files in folder
- Unit test: no crash when folder contains non-TIF files

---

## T-APMT-04: Extend TrainConfig in config.py — ERLEDIGT 29.06.2026

**Problem:** APMT introduces new hyperparameters and training modes. Current TrainConfig 
only covers supervised training.

**Task:**
- Add field `mode: str = "supervised"` — values: "supervised", "wsmt", "apmt"
- Add field `use_sam: bool = True`
- Add APMT hyperparameters (ignored when mode="supervised"):
  - alpha_ema: float = 0.999         (EMA decay, Algorithm 1 Line 26)
  - alpha_threshold_1: float = 0.999 (global threshold EMA, Gl. 5)
  - alpha_threshold_2: float = 0.999 (category threshold EMA, Gl. 6)
  - temperature: float = 1.0         (pseudo-label softmax temperature)
  - sigma_noise: float = 0.05        (Gaussian noise std for strong augmentation)
  - n_iter: int                      (iterations per epoch, Yang's N_iter)
- Add recording fields:
  - source_recording: str            (folder name of labeled recording)
  - target_recording: Optional[str]  (folder name of unlabeled recording, None for supervised)
  - target_eval_mat: Optional[str]   (path to target .mat for evaluation, None → qualitative only)
- Add WSMT/APMT flags:
  - use_adaptive_threshold: bool = True   (False for WSMT)
  - use_kl_rectification: bool = True     (False for WSMT)
- Validation: if mode in ("wsmt", "apmt") → target_recording must not be None
- Validation: source .mat must exist (checked at runtime, see T-APMT-12)

**Affected files:** config.py
**Test:**
- Unit test: default config is valid supervised mode
- Unit test: apmt mode without target_recording raises error
- Unit test: wsmt mode has use_adaptive_threshold=False, use_kl_rectification=False

---

## T-APMT-05: Extract shared utilities from training.py — ERLEDIGT 29.06.2026

**Problem:** training.py and training_apmt.py both need: L_seg computation (BCE + Dice), 
cosine LR scheduler (Gl. 11), TensorBoard logging setup, checkpoint save/load helpers.
Duplicating this code creates maintenance risk.

**Task:**
- Create module `training_utils.py` (or suitable name)
- Extract from training.py:
  - `compute_seg_loss(pred, target)` → BCE + Dice (Gl. 8, without pos_weight)
  - `cosine_lr(initial_lr, current_epoch, total_epochs)` → Gl. 11
  - `save_checkpoint(path, **state_dict_components)`
  - `load_checkpoint(path)` → dict of components
  - TensorBoard writer setup
- Refactor training.py to import from training_utils.py
- Verify training.py still works identically after refactor

**Affected files:** training.py (refactor), training_utils.py (new)
**Test:**
- Regression test: training.py produces identical loss values before/after refactor
- Unit test: compute_seg_loss matches manual BCE + Dice calculation

---

## T-APMT-06: Weak/Strong augmentation + inverse transform — ERLEDIGT 29.06.2026

**Problem:** APMT requires per-sample augmentation in the training loop. Student gets 
Gaussian noise (strong), Teacher gets rotation (weak). Teacher prediction must be 
inverse-rotated to align with original image space.

**Task:**
- Implement in training_apmt.py (or training_utils.py if reusable):
- `strong_augment(batch: Tensor, sigma: float) → Tensor`
  - Add Gaussian noise N(0, σ²) to each sample independently
  - Clamp to [0, 1] after noise addition
- `weak_augment(batch: Tensor) → Tuple[Tensor, List[int]]`
  - Per sample: randomly choose k ∈ {0, 1, 2, 3}
  - Apply torch.rot90(sample, k, dims=[-2, -1])
  - Return (rotated_batch, k_list)
- `inverse_transform(prediction: Tensor, k_list: List[int]) → Tensor`
  - Per sample: apply torch.rot90(sample, -k % 4, dims=[-2, -1])
- Note: per-sample rotation requires loop over batch dim (batch size is small, acceptable)

**Affected files:** training_apmt.py
**Test:**
- Unit test: strong_augment output shape matches input shape, values in [0, 1]
- Unit test: inverse_transform(weak_augment(x)) == x (roundtrip identity)
- Unit test: k_list contains values in {0, 1, 2, 3}

---

## T-APMT-07: Adaptive threshold logic (Gl. 5–7) — ERLEDIGT 29.06.2026

**Problem:** Pseudo-label quality depends on dynamically adjusted per-class thresholds. 
These are running EMA state variables updated each iteration.

**Task:**
- Implement as instance variables in APMT trainer class:
  - `self.tau_t: float` — global threshold, init = 1/C = 0.5 (C=2)
  - `self.p_c_t: Tensor[C]` — category thresholds, init = 1/C = 0.5 each
- Method `update_thresholds(self, teacher_probs: Tensor)`:
  - teacher_probs shape: (B, C, H, W) after softmax
  - Global: τ_t = α₁·τ_{t-1} + (1-α₁) · mean over batch of max per-pixel probabilities (Gl. 5)
  - Category: p^c_t = α₂·p^c_{t-1} + (1-α₂) · mean over batch of per-class mean probabilities (Gl. 6)
  - Adaptive: τ^c_t = (p^c_t / max(p^c_t)) · τ_t  (Gl. 7)
  - Return τ^c_t as Tensor[C]
- Note: "mean over batch" here means over unlabeled samples in the batch (μB in Yang's notation)
- These must be included in checkpoint state for correct resume

**Affected files:** training_apmt.py
**Test:**
- Unit test: init values are 0.5 for both classes
- Unit test: after one update with confident predictions, thresholds increase
- Unit test: τ^c_t per-class thresholds sum/ratio is plausible

---

## T-APMT-08: Pseudo-label generation + KL-Rectification — ERLEDIGT 29.06.2026

**Problem:** Pseudo-labels are generated from Teacher predictions, filtered by adaptive 
threshold, and weighted by Student-Teacher agreement via KL divergence.

**Task:**
- Implement in training_apmt.py:
- `generate_pseudo_labels(teacher_logits, threshold_per_class, temperature)`:
  - q = softmax(teacher_logits / T)             [Algorithm 1, Line 16]
  - ŷ = argmax(q, dim=1)                        [Algorithm 1, Line 16]
  - mask_valid = max(q, dim=1) > τ^c_t           [threshold filter: pixels below threshold are excluded]
  - Return (ŷ, q, mask_valid)
- `compute_rectified_loss(student_logits_u, teacher_logits, pseudo_labels, mask_valid)`:
  - Compute class-wise KL(p_t || p_s)            [Algorithm 1, Line 18]
  - w = exp(-KL(p_t || p_s))                     [Algorithm 1, Line 19]
  - L_adapt = mean(w · CE(p_s^(u), ŷ)) over valid pixels only  [Algorithm 1, Line 20]
  - Return L_adapt
- When use_kl_rectification=False (WSMT mode): skip KL computation, w=1 for all pixels
- When use_adaptive_threshold=False (WSMT mode): mask_valid = all True

**Affected files:** training_apmt.py
**Test:**
- Unit test: with T=1, softmax(logits/T) == softmax(logits)
- Unit test: when teacher and student agree perfectly, w ≈ 1
- Unit test: when teacher and student disagree strongly, w ≈ 0
- Unit test: mask_valid excludes low-confidence pixels
- Unit test: WSMT mode (no threshold, no KL) produces standard CE loss

---

## T-APMT-09: training_apmt.py main loop (Algorithm 1) — ERLEDIGT 29.06.2026

**Problem:** Full APMT training loop integrating all components. Must support both 
WSMT and APMT mode via flags.

**Task:**
- Implement `APMTTrainer` class with train() method following Algorithm 1:
  - Initialization (Line 1–3):
    - Instantiate MeanTeacherWrapper(SAMUNet, use_sam=config.use_sam)
    - Freeze Teacher gradients
    - SGD optimizer on Student only (η, momentum=0.9, weight_decay=1e-4)
  - Epoch loop (Line 4–31):
    - Validation step (Line 5–8): eval both Student and Teacher on D_v, log metrics
    - Mini-batch loop (Line 9–29):
      - Sample (x_l, y_l) from D_l (cyclic), x_u from D_u
      - Strong augment both: x̃_l, x̃_u = add_noise(x_l, x_u)     [Line 10]
      - Concat: x_s = concat(x̃_l, x̃_u)                           [Line 11]
      - Student forward: p_s = Student(x_s) → split p_s^(l), p_s^(u) [Line 12]
      - Weak augment x_u: (x_u_rot, k) = rotate(x_u)
      - Teacher forward: p_t_rot = Teacher(x_u_rot)                [Line 13]
      - Inverse: p_t = inv_rotate(p_t_rot, k)                      [Line 13]
      - L_seg = compute_seg_loss(p_s^(l), y_l)                     [Line 14]
      - Update thresholds from p_t (if APMT)                       [Gl. 5–7]
      - Generate pseudo-labels + rectification → L_adapt            [Lines 15–20]
      - L_total = L_seg + L_adapt                                  [Line 21]
      - Backprop + optimizer step (Student only)                    [Lines 22–23]
      - EMA update Teacher (with warmup α)                         [Lines 24–28]
      - Log metrics                                                [Line 30]
  - DataLoader_l cycles when exhausted; epoch length defined by N_iter
- Best model selection based on Teacher IoU on validation set

**Affected files:** training_apmt.py, training_utils.py (imports)
**Dependencies:** T-APMT-01 through T-APMT-08 must be complete
**Test:**
- Integration test: 5-epoch smoke test on small subset, loss decreases
- Verify: Teacher params diverge from Student params after training
- Verify: checkpoint contains all 5 components (Student, Teacher, Optimizer, Threshold, iteration)
- Verify: WSMT mode runs without adaptive threshold and KL-rectification

---

## T-APMT-10: Extended checkpointing — ERLEDIGT 29.06.2026

**Problem:** APMT checkpoints must include more state than supervised checkpoints 
for correct training resume.

**Task:**
- Checkpoint dict structure:
```python
  {
    'student_state_dict': ...,
    'teacher_state_dict': ...,
    'optimizer_state_dict': ...,
    'threshold_state': {'tau_t': float, 'p_c_t': Tensor},
    'iteration': int,
    'epoch': int,
    'best_teacher_iou': float,
    'config': config_dict
  }
```
- Save: every 10 epochs + best_model (by Teacher IoU)
- Load: restore all components on --resume; verify config compatibility
- Backward compatible: supervised checkpoints (no Teacher/Threshold) still loadable

**Affected files:** training_apmt.py, training_utils.py
**Test:**
- Unit test: save and reload produces identical state
- Unit test: training resumes and loss is continuous (no jump)

---

## T-APMT-11: run.py extension — ERLEDIGT 29.06.2026

**Problem:** run.py currently only supports supervised training. Must route to correct 
training module based on mode.

**Task:**
- Add CLI arguments:
  - `--mode {supervised, wsmt, apmt}` (default: supervised)
  - `--source_recording` (folder name)
  - `--target_recording` (folder name, required for wsmt/apmt)
  - `--target_eval_mat` (optional path)
  - `--use_sam` (flag, default True)
- Routing logic:
  - mode == "supervised" → training.py
  - mode in ("wsmt", "apmt") → training_apmt.py
- Pass constructed TrainConfig to the selected training module
- Note: --resume behavior must still work (omit for from-scratch)

**Affected files:** run.py
**Test:**
- Smoke test: `--mode supervised` runs existing pipeline
- Smoke test: `--mode apmt` with valid source + target starts APMT training

---

## T-APMT-12: Pre-training validation (Source/Target .mat check) — ERLEDIGT 30.06.2026

**Problem:** Source domain must have .mat files for mask generation. Target domain 
.mat is optional — controls whether quantitative or qualitative evaluation is possible.

**Task:**
- At training start (before any GPU allocation):
  - Resolve source recording path via paths.py
  - Check: source .mat file exists → if not, abort with clear error message
  - Check: source masks exist in MASK_DIR → if not, prompt mask generation
  - Resolve target recording path via paths.py
  - Check: target .mat file exists → if yes, log "quantitative evaluation enabled"
  - Check: target .mat file missing → log warning "only qualitative evaluation possible"
- Store eval_mode: "quantitative" | "qualitative" in config for downstream use

**Affected files:** run.py or training_apmt.py (init section)
**Test:**
- Test: missing source .mat → clear error, no GPU memory allocated
- Test: missing target .mat → warning logged, training proceeds
- Test: valid source + valid target → both paths resolved correctly

---

## T-APMT-13: mittelpunkt_csv.py – Teacher model loading — ERLEDIGT 30.06.2026

**Problem:** mittelpunkt_csv.py currently loads best_model.pt as a single SAMUNet. 
For APMT, the best model is the Teacher inside a MeanTeacherWrapper checkpoint.

**Task:**
- Detect checkpoint type: if 'teacher_state_dict' key exists → APMT checkpoint
- Load Teacher weights into SAMUNet(use_sam=config.use_sam)
- If standard checkpoint (no teacher key) → load as before (backward compatible)
- Inference runs in eval mode on Teacher model

**Affected files:** mittelpunkt_csv.py
**Test:**
- Test: loads APMT checkpoint and produces centroid CSV
- Test: loads supervised checkpoint and produces centroid CSV (backward compatible)

---

## T-APMT-14: Algorithm 1 step-by-step verification — ERLEDIGT 30.06.2026

**Problem:** After implementation, intermediate computations must be verified 
against Algorithm 1 to catch subtle bugs (wrong tensor dimension, incorrect 
loss term, threshold applied to wrong tensor, etc.)

**Task:**
- Create verification script or notebook that, for one mini-batch:
  1. Print shapes at every stage: x_s, p_s, p_s^(l), p_s^(u), p_t, q, ŷ, w
  2. Verify: p_s^(l) shape == (B_labeled, 2, H, W)
  3. Verify: p_s^(u) shape == (B_unlabeled, 2, H, W)
  4. Verify: p_t shape == (B_unlabeled, 2, H, W)
  5. Verify: softmax(p_t/T) sums to 1 along class dim
  6. Verify: pseudo-labels ŷ are binary {0, 1}
  7. Verify: mask_valid excludes pixels below threshold
  8. Verify: w values are in [0, 1]
  9. Verify: L_seg computed only from labeled portion
  10. Verify: L_adapt computed only from unlabeled portion with valid mask
  11. Verify: after EMA update, Teacher params differ from previous iteration
  12. Verify: dynamic α at step=0 equals 0 (full copy)
  
- Reference: Algorithm 1 Lines 1–31, Gl. 4–10

**Affected files:** verification script (separate, not production code)

---

## T-APMT-15: Data flow end-to-end verification — ERLEDIGT 30.06.2026

**Problem:** Complex data flow across multiple modules must be verified to ensure 
correct routing of tensors, correct split of labeled/unlabeled, and correct 
application of augmentation to the right model.

**Task:**
- Verify complete data flow:

  Source Recording (labeled):
    paths.py → TIF folder path + .mat path
    → mask_generator.py → MASK_DIR/<recording>/masks/ + metadata.csv
    → CageBearingDataset(tif_dir, mask_dir) → DataLoader_l
    → (x_l, y_l) per batch → strong_augment → Student forward → L_seg

  Target Recording (unlabeled for training):
    paths.py → TIF folder path only
    → UnlabeledCageDataset(tif_dir) → DataLoader_u
    → x_u per batch → split into two paths:
      Path A: strong_augment(x_u) → concat with x̃_l → Student forward → p_s^(u)
      Path B: weak_augment(x_u) → Teacher forward → inverse_transform → p_t

  Loss computation:
    L_seg = BCE(p_s^(l), y_l) + Dice(softmax(p_s^(l)), y_l)
    Pseudo-labels: softmax(p_t/T) → argmax → threshold filter → ŷ
    Rectification: KL(p_t || p_s^(u)) → w = exp(-KL)
    L_adapt = mean(w · CE(p_s^(u), ŷ)) over valid pixels
    L_total = L_seg + L_adapt → backprop Student → EMA update Teacher

  Inference:
    Teacher weights from best checkpoint → mittelpunkt_csv.py → centroid CSV

  Evaluation:
    If target .mat exists: centroid CSV vs Holland centroids → quantitative K1/K3
    If target .mat missing: visual inspection only → qualitative K3

**Affected files:** all APMT-related modules

---

### T1 — Import-Mechanismus verifizieren  [GATE] — ERLEDIGT 01.07.2026
Problem: `paths.py` liegt in almahalli_thesis/ (Projektwurzel), nicht in
  Yang_Algorithmus/. Beim Aufruf `python Yang_Algorithmus/run.py` ist
  sys.path[0] = Yang_Algorithmus/ — `from paths import` dürfte damit nicht
  auflösen. Es existiert ein unbekannter Mechanismus. Der bestimmt, ob der
  Umbau __init__.py-Pakete + `python -m` braucht.
Task: Herausfinden, WARUM `from paths import` heute funktioniert. Prüfen:
  gesetztes PYTHONPATH, eine .pth-Datei in site-packages, ein sys.path.append
  in run.py/paths.py, ein conftest.py, oder Aufruf via `python -m`.
  Ergebnis dokumentieren — es entscheidet den Aufruf-Stil aller folgenden Tasks.
Affected files: run.py, paths.py, evtl. conftest.py / Umgebungs-Setup
Test: `python Yang_Algorithmus/run.py --help` heute laufen lassen und
  begründen können, über welchen Pfad `paths` gefunden wird.

---

### T2 — Ordnerstruktur + Pakete anlegen — ERLEDIGT 01.07.2026
Problem: Zielstruktur (pipeline/ tools/ tests/ verification/) existiert nicht;
  bei Paket-Ansatz fehlen __init__.py.
Task: Vier Unterordner unter Yang_Algorithmus/ anlegen. Falls T1 den
  Paket-Ansatz ergibt: leere __init__.py in jeden Ordner + in Yang_Algorithmus/.
  config.py, run.py, checkpoints/ bleiben unverändert auf Wurzelebene.
  ENTSCHEIDUNG (deine): Aufruf-Stil festlegen —
    (a) Pfad:   python Yang_Algorithmus/pipeline/mask_generator.py
    (b) Modul:  python -m Yang_Algorithmus.pipeline.mask_generator
  (b) ist mit Paketen robuster, verlangt aber Aufruf aus der Projektwurzel.
Affected files: Yang_Algorithmus/ (neue Ordner + __init__.py)
Test: `python -c "import Yang_Algorithmus.pipeline"` (bei Paket-Ansatz) ohne Fehler.

---

### T3 — Pipeline-Module verschieben + Imports umschreiben — ERLEDIGT 01.07.2026
Problem: mask_generator, dataset, model, training, training_apmt,
  training_utils, evaluate, centroid importieren sich gegenseitig per
  Flat-Import (z. B. `from model import ...`). Nach dem Move in pipeline/
  liegt sys.path[0] eine Ebene höher → Flat-Imports brechen.
Task: Die 8 Module nach pipeline/ verschieben. Intra-Package-Imports auf
  relativ umstellen (`from model import` → `from .model import`,
  `from training_utils import` → `from .training_utils import`).
  paths- und mat_loader-Imports bleiben, sofern T1 bestätigt dass die
  Wurzel auf sys.path liegt.
Affected files: pipeline/*.py (alle 8)
Test: `python -m Yang_Algorithmus.pipeline.dataset` (bzw. Pfad-Aufruf laut T2)
  importiert ohne ModuleNotFoundError; bestehende Unit Tests (T7) grün.

---

### T4 — Tools verschieben + Imports anpassen — ERLEDIGT 01.07.2026
Problem: mittelpunkt_csv, crop_selector, analyse_fg_bg_ratio, visualisierung
  importieren Pipeline-Module und paths per Flat-Import.
Task: Die 4 Skripte nach tools/ verschieben. Imports der Pipeline-Module auf
  `from Yang_Algorithmus.pipeline.X import` (Modul-Ansatz) bzw. passenden
  relativen Pfad umstellen. paths/mat_loader wie in T3.
  Hinweis: crop_selector nutzt crop_config.json in MASK_DIR (Design Decision
  #29) und mittelpunkt_csv die Centroid-Rückskalierung — beide über paths
  abgeleitet, kein __file__-relativer Pfad; verifizieren dass das so bleibt.
Affected files: tools/*.py (alle 4)
Test: `... tools/mittelpunkt_csv.py` importiert + startet bis zum GUI-Dialog
  ohne Import-Fehler.

---

### T5 — Design Decision #20 fixen (training.py) — ERLEDIGT 01.07.2026
Problem: DD #20 — TrainConfig.checkpoint_dir/log_dir in training.py nutzen
  Path(__file__).parent / 'checkpoints' bzw. 'runs'. Nach Move in pipeline/
  löst das auf Yang_Algorithmus/pipeline/checkpoints/ auf statt
  Yang_Algorithmus/checkpoints/ (paths.CHECK_POINT_PATH-Konvention gebrochen).
  config.py bleibt auf Wurzel → dessen Path(__file__).parent bleibt korrekt.
Task: In training.py Path(__file__).parent → Path(__file__).parent.parent für
  checkpoint_dir und log_dir. config.py NICHT ändern.
  ENTSCHEIDUNG (deine, optional): __file__-Arithmetik ganz ersetzen durch
  Ableitung aus paths.CHECK_POINT_PATH.parent (ein Source of Truth statt zwei).
  Größerer Eingriff — separat entscheiden, nicht Teil des Minimal-Fix.
Affected files: pipeline/training.py; (config.py nur falls Zentralisierung gewählt)
Test: Kurzer Trainingslauf (1 Epoche) schreibt nach Yang_Algorithmus/checkpoints/,
  nicht nach pipeline/checkpoints/.

---

### T6 — run.py-Imports umstellen — ERLEDIGT 01.07.2026
Problem: run.py (bleibt auf Wurzel) importiert die Pipeline-Module per
  Flat-Import; nach dem Move liegen diese in pipeline/.
Task: In run.py alle Pipeline-Imports auf `from pipeline.X import` (bzw.
  `from Yang_Algorithmus.pipeline.X import` je nach T2-Entscheidung) umstellen.
  __main__-Guard + --resume-Default-Verhalten (DD #7) unverändert lassen.
Affected files: run.py
Test: `python Yang_Algorithmus/run.py --help` läuft; ein --epochs 1 --tif_dir-
  Lauf startet ohne Import-Fehler.

---

### T7 — Tests + Verifikation verschieben + Discovery fixen — ERLEDIGT 01.07.2026
Problem: test_*.py und verify_*.py importieren die Module-under-test per
  Flat-Import; nach Move brechen Imports und ggf. pytest-Discovery.
Task: test_config, test_dataset, test_model, test_training_utils,
  test_training_apmt, test_run, test_mittelpunkt_csv → tests/.
  verify_algorithm1, verify_dataflow → verification/.
  Imports auf pipeline.*/tools.* umstellen. Falls pytest die Wurzel nicht
  findet: conftest.py in Yang_Algorithmus/ mit sys.path-Setup (konsistent zu T1).
  verify_*.py bleiben CPU-only, kein pytest — nur ausführbar.
Affected files: tests/*.py (7), verification/*.py (2), evtl. conftest.py
Test: `pytest Yang_Algorithmus/tests/` sammelt alle 7 Dateien und läuft;
  `python Yang_Algorithmus/verification/verify_dataflow.py` läuft (37 Checks grün).

---

### T8 — CLAUDE.md-Doku nachziehen — ERLEDIGT 01.07.2026
Problem: Directory Structure, Shared-Dependencies-Tabelle, Data-Flow-Diagramme
  und „Running the Pipelines" zeigen die alte flache Struktur + alte
  Aufruf-Pfade.
Task: Alle vier Abschnitte auf die neue Struktur aktualisieren. Insbesondere
  „Running the Pipelines"-Kommandos auf neuen Pfad/Modul-Stil (laut T2).
  Shared-Dependencies-Tabelle: Modulpfade auf pipeline/tools präzisieren.
Affected files: CLAUDE.md (Directory Structure, Shared Dependencies, Data Flow,
  Running the Pipelines)
Test: Doku-Review — jeder in der Doku genannte Aufruf lässt sich 1:1 kopieren
  und läuft.

---

### B4 – Verdeckte Cross-Domain-Eval-Harness (APMT-kompatibel) — ERLEDIGT 01.07.2026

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

---

### B5 – Aggregation für Bewertungsmatrix — ERLEDIGT 02.07.2026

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

### B0 – Housekeeping & Konfiguration — ERLEDIGT 01.07.2026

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

---

### B2 – Masken für alle 7 Aufnahmen generieren — ERLEDIGT 01.07.2026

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

---

### Beschreibung CSV-Namenskonvention — ERLEDIGT 03.07.2026

**Problem:** Run1/2/3 überschreiben dieselbe Output-CSV.
Der Dateiname kodiert weder Methode noch Run-Index.

**Task 1:** CLI-Argumente ergänzen (mittelpunkt_csv.py)
  - `--method` (required, choices: 'sup', 'apmt')
  - `--run_index` (required, type: int)
  Beide Argumente sind Pflicht — kein Default, kein Raten.

**Task 2:** Output-Dateiname anpassen (mittelpunkt_csv.py, ~L435)
  - Alt:  `{recording_dir.name}_yang_inference.csv`
  - Neu:  `{recording_dir.name}_{method}_run_{run_index}.csv`

**Task 3:** run.py-Aufruf aktualisieren
  - `--method` und `--run_index` an mittelpunkt_csv.py durchreichen.
    Beide Werte sind in run.py bereits bekannt (RUN_INDEX als
    Variable, Methode ist im supervised-Pfad immer 'sup').

**Affected files:**
  - Yang_Algorithmus/tools/mittelpunkt_csv.py
  - Yang_Algorithmus/run.py

**Test:**
  - Zwei Runs mit unterschiedlichem run_index ausführen →
    zwei separate CSVs im Output-Verzeichnis prüfen.
  - Sicherstellen dass bestehende Downstream-Skripte
    (evaluate_recording_cross_domain) den neuen Dateinamen
    finden — ggf. dort Dateiname-Pattern anpassen.

---

### V1 – aggregate_yang.py Spaltenbereinigung — ERLEDIGT 13.07.2026

**Problem:** Aktuelles CSV hat 16 Centroid-Spalten mit doppelter Aggregationsebene (`mean` über Frames × `avg/min/max/range` über Runs). Nach Designentscheidung Plot 1 werden global min/max über Runs benötigt (nicht gemittelte min/max). Redundante Spalten (`centroid_dev_std_*`) werden downstream nicht konsumiert. Inferenzzeit-Spalten fehlen bzw. sind leer.

**Task:**
- Centroid-Abweichungsspalten reduzieren auf: `centroid_dev_mm_avg`, `centroid_dev_mm_global_min`, `centroid_dev_mm_global_max`, `centroid_dev_mm_std_avg`, `centroid_dev_px_avg`, `centroid_dev_px_global_min`, `centroid_dev_px_global_max`, `centroid_dev_px_std_avg`
- `global_min` = min(min_run1, min_run2, min_run3), analog `global_max` = max(max_run1, max_run2, max_run3)
- Segmentierungsmetriken-Spalten bleiben: `{metrik}_avg`, `{metrik}_min`, `{metrik}_max`, `{metrik}_range` (5 Metriken × 4 Stats)
- Inferenzzeit-Spalten: `inference_ms_avg`, `inference_ms_min`, `inference_ms_max`, `inference_ms_range` — leer lassen falls Input-CSVs die Spalte nicht enthalten (V2 klärt das)
- Spalte `accuracy_avg` Tippfehler prüfen (aktuell evtl. `_avg accuracy` mit Leerzeichen)
- Bestehende Spalten `eval_split`, `domain_label`, `n_frames`, `recording` beibehalten

**Affected files:** `Validierung/aggregate_yang.py`, Output: `yang_bewertungsmatrix.csv`

**Test:** CSV mit reduzierten Spalten; `global_min` ≤ `avg` ≤ `global_max` für alle Metriken; keine leeren Pflicht-Spalten (Segmentierung + Centroid); Spaltenanzahl halbiert gegenüber vorher.

---

### V2 – Yang Inferenzzeit und Spalten in CSV prüfen/ergänzen und  unnötige Spalten entfernen — ERLEDIGT 13.07.2026


**Problem:** Yang per-Frame-CSVs (`{recording}_sup_run_{k}.csv`) enthalten mehrere überflüssige Spalten. Aktuelles Format: `frame_nr, x_center_512, y_center_512, x_center_1024, y_center_1024, gt_cx_1024, gt_cy_1024, deviation_px, deviation_mm`. Benötigt werden nur die 1024-Koordinaten (umbenannt) plus Inferenzzeit. Alle Abweichungs- und Referenzwerte werden intern im Aggregator aus der Holland-`.mat` berechnet, nicht aus CSV-Spalten gelesen.

**Task:**
- Spalten `x_center_512`, `y_center_512` entfernen
- Spalten `x_center_1024`, `y_center_1024` → umbenennen zu `x_center`, `y_center`
- Spalten `gt_cx_1024`, `gt_cy_1024` entfernen
- Spalten `deviation_px`, `deviation_mm` entfernen
- **Abhängigkeitsprüfung vor dem Entfernen:** In `aggregate_yang.py` prüfen, ob `gt_cx_1024`/`gt_cy_1024` oder `deviation_px`/`deviation_mm` aktuell aus der per-Frame-CSV gelesen werden. Falls ja: Berechnung umstellen, sodass der Holland-Mittelpunkt (`cage_outer.x_center`, `cage_outer.y_center`, DD#34) direkt aus der `.mat` via `load_mat_from_data_subfolder()` + `EvalParams.from_mat()` bezogen wird und die Abweichung intern (euklidische Distanz → mm via `UmrechenfaktorPx2mm`) berechnet wird. Join Yang-Frame ↔ Holland-Frame über `frame_nr` (DD#15).
- **Inferenzzeit `inference_ms` = Forward-Pass + Kreisfit** (Contour-Fit + Centroid-Berechnung), **exkl. nur Preprocessing** (Resize/Normalisierung im DataLoader). Entscheidung 13.07.2026 – revidiert die zwischenzeitliche „reiner Forward-Pass"-Definition (die Postprocessing ausschloss). Timing = per-Bild-Forward (Batch-Zeit / B, `torch.cuda.synchronize()` vor/nach) **plus** per-Frame-Kreisfit (`extract_centroid_from_mask`). Gilt konsistent für per-Frame-CSV **und** Summary-Mittel: `inference_ms_mean` = Mittel der per-Frame-Totalzeiten (Forward+Kreisfit). Umgesetzt in `evaluate_recording_cross_domain()` (B5-Pfad) und `mittelpunkt_csv.run_inference()`.
- `yang_eval_summary_run_x.csv`: prüfen ob `centroid_dev_*` aus den per-Frame-`deviation_*`-Spalten berechnet wird. Nach Entfernung dieser Spalten muss die Summary-Berechnung intern aus `.mat`-Referenz + `x_center`/`y_center` laufen, ohne Zwischen-CSV.
- Per-Frame-CSVs nach Änderung neu generieren (3 Runs × 7 Aufnahmen = 21 CSVs)

**Finales per-Frame-CSV Spaltenformat:** `frame_nr, x_center, y_center, inference_ms`

**Affected files:** `Yang_Algorithmus/pipeline/evaluate.py` (`evaluate_recording_cross_domain` schreibt die B5-per-Frame-CSV `yang_eval_run{k}_perframe.csv` + Timing; hier lagen die `_512`/`gt_*`/`deviation_*`-Spalten), `Yang_Algorithmus/tools/mittelpunkt_csv.py` (`{recording}_{method}_run_{k}.csv`, `filename` bleibt Primärspalte laut DD#15). `run_yang_eval.py` reicht nur den CSV-Pfad durch (keine Änderung nötig); `aggregate_yang.py` liest ausschließlich die Summary-CSV (Deviation-Werte upstream aus `.mat`), nie per-Frame-`deviation_*` (bereits konform). Zusätzlich entfernt: toter Code `export_test_centroids_csv` + verwaister `_parse_frame_nr` in `evaluate.py`.

**Test:** Per-Frame-CSV hat genau 4 Spalten (`frame_nr, x_center, y_center, inference_ms`); keine `_512`-, `gt_*`- oder `deviation_*`-Spalten; `aggregate_yang.py` liest Holland-Referenz aus `.mat` (nicht aus CSV) und produziert identische Centroid-Abweichungswerte wie vorher; `inference_ms` plausibel (10–50 ms, RTX 3060).

---

### V3 – Yang CSV Spalten harmonisieren — ERLEDIGT 13.07.2026

**Problem:** Yang-CSVs und Ouellet-CSVs verwenden potenziell unterschiedliche Spaltennamen für den Käfigmittelpunkt. Downstream-Skripte (`plot_results.py`) müssen beide Formate einlesen ohne methodenspezifisches Spalten-Mapping. Gemeinsame Spalten: `frame_nr`, `x_center`, `y_center`.

**Task:**
- Yang per-Frame-CSVs prüfen: aktuelle Spaltennamen für Mittelpunkt auslesen
- Falls abweichend von `x_center`, `y_center`: in `mittelpunkt_csv.py` die Spaltenbezeichnung anpassen
- `frame_nr` als Join-Key bestätigen (nicht `filename` oder Zeilenindex)
- Ouellet-Spalten als Referenz: `frame_nr, x_center, y_center, a, b, angle_deg, t_total_ms, status` (plus weitere Ouellet-spezifische)
- Yang behält seinen Kreisfit — keine neuen Ellipsenspalten, nur Namensangleichung der gemeinsamen Spalten

**Affected files:** `Yang_Algorithmus/tools/mittelpunkt_csv.py`, betroffene per-Frame-CSVs (21 Stück neu generieren nach Änderung)

**Test:** Beide CSV-Typen haben identische Spaltenbezeichnung für `frame_nr`, `x_center`, `y_center`; `pd.read_csv(yang_csv).columns` und `pd.read_csv(ouellet_csv).columns` Schnittmenge enthält alle drei.

---

### ✏️ V4 — `aggeregate_ouellet.py` erstellen — ERLEDIGT 13.07.2026

**Problem:** Ouellet-Ergebnisse liegen als einzelne `aufnahme_ergebnisse.csv` pro Aufnahme in `Output_Data/Ouellet_Algorithmus/{aufnahme}/`. Für Plot 1 und Plot 3 werden aggregierte Statistiken (Centroid-Abweichung gegen Holland) und Inferenzzeit pro Aufnahme benötigt. Ouellet ist deterministisch, hat keinen Train/Test-Split und keine Segmentierungsmasken.

**Task:**
- Über `paths.py` (`SOURCE_RECORDING` + `TARGET_RECORDINGS`) alle 7 Aufnahme-Ordner iterieren
- Pro Aufnahme: `aufnahme_ergebnisse.csv` laden, Holland `.mat` via `load_mat_from_data_subfolder()` laden
- Frame-Join über `frame_nr`; nur Frames mit validem Holland-Match (nach `EvalParams`-Filterung)
- Centroid-Abweichung pro Frame: euklidische Distanz Ouellet `(x_center, y_center)` vs. Holland `cage_outer.x_center, cage_outer.y_center` in px → mm via aufnahmespezifischem `UmrechenfaktorPx2mm`
- Frame-Level-Statistiken aggregieren: `centroid_dev_mm_avg`, `centroid_dev_mm_min`, `centroid_dev_mm_max`, `centroid_dev_mm_std` (analog px)
- Inferenzzeit: `t_total_ms` aus Ouellet-CSV aggregieren (avg/min/max/range)
- Output-Spalten: `recording`, `n_frames`, `centroid_dev_mm_avg`, `centroid_dev_mm_min`, `centroid_dev_mm_max`, `centroid_dev_mm_std`, `centroid_dev_px_avg`, `centroid_dev_px_min`, `centroid_dev_px_max`, `centroid_dev_px_std`, `inference_ms_avg`, `inference_ms_min`, `inference_ms_max`, `inference_ms_range`
- Keine `eval_split`-Spalte, keine `domain_label`-Spalte, keine Segmentierungsmetrik-Spalten
- Output-CSV: `Output_Data/Ergebnisse/ouellet_bewertungsmatrix.csv`

**Affected files:** neues Skript `Validierung/aggregate_ouellet.py`, Output: `Output_Data/Ergebnisse/ouellet_bewertungsmatrix.csv`

**Test:** CSV mit 7 Zeilen; keine leeren Spalten; `min` ≤ `avg` ≤ `max`; mm-Werte = px-Werte × aufnahmespezifischer Faktor; Inferenzzeit-Spalten gefüllt.

---

### ✏️ V5 — Frame-Matching-Ergänzung vor Plot — ERLEDIGT 13.07.2026

**Zusätzlicher Abschnitt im Task (vor allen Plots):**

**Frame-Matching (kritisch):**
- Für jede Aufnahme den validen Frame-Satz bestimmen: `EvalParams.from_mat()` liefert `valid_frame_indices` (NaN/Inf-bereinigt). Zusätzlich `metadata.csv` (Yang `mask_generator.py`): nur Frames mit `flag='OK'` (keine fehlerbehafteten Masken). Die Schnittmenge dieser beiden Filter = valide Frames.
- **Source-Aufnahme:** Zusätzlich nur Test-Split-Frames (10%, seed=42) verwenden. Die frame_nr-Liste des Test-Splits muss aus dem Yang-Training-Split reproduziert werden (gleicher Seed, gleiche Split-Logik). Ouellet wird auf denselben Test-Split-Frames ausgewertet — nicht auf allen Frames.
- **Target-Aufnahmen:** Alle validen Frames (kein Split, weil Yang dort nicht trainiert hat).
- Ouellet's `ergebnisse.csv` enthält potenziell Frames die in Yang's Pipeline ausgeschlossen sind (schlechte Masken, NaN-Holland-Werte). Vor dem Vergleich: Ouellet-Frames auf die Yang-valide-Menge filtern, damit beide Methoden auf exakt denselben Frames verglichen werden.
- Prüfung: pro Aufnahme loggen, wie viele Frames nach Filterung übrig bleiben. Wenn Yang und Ouellet unterschiedliche Frame-Anzahlen haben → Fehler werfen, nicht still ignorieren.

**Affected files:** `Validierung/plot_results.py` (Frame-Matching-Logik vor allen Plots), benötigt Import von `EvalParams`, `metadata.csv`-Pfaden, und Yang Test-Split-Seed-Logik

**Test:** Für Source-Aufnahme: Frame-Anzahl in Plot = exakt 10% der OK-Frames (Test-Split). Für Target-Aufnahmen: Frame-Anzahl Yang = Frame-Anzahl Ouellet nach Filterung. Kein Frame in einem Plot, das nicht in beiden Methoden + Holland vorhanden ist.

---

### V4 – aggregate_ouellet.py erstellen — ERLEDIGT 13.07.2026

**Problem:** Ouellet-Ergebnisse liegen als einzelne `{aufnahme}_ergebnisse.csv` pro Aufnahme in `Output_Data/Ouellet_Algorithmus/{aufnahme}/`. Für Plot 1 und Plot 3 werden aggregierte Statistiken (Centroid-Abweichung gegen Holland) und Inferenzzeit pro Aufnahme benötigt. Kein Multi-Run — Ouellet ist deterministisch.

**Task:**
- Über `paths.py` (`SOURCE_RECORDING` + `TARGET_RECORDINGS`) alle 7 Aufnahme-Ordner iterieren
- Pro Aufnahme: `{aufnahme}_ergebnisse.csv` laden, Holland `.mat` via `load_mat_from_data_subfolder()` laden
- Frame-Join über `frame_nr`; nur Frames mit validem Holland-Match (nach `EvalParams`-Filterung)
- Centroid-Abweichung pro Frame: euklidische Distanz Ouellet `(x_center, y_center)` vs. Holland `cage_outer` `(x_center, y_center)` in px → mm via aufnahmespezifischem `UmrechenfaktorPx2mm`
- Frame-Level-Statistiken aggregieren: `centroid_dev_mm_avg`, `centroid_dev_mm_min`, `centroid_dev_mm_max`, `centroid_dev_mm_std` (analog px)
- Inferenzzeit: `t_total_ms` aus Ouellet-CSV aggregieren (avg/min/max/range)
- `n_frames` = Anzahl gejoineter Frames
- Output-CSV: `Output_Data/Ergebnisse/ouellet_bewertungsmatrix.csv`, Spaltenformat kompatibel mit bereinigtem `yang_bewertungsmatrix.csv` (V1)
- Ouellet hat keine Segmentierungsmetriken (kein Maskenvergleich möglich) → Segmentierungsspalten leer oder `NaN`

**Affected files:** neues Skript `Validierung/aggregate_ouellet.py`, Output: `Output_Data/Ergebnisse/ouellet_bewertungsmatrix.csv`

**Test:** CSV mit 7 Zeilen (eine pro Aufnahme); Centroid-Abweichung plausibel (Ouellet typischerweise 0.5–3 px); Spaltenformat identisch zu `yang_bewertungsmatrix.csv`; `min` ≤ `avg` ≤ `max`; Inferenzzeit-Spalten gefüllt; mm-Werte konsistent mit px × aufnahmespezifischem Faktor.

---

### V5 – plot_results.py erstellen — ERLEDIGT 13.07.2026

**Problem:** Drei Visualisierungen und eine LaTeX-Tabelle müssen aus den aggregierten Daten beider Methoden erzeugt werden. Eingabe: `yang_bewertungsmatrix.csv` + `ouellet_bewertungsmatrix.csv`. Ausgabe: 3 SVGs + 1 `.tex` + 1 Zwischen-CSV.

**Task:**

**Daten-Merge:**
- Beide aggregierten CSVs laden, auf gemeinsame Aufnahmen joinen
- Zwischen-CSV erzeugen: `Output_Data/Ergebnisse/merged_results.csv` mit Spalte `best_worst_rank` (basierend auf avg(centroid_dev_mm_avg_yang, centroid_dev_mm_avg_ouellet))

**Plot 1 — Methodenvergleich (SVG, Prio 2):**
- Vertikales Balkendiagramm, 7 Aufnahmen × 2 Methoden (Yang, Ouellet) gruppiert
- Balkenhöhe = `centroid_dev_mm_avg`
- Whiskers = `centroid_dev_mm_global_min` / `centroid_dev_mm_global_max` (Yang) bzw. `centroid_dev_mm_min` / `centroid_dev_mm_max` (Ouellet)
- Keine Holland-Balken (Referenz = 0)
- Source-Aufnahme visuell markiert (andere Farbe oder Trennlinie)
- Kontrollierter L→S-Transfer-Aufnahme annotiert
- Output: `Output_Data/Ergebnisse/plot1_centroid_comparison.svg`

**Plot 2 — Wiederholbarkeit Yang, LaTeX-Tabelle (Prio 1):**
- 7×6 Tabelle: 7 Aufnahmen × (Accuracy, Precision, Recall, F1, IoU, Inferenzzeit)
- Zellformat: `avg (min–max)` über 3 Runs
- Source-Zeile mit `\midrule` visuell abgetrennt
- Kontrollierter L→S-Transfer markiert (z.B. Fußnote oder Kursiv)
- `booktabs`-Paket, `\toprule`/`\midrule`/`\bottomrule`
- Output: `Output_Data/Ergebnisse/plot2_yang_repeatability.tex`

**Plot 3 — Käfigorbit (SVG):**
- 2×2 Grid: (Yang vs. Holland | Ouellet vs. Holland) × (beste Aufnahme | schlechteste Aufnahme)
- Beste/schlechteste Aufnahme = niedrigster/höchster gemittelter Fehler beider Methoden (aus Zwischen-CSV)
- Scatterplot: x = `x_center`, y = `y_center` in mm
- Erstversion: alle Frames, einheitliche Farbe pro Methode, Holland als Referenz in separater Farbe
- Rotation-basierte Farbgebung als spätere Verbesserung (nicht in dieser Iteration)
- Holland-Legende: „Referenz (Holland)", nicht „Ground Truth"
- Output: `Output_Data/Ergebnisse/plot3_cage_orbit.svg`

**Affected files:** neues Skript `Validierung/plot_results.py`, Outputs: 2 SVGs + 1 `.tex` + 1 Zwischen-CSV

**Test:** Plot 1: 14 Balken (7×2), Whiskers innerhalb plausibler Bereiche, Source markiert. Plot 2: LaTeX kompiliert fehlerfrei in Overleaf, 7 Zeilen × 6 Spalten, alle Zellen gefüllt. Plot 3: 4 Subplots, Holland-Punkte in jedem Subplot als Referenz, Achsen in mm. Zwischen-CSV: 7 Zeilen, best/worst-Markierung vorhanden.

---

### V5 – plot_results.py: Plot 1 als Boxplot — ERLEDIGT 14.07.2026

**Problem:** Plot 1 war als Balkendiagramm geplant; umgestellt auf Boxplot, um Run-Streuung ohne Informationsverlust zu zeigen (off-domain-Instabilität sichtbar an auseinanderdriftenden Yang-Boxen).

**Task:**
- Pro Aufnahme: 3 Yang-Boxen (je Lauf) + 1 Ouellet-Box → 28 Boxen bei 7 Aufnahmen
- Datenbasis: per-Frame-Centroid-Abweichung, intern aus `x_center`/`y_center` + Holland-`.mat` berechnet (dieselben Daten wie Plot 3), **nicht** aggregierte CSV-Werte
- Frame-Matching gilt: Schnittmenge Holland-valid ∩ `flag='OK'`; Source nur Test-Split (10%, seed=42); Ouellet auf Yang-valide Menge gefiltert
- Box = Q1–Q3, Median-Linie, Whisker = 1,5×IQR, Ausreißer als sehr kleine Punkte (`flierprops` reduziert)
- Einheit mm (aufnahmespezifischer Faktor)
- Holland keine Box (Referenz = 0)
- Farbschema: 3 Yang-Läufe als 3 Abstufungen einer Farbe, Ouellet klar abgesetzt; Legende „Yang Lauf 1–3" + „Ouellet"
- Abstand zwischen Aufnahme-Gruppen; Aufnahme-Label unter jeder 4er-Gruppe
- Kein Titel, keine L→S-Annotation im Plot
- Output: `Output_Data/Ergebnisse/plot1_centroid_boxplot.svg`

**Affected files:** `Validierung/plot_results.py`

**Test:** 28 Boxen korrekt gruppiert; Holland ohne Box; Ausreißerpunkte klein; Source nutzt nur Test-Split-Frames.

---

### V5 – plot_results.py: Plot 2 in zwei Tabellen — ERLEDIGT 14.07.2026

**Problem:** Inferenzzeit als sechste Spalte in der Segmentierungstabelle vermischt zwei Aussagen (Wiederholbarkeit vs. K2-Methodenvergleich). Aufteilung in zwei Tabellen.

**Task:**
- **Tabelle 1 (Segmentierung):** 7 Aufnahmen × 5 Metriken (Accuracy, Precision, Recall, F1, IoU); Zellformat `avg (min–max)` über 3 Runs; Source-Zeile via `\midrule` abgetrennt; kontrollierter L→S-Transfer markiert; `booktabs`. Output: `plot2a_yang_segmentierung.tex`
- **Tabelle 2 (Inferenzzeit K2):** 3 Spalten — Aufnahme | Ouellet | Yang; je ein gemittelter Wert (Yang über Runs, Ouellet gesamt), keine Run-Statistik; `booktabs`. Output: `plot2b_inferenzzeit.tex`

**Affected files:** `Validierung/plot_results.py`

**Test:** Beide `.tex` kompilieren fehlerfrei in Overleaf; Tabelle 1 = 7×5; Tabelle 2 = 7×3.

---

### V5 – plot_results.py: Plot 3 Orbit-Feinschliff — ERLEDIGT 14.07.2026

**Problem:** Orbit-Darstellung präzisiert nach Screenshot-Vorbild: fester Lagerzentrum-Anker, unterscheidbare Marker, keine Verbindungslinien (Umlaufzahl unbekannt).

**Task:**
- 2×2 Grid: (Yang vs. Holland | Ouellet vs. Holland) × (beste | schlechteste Aufnahme)
- best/worst = niedrigster/höchster gemittelter Fehler beider Methoden (aus Zwischen-CSV)
- Achsen: absolute px, kein Umrechnungsfaktor
- Lagerzentrum: fester großer schwarzer Marker aus `x_bearing_center`/`y_bearing_center` der `.mat` (ein Wert je Aufnahme, keine Mittelung)
- Käfigmittelpunkte: alle validen Frames als Scatter mit `alpha` (~0.3–0.5); unterscheidbare Markerformen (Holland eine Form, Yang/Ouellet andere) + kontrastierende Farben
- Keine Verbindungslinien (optional später als Parameter `draw_lines` nachrüstbar, falls Umlaufzahl klein)
- Legende: „Referenz (Holland)" / „Yang" bzw. „Ouellet"
- Output: `Output_Data/Ergebnisse/plot3_cage_orbit.svg`

**Affected files:** `Validierung/plot_results.py`

**Test:** 4 Subplots; Lagerzentrum-Marker in jedem sichtbar und größer als Käfigmarker; Achsen px; Markerformen unterscheidbar.

---

### Pending Change: Implement fixed-frame split in dataset.py — ERLEDIGT 18.07.2026
- **Problem:** Current split uses percentage ratios, producing different absolute
  training set sizes per recording. New strategy requires fixed counts.
- **Task:**
  1. ✅ Modify split logic to accept fixed train count (900 for source, 1000 for target)
     with seed=42 preserved for reproducibility.
  2. ✅ Source: eval = 15% of total valid frames, test = remainder.
  3. ✅ Target: train = 1000, test = remainder. No eval split (kein Early-Stopping/Tuning
     auf Target-Seite).
  4. ✅ Assert that valid frame count >= requested train count, raise clear error otherwise.
- **Affected files:** `dataset.py` (Split-Logik + `UnlabeledCageDataset.allowed_stems`),
  `training_apmt.py` (Target-Split-Verdrahtung, siehe TODO „APMT-Split in training_apmt.py
  / dataset.py vorsehen").
- **Test:** ✅ Verifiziert gegen echte metadata.csv: Source (GMNL_127N_6-5k_noAir_001_OK,
  n=1284) → Train 900 / Val 193 / Test 191. Target (GMNS_6_5k_127N_noAir_norattle_001_OK,
  n=1257, train_count=1000, test_fraction=0.0) → Train 1000 / Val 0 / Test 257, kein
  Overlap, `UnlabeledCageDataset(allowed_stems=...)` liefert exakt 1000 Bilder.
  ValueError bei train_count > n verifiziert.

---

### T1: paths.py — Buchstaben-Mapping einführen — ERLEDIGT 19.07.2026
Problem: Aufnahmenamen sind lang und fehleranfällig in Ordnernamen und CLI-Eingaben.
Task: Neues Dict RECORDING_LETTERS in paths.py anlegen.
  Format: {"A": "GMNS_6_5k_127N_noAir_norattle_001_OK", "B": "GMNL_127N_6-5k_noAir", ...}
  Zuordnung wird von Danil manuell definiert.
  Hilfsfunktion letter_to_path(letter) -> vollständiger Pfad.
Affected files: paths.py
Test: Import und Lookup aller Buchstaben funktioniert.
Vorbedingung: Danil liefert die vollständige Zuordnungsliste.

---

### T2: paths.py — Vereinheitlichung zu RECORDINGS-Dict — ERLEDIGT 19.07.2026
Problem: SOURCE_RECORDING und TARGET_RECORDINGS sind separate Variablen,
  bei wachsender Anzahl Transfer-Tasks entsteht Redundanz.
Task: Zentrales Dict RECORDINGS anlegen mit Struktur:
  {"A": {"name": "GMNS_...", "path": ..., "class": "S"/"L", "mat_path": ...}, ...}
  SOURCE_RECORDING und TARGET_RECORDINGS als abgeleitete Views behalten
  (deprecated, für Übergangsphase), dann entfernen nach Refactor (T3).
Affected files: paths.py
Test: Bestehende Imports von SOURCE_RECORDING / TARGET_RECORDINGS
  funktionieren noch (Übergangsphase).
Vorbedingung: T1 abgeschlossen. Find-Usages-Liste von Danil (PyCharm-Suche
  auf SOURCE_RECORDING und TARGET_RECORDINGS).

---

### T3: Downstream-Refactor auf RECORDINGS-Dict — ERLEDIGT 19.07.2026
Problem: 7 Skripte importieren SOURCE_RECORDING / TARGET_RECORDINGS direkt.
  Das _ALL_RECORDINGS-Pattern ist 4× identisch dupliziert.

Task:
  (a) In paths.py: ALL_RECORDINGS als abgeleitete Konstante bereitstellen
      (aus RECORDINGS-Dict, geordnet: Source zuerst, dann Targets).
  (b) Alle 7 Skripte auf neues RECORDINGS / ALL_RECORDINGS umstellen:

      1. Validierung/aggregate_yang.py (Z.44,47)
         - Import ersetzen, lokales _ALL_RECORDINGS entfernen
      2. Validierung/aggregate_ouellet.py (Z.29,33)
         - Identisch zu aggregate_yang.py
      3. Validierung/plot_results.py (Z.52,62,598,608,650,656)
         - Import ersetzen, _ALL_RECORDINGS entfernen
         - rec == SOURCE_RECORDING Vergleiche -> Domain-Lookup aus RECORDINGS-Dict
      4. Validierung/run_yang_eval.py (Z.42,98,282-284,289)
         - Import ersetzen, Pfadaufbau über RECORDINGS[letter]["path"]
         - --only Filter und TARGET_RECORDINGS-Iteration anpassen
      5. Validierung/validierung_drei_methoden.py (Z.52,71,79,81,84)
         - Import ersetzen, Domain-Erkennung (Source/Target-Klassifikation)
           über RECORDINGS[letter]["role"] oder äquivalentes Feld
      6. Yang_Algorithmus/run.py (Z.36,406)
         - Import ersetzen, hartkodierter __main__-Fallback anpassen
      7. Yang_Algorithmus/tools/confirm_crop_all.py (Z.28,33)
         - Import ersetzen, lokales ALL_RECORDINGS entfernen

  (c) Nach Refactor: SOURCE_RECORDING / TARGET_RECORDINGS in paths.py
      entfernen (deprecated-Marker aus T2 auflösen).

Affected files: paths.py, aggregate_yang.py, aggregate_ouellet.py,
  plot_results.py, run_yang_eval.py, validierung_drei_methoden.py,
  run.py, confirm_crop_all.py

Test:
  - Kein SOURCE_RECORDING / TARGET_RECORDINGS Import mehr außerhalb paths.py
  - grep -r "SOURCE_RECORDING\|TARGET_RECORDINGS" bestätigt: nur paths.py (falls
    deprecated-Übergangsphase) oder komplett weg
  - Jedes Skript einzeln ausführbar ohne ImportError
  - aggregate_yang.py und plot_results.py produzieren identische Outputs
    wie vor dem Refactor (Regressionstest mit einem bestehenden Run)

Vorbedingung: T2 abgeschlossen.

---

### T4: run.py — APMT-Ordnerstruktur mit Source/Target im Namen — ERLEDIGT 19.07.2026
Problem: Aktuell enthält experiment_name nur arch+mode ("sam_unet_apmt"),
  nicht source/target. Mehrere Transfer-Tasks überschreiben sich gegenseitig.
Task: Wenn --mode apmt: experiment_name erweitern zu
  "sam_unet_apmt/A_nach_B" (aus --source und --target).
  Ergebnis: experiments/sam_unet_apmt/A_nach_B/run_1_seed_42/
  CLI-Argumente: --mode apmt --source A --target B
  Dispatch: mode=="apmt" -> training_apmt.py, sonst training.py
Affected files: run.py
Test: Zwei Transfer-Tasks mit unterschiedlichen Targets erzeugen
  separate Ordner ohne Kollision.
Vorbedingung: T1 (Buchstaben-Mapping muss existieren).

---

### T5: run.py — config.json im Run-Ordner speichern — ERLEDIGT 19.07.2026
Problem: Config steckt nur in .pt-Checkpoints (torch.load nötig),
  supervised Checkpoints haben gar keine Config.
  Kein schneller Überblick möglich, was in einem Run gelaufen ist.
Task: Nach Erstellung des Run-Ordners eine config.json schreiben mit:
  mode, source_recording, target_recording (falls APMT), init_seed,
  split_seed, epochs, batch_size, learning_rate, und weiteren
  relevanten Hyperparametern aus TrainConfig.
  Gilt für APMT und supervised Runs.
Affected files: run.py (oder training_utils.py, je nach Architektur)
Test: Nach einem Run liegt config.json im Run-Ordner und ist
  menschenlesbar mit korrekten Werten.

---

### T7: Dokumentation — Mapping-Tabelle — ERLEDIGT 19.07.2026
Problem: Buchstaben-Kürzel müssen nachvollziehbar dokumentiert sein.
Task:
  (a) CLAUDE.md: Mapping-Tabelle einfügen (Buchstabe -> voller Name -> Klasse S/L)
  (b) Thesis: LaTeX-Tabelle mit gleicher Info für Kapitel Methodik/Ergebnisse
Affected files: CLAUDE.md, Thesis-LaTeX (Danil pflegt selbst)
Test: Tabelle in CLAUDE.md stimmt mit RECORDING_LETTERS in paths.py überein.
Vorbedingung: T1 (finale Zuordnung steht fest).

---

### T6: Evaluation-Pfade für Transfer-Tasks — ERLEDIGT 19.07.2026
Problem: Aktuell gibt es kein Ablagekonzept für APMT-Evaluationsergebnisse.
Task: Unter MASK_DIR/Transfer_Aufgaben/A_nach_B/ ablegen:
  - Per-Frame-CSV: {Aufnahme}_{methode}_run_{x}.csv (z.B. B_apmt_run_1.csv)
  - Summary: eval_summary_a_nach_b.csv (aggregiert über 3 Runs)
  Format der eval_summary identisch mit supervised eval_summary.
  Pfadkonstruktion in evaluate.py / mittelpunkt_csv.py anpassen.
Affected files: evaluate.py, mittelpunkt_csv.py, ggf. aggregate_yang.py
Test: Nach einem APMT-Run liegen CSVs im korrekten Ordner mit
  korrektem Namensformat.
Vorbedingung: T1, T4.

---

### T1: val_dl von Source auf Target umstellen — ERLEDIGT 28.07.2026
Problem: val_dl in _run_loop() kommt aktuell aus get_dataloaders(source_tif_dir, ...) 
         und evaluiert Teacher auf ~193 Source-Frames. Yang validiert auf Target-Domain.
         Das ist eine strukturelle Abweichung die die Best-Model-Selection beeinflusst.
Task: In training_apmt.py den val_dl durch einen Target-Val-Loader ersetzen.
      _run_loop() soll Teacher-Performance auf Target-Val-Frames messen.
      Änderung ist permanent für alle APMT-Runs.
Affected files: training_apmt.py (_run_loop, get_dataloaders-Aufrufe um Zeile 509-516)
Test: val_dl iterieren, prüfen dass Frames aus Target-Aufnahme kommen und Labels haben.

---

### T2: Target-Val-Loader bauen — ERLEDIGT 28.07.2026
Problem: UnlabeledCageDataset liefert keine Labels. Für Teacher-Evaluation auf Target
         brauchen wir gelabelte Frames → CageBearingDataset auf Target-Aufnahme.
Task: Separaten DataLoader erstellen der CageBearingDataset auf genau die 30 
      Target-Val-Frames instantiiert (Target tif_dir + Holland GT).
      Sicherstellen dass crop_config identisch ist zu den anderen Loadern.
Affected files: training_apmt.py
Test: Loader gibt (image, mask) Tupel zurück. Masken sind nicht leer. 
      crop_config-Assertion greift.

---

### T3: Config-Parameter n_source_frames — ERLEDIGT 28.07.2026
Problem: Aktuell nutzt APMT alle Source-Trainingsframes (900). Yangs Setup braucht 
         exakt 60. Steuerung über val_fraction ist zu implizit.
Task: Config-Parameter n_source_frames einführen (default None = alle verfügbaren).
      Wenn gesetzt: nach Frame-Listing genau N Frames mit Selection-Seed ziehen.
      Kein Val/Test-Split auf Source-Seite — Validation läuft auf Target (T1).
Affected files: training_apmt.py, ggf. config/CLI-Argumente
Test: n_source_frames=60 → genau 60 Frames im train_dl_l. 
      n_source_frames=None → bisheriges Verhalten.

---

### T4: Config-Parameter n_target_val_frames — ERLEDIGT 28.07.2026
Problem: Anzahl Target-Val-Frames muss konfigurierbar sein (Yang: 30).
Task: Config-Parameter n_target_val_frames einführen (default 30).
      Steuert wie viele gelabelte Target-Frames für Validation abgezweigt werden.
Affected files: training_apmt.py, ggf. config/CLI-Argumente
Test: n_target_val_frames=30 → genau 30 Frames im val_dl.

---

### T5: Frame-Selection-Logik mit Selection-Seed — ERLEDIGT 28.07.2026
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

---

### T6: Disjointness Target-Train und Target-Val — ERLEDIGT 28.07.2026
Problem: 1000 Target-Trainingsframes und 30 Target-Val-Frames dürfen nicht 
         überlappen, sonst Data Leakage.
Task: Assertion einbauen: set(target_train_frames) ∩ set(target_val_frames) == ∅.
      Frame-Auswahl so strukturieren dass Val zuerst gezogen wird, 
      dann Train aus dem Rest.
Affected files: training_apmt.py
Test: Assertion feuert bei künstlich erzeugtem Overlap.

---

### T7: Checkpoint-Frequenz konfigurierbar — ERLEDIGT 28.07.2026
Problem: Bei 600 Epochen ist jede-Epoche-Speichern zu viel Speicherplatz.
Task: Config-Parameter checkpoint_every einführen (default 10).
      Nur alle N Epochen regulären Checkpoint speichern.
Affected files: training_apmt.py (_run_loop, Checkpoint-Logik)
Test: 600 Epochen mit checkpoint_every=10 → 60 Checkpoints auf Disk.

---

### T8: Best-Model separat speichern — ERLEDIGT 28.07.2026
Problem: Best-Model darf nicht verloren gehen wenn es zwischen zwei 
         Checkpoint-Epochen liegt.
Task: best_teacher.pth wird bei jeder Epoche aktualisiert wenn Teacher-Metrik 
      auf Target-Val sich verbessert — unabhängig von checkpoint_every.
Affected files: training_apmt.py (_run_loop)
Test: Best-Model-Timestamp kann zwischen zwei regulären Checkpoints liegen.

---

### T9: diagnose_teacher.py Kompatibilität — ERLEDIGT 28.07.2026
Problem: Diagnose-Skript lädt Checkpoints an bestimmten Epochen und 
         rekonstruiert threshold_state. Neues Checkpoint-Format und 
         -Frequenz müssen kompatibel bleiben.
Task: Verifizieren dass diagnose_teacher.py mit Checkpoints aus T7 
      funktioniert. Epoch-Nummern an checkpoint_every anpassen 
      (z.B. Epoch 10, 40, 80 → Epoch 10, 100, 300, 600).
Affected files: diagnose_teacher.py
Test: diagnose_teacher.py auf einen Yang-Run-Checkpoint ausführen, 
      keine Fehler, plausible Metriken.

---

### T15 (Mixed-Ansatz): Regressionscheck vor Refactor — ERLEDIGT 29.07.2026
Problem: training_apmt.py auf materialisierten Split umstellen (T15) ist ein
      Eingriff in den validierten Yang-Reproduktions-Pfad (T10, 4
      abgeschlossene 600-Epochen-Läufe, CHAIN COMPLETE exit=0
      29.07.2026 01:48). CLAUDE.md verbietet Algorithmus-Änderungen vor
      As-is-Validierung — der Refactor darf laut T15-Vorgabe erst nach
      bestandenem Regressionscheck freigegeben werden.
Check: split_transfer('A','B',seed=42) (datensplit.py, T14) gegen echte
      Aufrufe von build_source_train_loader()/build_target_val_loader()
      (training_apmt.py, unverändert) mit den exakten Parametern aus
      experiments/sam_unet_apmt_yang_repro/A_nach_B/run1_seed1/config.json
      (n_source_frames=60, frame_selection_seed=42, target train_count=1000,
      val_count=30) diffen. Kein Frame-Listing wurde beim eigentlichen
      T10-Lauf persistiert (config.json speichert nur Parameter) — der
      strengste mögliche Vergleich ist daher gegen die tatsächlichen
      Produktions-Funktionen selbst, mit denselben Parametern, nicht gegen
      eine zweite Reimplementierung derselben Primitiven.
Ergebnis: Source-, Target-, Val- und Test-frame_nr-Mengen zu 100% identisch
      (kein Diff in keiner der vier Gruppen). Freigabe für den Refactor
      erteilt.
Affected files: keine (reiner Verifikationslauf, ad-hoc-Skript nicht
      persistiert)
Test: PASS – siehe Ergebnis oben.

---

### T15 (Mixed-Ansatz): training_apmt.py auf materialisierten Split + DD#58-Sync — ERLEDIGT 29.07.2026
Problem: training_apmt.py selektierte Frames zur Laufzeit
      (build_source_train_loader/build_target_val_loader, DD#51/52).
      Mind. 5 Downstream-Konsumenten berechneten den Target-Test-Split
      unabhängig nach (DD#58) – bekannte Leckage-Fehlerklasse.
Task/Umsetzung:
      - dataset.py: neue Klasse MaterializedSplitDataset(CageBearingDataset) -
        liest einen materialisierten Split-Unterordner (source/ oder val/,
        {kurz_id}_frame_{nr}.tif + ..._mask.png flach im selben Ordner) statt
        metadata.csv/MASK_DIR. Nur _load_samples() ueberschrieben,
        __getitem__/_apply_augmentation unveraendert von CageBearingDataset
        geerbt (kein Risiko fuer die validierte Basisklasse).
      - training_apmt.py: APMTTrainer.train() erhaelt neuen optionalen
        Parameter split_dir (+ _build_loaders_from_split()). ADDITIV, nicht
        ersetzend: source_tif_dir/target_tif_dir bleiben Pflicht-Fallback
        wenn split_dir=None - run.py::run_apmt() (aktives --mode apmt CLI,
        T10-Reproduktion) bleibt dadurch unveraendert funktionsfaehig, kein
        Bruch des bereits abgeschlossenen, validierten Laufs. crop_config-
        Assert (DD#29/51) beibehalten. n_source_frames/frame_selection_seed/
        n_target_val_frames werden im split_dir-Pfad ignoriert (obsolet).
        Kurzlauf (1 Epoche, use_sam=False, CPU) auf einem materialisierten
        Mixed-Split erfolgreich getestet (Checkpoint gespeichert, kein Fehler).
      - DD#58-Migration (struktureller Fix statt Merksatz-Wiederholung):
        neue Funktionen datensplit.compute_target_test_manifest() (nur
        Test-Rolle, select_target_split() haengt ausschliesslich von der
        Ziel-Aufnahme selbst ab, nicht vom Source-Pairing - ein Manifest pro
        Aufnahme genuegt) + datensplit.write_manifest() (nur CSV, keine
        Bildkopien - Konsumenten brauchen nur frame_nr, keine Dateien).
        Yang_Algorithmus/tools/build_target_test_manifests.py erzeugt
        target_test_manifest.csv fuer alle 7 RECORDINGS unter
        MASK_DIR/<name>/. mittelpunkt_csv._get_target_test_split_frames()
        liest jetzt aus diesem Manifest (hartes Gate: FileNotFoundError mit
        Erzeugungs-Hinweis statt stiller Live-Neuberechnung). run_yang_eval.py/
        validierung_drei_methoden.py/analyze_inference_ellipsefit.py
        delegieren bereits an diese Funktion (kein Code-Fix noetig, nur
        Doku-Kommentare aktualisiert) und fingen FileNotFoundError bereits
        vorher ab (Fallback: ungefiltert bzw. Warnung).
      - diagnose_teacher.py bewusst NICHT migriert: load_target_train_dataset()
        rekonstruiert die TRAIN-Menge (nicht die Test-Menge, um die es bei
        DD#58 ging), ist bewusst pro Checkpoint/run_config parametrisiert
        (inkl. Fallback fuer Vor-T5-Checkpoints) - ein starres Manifest würde
        das nur verschlechtern. Nutzte select_target_split() bereits korrekt
        (T9-Fix) - keine Divergenz zu schliessen. Begruendung im Code
        dokumentiert.
Regressionscheck: siehe vorheriger Log-Eintrag (Freigabe vor Refactor erteilt).
      _get_target_test_split_frames()-Manifest-Werte fuer alle 7 RECORDINGS
      gegen frische compute_target_test_manifest()-Berechnung verifiziert -
      100% identisch (A:254 B:227 C:242 D:255 E:262 F:264 G:258 Frames).
      Vollstaendige pytest-Suite (106 Tests) nach dem Refactor gruen.
Affected files: Yang_Algorithmus/pipeline/dataset.py (MaterializedSplitDataset,
      additiv), Yang_Algorithmus/pipeline/training_apmt.py (train()
      split_dir-Parameter, additiv), datensplit.py (compute_target_test_manifest,
      write_manifest), neu: Yang_Algorithmus/tools/build_target_test_manifests.py,
      Yang_Algorithmus/tools/mittelpunkt_csv.py (_get_target_test_split_frames
      liest Manifest), Validierung/run_yang_eval.py + Validierung/
      validierung_drei_methoden.py + Yang_Algorithmus/tools/
      analyze_inference_ellipsefit.py (nur Docstrings/Kommentare),
      Yang_Algorithmus/tools/diagnose_teacher.py (Ausnahme-Begruendung
      dokumentiert, keine Logikaenderung)
Test: Kurzlauf (1 Epoche) auf materialisiertem Split fehlerfrei; grep
      "train_count=1000|target_test_split|split_dataset" zeigt in den 4
      migrierten Konsumenten keine verbliebene Laufzeit-Split-Berechnung
      mehr (nur Docstrings/Fehlermeldungstexte); vollstaendige pytest-Suite
      gruen (106 passed).

---

### T16 (Mixed-Ansatz): Val-Monitoring Mittelpunkt + zentrale mask_to_center() — ERLEDIGT 29.07.2026
Problem: Val-IoU zeigt nicht, ob die Zielmetrik (Kaefigmittelpunkt, K1) sich
      verbessert. Getrennte Zentrums-Implementierungen in training.py und
      training_apmt.py wuerden Vergleichbarkeit zerstoeren.
Umsetzung:
      - evaluate.py: mask_to_center(pred_mask) -> (x, y) - duenner Wrapper um
        die bestehende centroid.extract_centroid_from_mask() (DD#6, aeussere
        Kontur/Convex Hull -> cv2.fitEllipseDirect), bewusst einzige
        Austauschstelle fuer spaetere Postprocessing-Iterationen.
        evaluate_recording_cross_domain() (Test-Pfad) ruft weiterhin direkt
        extract_centroid_from_mask() auf (unveraendert) - der Zweitaufruf
        wuerde sonst die DD#36-Zeitmessung (inference_ms = Forward-Pass +
        Ellipsenfit) verfaelschen und historische K1/K3-Ergebnisse
        unvergleichbar machen. mask_to_center() und der Test-Pfad teilen sich
        trotzdem dieselbe zugrunde liegende Funktion (kein Duplikat).
      - evaluate.batch_centroid_deviation(pred_argmax, gt_mask) -> list[float]:
        wendet mask_to_center() auf Pred- UND GT-Maske an (beide Seiten
        gleich behandelt). GT ist die aus der Holland-Ellipse gerenderte
        Ringmaske (re-fittetes Zentrum), NICHT das in der .mat gespeicherte
        cage_outer.cx/cy selbst (das bleibt DD#34/evaluate_recording_cross_
        domain() vorbehalten) - fuer ein Trainings-Monitoring-Signal
        ausreichend, vermeidet eine zweite Datenquelle (metadata.csv/.mat)
        im Val-Loop, funktioniert dadurch identisch fuer CageBearingDataset
        (metadata.csv-basiert) UND MaterializedSplitDataset (T15,
        metadata.csv-frei).
      - training.py::validate_one_epoch() + training_apmt.py::_validate_model()
        importieren BEIDE `from .evaluate import batch_centroid_deviation`
        (identischer Importpfad, grep-verifiziert) und geben zusaetzlich
        'centroid_dev_px' zurueck. TensorBoard: neue Kurve 'CentroidDev_val'
        (training.py: ein Scalar; training_apmt.py: add_scalars student/
        teacher, analog zum bestehenden IoU_val-Muster). Checkpoint-Kriterium
        unveraendert (training.py: Val-Loss; training_apmt.py: Teacher-IoU,
        DD#51/56) - Divergenz beider Kurven ist ein Befund, kein Bug.
      - Degenerate Masken (leer oder komplett gefuellt) liefern (None, None)
        aus mask_to_center() (verifiziert); batch_centroid_deviation()
        ueberspringt solche Paare statt NaN einzumischen; ist die gesamte
        Val-Menge betroffen (z.B. untrainiertes Modell im Kurzlauf), wird
        centroid_dev_px NaN (analog zu evaluate.py's bestehendem NaN-Muster).
Verifikation: Kurzlauf (1 Epoche, materialisierter Mixed-Split, T15) zeigt
      IoU_val_{student,teacher} UND CentroidDev_val_{student,teacher} als
      eigene TensorBoard-Run-Unterordner (PyTorch add_scalars()-Konvention);
      isolierter Test von mask_to_center()/batch_centroid_deviation() auf
      synthetischen Masken bestaetigt korrekte Werte (exakter Match bei
      identischer Maske, None bei leerer/voller Maske, korrektes
      Uebergehen degenerierter Paare). training.py::validate_one_epoch()
      direkt mit synthetischem Loader getestet, kein Crash. Vollstaendige
      pytest-Suite (106 Tests) danach weiterhin gruen.
Affected files: Yang_Algorithmus/pipeline/evaluate.py (mask_to_center,
      batch_centroid_deviation), Yang_Algorithmus/pipeline/training.py
      (validate_one_epoch, TensorBoard-Logging), Yang_Algorithmus/pipeline/
      training_apmt.py (_validate_model, TensorBoard-Logging)
Test: TensorBoard zeigt beide Kurven (verifiziert); grep bestaetigt
      identischen Importpfad `from .evaluate import batch_centroid_deviation`
      in training.py und training_apmt.py.

---

### T17 (Mixed-Ansatz): Supervised SAM-UNet auf Split-Kontrakt — ERLEDIGT 29.07.2026
Problem: Ablation Supervised vs. APMT ist nur fair bei identischen Daten,
      identischer Checkpoint-Selektion und identischem Monitoring.
      training.py nutzte bisher get_dataloaders() (DD#3-Legacy-Split,
      Source-Val, Checkpoint-Kriterium Val-Loss) - inkompatibel zum
      materialisierten Split-Kontrakt (T14/T15) und zu training_apmt.py's
      Teacher-IoU-Kriterium (DD#51/56).
Umsetzung: training.train() erhaelt neuen optionalen Parameter split_dir
      (additiv, analog T15 - tif_dir bleibt Pflicht-Fallback wenn
      split_dir=None, run.py::run_supervised() unveraendert funktionsfaehig,
      da es train() ausschliesslich mit Keyword-Argumenten aufruft).
      split_dir-Pfad: MaterializedSplitDataset(split_dir/'source',
      augment=True) als Training, MaterializedSplitDataset(split_dir/'val',
      augment=False) fuer Validation - identische Klasse wie im APMT-
      split_dir-Pfad (T15), crop_config-Assert (DD#29/51) beibehalten.
      Checkpoint-Kriterium wechselt in diesem Pfad auf Val-IoU (vl['iou'] >
      best_val_iou + min_delta) statt Val-Loss - identisches Kriterium zu
      training_apmt.py's Teacher-IoU-Selektion (DD#51/56). Checkpoints
      speichern zusaetzlich val_iou (neben val_loss) fuer beide Pfade.
      IoU_val/CentroidDev_val-Logging (T16) unveraendert wiederverwendet -
      kein Zusatzaufwand, da validate_one_epoch() bereits beide Metriken
      liefert.
Verifikation: Kurzlauf (1 Epoche) von training.train(split_dir=...) UND
      training_apmt.APMTTrainer.train(split_dir=...) auf DEMSELBEN
      materialisierten Split-Ordner - beide fehlerfrei, Supervised-Lauf
      zeigt "Checkpoint-Kriterium: Val-IoU" und "Best model saved
      (Val-IoU: ...)" statt Val-Loss. Manifest-Abgleich: MaterializedSplit-
      Dataset(split_dir/'source').samples liefert VOR und NACH beiden
      Trainingslaeufen identische 18 Dateinamen (sorted-Vergleich, True) -
      Supervised und APMT konsumieren nachweislich dieselben Source-Dateien.
      Vollstaendige pytest-Suite (106 Tests) weiterhin gruen.
Affected files: Yang_Algorithmus/pipeline/training.py (train(), split_dir-
      Parameter, Checkpoint-Kriterium, Logging-Prints)
Test: Supervised- und APMT-Lauf auf demselben Split-Ordner referenzieren
      identische Source-Dateien (Manifest-Abgleich, verifiziert: True).

---

### T18 (Mixed-Ansatz): Test-Auswertung per Aufnahme + APMT-Eval-Runner — ERLEDIGT 29.07.2026
Problem: Kernbefund des Mixed-Experiments ist Stabilitaet ueber
      Betriebsbedingungen - Aggregate verdecken einbrechende Ordner.
      Holland ist auf Bad Frames selbst fehlzentriert. Zudem der alte
      offene TODO "APMT-Eval-Runner fehlt" (kein Pendant zu
      run_yang_eval.py fuer APMT-Checkpoints) - hier miterledigt.
Design-Entscheidungen (User-Rueckfrage vor Umsetzung):
      - Keine neuen Kennzahlen/Spalten: evaluate.SUMMARY_COLS (DD#49) bleibt
        UNVERAENDERT (Mean/Std, kein Median/Max) - Kompatibilitaet zu
        aggregate_yang.py/plot_results.py bleibt erhalten. "Verteilung"
        (T18-Anforderung) lebt stattdessen in einer Per-Frame-CSV pro
        kurz_id (frame_nr, x_center, y_center, deviation_px, deviation_mm).
      - "Delta Supervised vs. APMT" wird NICHT im Eval-Runner selbst
        berechnet, sondern in einem separaten Skript (Validierung/
        validierung.py), das zwei bereits erzeugte Summary-CSVs liest -
        entkoppelt, kein Zwang, bei jeder Einzelauswertung beide
        Checkpoints griffbereit zu haben.
Umsetzung:
      - run_apmt_eval.py (neu, Projektwurzel): liest split_manifest.csv
        (T14), gruppiert rolle=='test'-Zeilen nach kurz_id. Fuer jeden
        kurz_id: Holland-Ellipsendaten FRISCH aus der .mat (datensplit.
        _load_holland_data(), NIE mat_loader.py direkt) statt aus
        vorhandenen MASK_DIR/masks/-Dateien - funktioniert dadurch
        identisch fuer alte (A-G, haben Masken) und neue (L, M, haben
        KEINE vorhandenen Masken) Aufnahmen. GT-Maske wird aus den
        Holland-Ellipsen generiert (mask_generator.generate_ring_mask(),
        im selben Crop+Resize-Raum wie das Modell-Input) statt gelesen.
        Bad-Frame-Filterung VOR der Auswertung (datensplit.
        _filter_bad_frames(), dieselbe Funktion wie T14) - ausgeschlossene
        Frames werden pro Ordner geloggt (Konsolenausgabe, keine neue
        CSV-Spalte, siehe Design-Entscheidung oben). Inferenz via
        InferenceDataset + _load_model_from_checkpoint (beide aus
        mittelpunkt_csv.py wiederverwendet, DD#30) + mask_to_center()
        (T16, evaluate.py) fuer die Vorhersage; GT-Zentrum = Holland
        cage_outer.cx/cy (DD#34). Ergebnis pro kurz_id via
        evaluate.SUMMARY_COLS/append_summary_row (DD#49, unveraendert).
        --method sup/apmt (identisches Flag-Muster zu run_yang_eval.py).
      - Validierung/validierung.py (neu): compute_delta() liest zwei
        Summary-CSVs, matched per 'recording'-Spalte (=kurz_id), schreibt
        delta_iou/delta_centroid_dev_px/mm pro Aufnahme. Aufnahmen, die nur
        in einer der beiden Dateien vorkommen, werden mit Warnung
        uebersprungen statt eine unvollstaendige Zeile zu erzeugen.
        Diagnose-Entscheidungsdiagramm im Modul-Docstring referenziert
        (Kollaps trotz Mixed -> APMT-Mechanik; kein Kollaps + gute Werte ->
        altes Transfer-Setting war Ursache; kein Kollaps + Supervised
        gleichauf -> Mean-Teacher traegt nichts bei).
      - Non-ASCII-Fallstrick (analog DD#60): Δ/± in print()-Ausgaben
        durch ASCII ("Diff"/"+/-") ersetzt statt sys.stdout.reconfigure() -
        einfacher fuer ein eigenstaendiges Skript ohne die Box-Drawing-
        Abhaengigkeiten von run.py.
Verifikation: Handgebauter Mini-Split-Manifest (3+2 Test-Frames, kurz_id A/B,
      echte frame_nrs) + zwei synthetische Checkpoints (fake_sup mit
      'model'-Key, fake_apmt mit 'teacher_state_dict'-Key) - beide Methoden
      liefen fehlerfrei durch beide Pfade in _load_model_from_checkpoint.
      Assertion "n_evaluated + n_bad_excluded + n_missing_holland ==
      n_test_total" hielt in beiden Laeufen. Summary-CSV exakt
      SUMMARY_COLS-Schema (keine neuen Spalten), Per-Frame-CSV zeigt
      Verteilung. Validierung/validierung.py gegen die beiden erzeugten
      Summary-CSVs getestet - Delta-Zeilen korrekt berechnet. Vollstaendige
      pytest-Suite (106 Tests) weiterhin gruen.
Affected files: neu: run_apmt_eval.py, Validierung/validierung.py
Test: Pro validem Ordner eine Ergebniszeile (verifiziert: A, B); ausgewertete
      Frames + ausgeschlossene Bad Frames (+ fehlende Holland-Eintraege) =
      Test-Gesamtzahl laut Manifest (Assertion, haelt).

---

### T11: Aufnahmen-Registry — ERLEDIGT 29.07.2026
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

### T12: mat-Validierungs-Gate — ERLEDIGT 29.07.2026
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

### T13: paths.py auf flache Konvention umstellen — ERLEDIGT 29.07.2026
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

### T14: datensplit.py mit Strategy-Pattern — ERLEDIGT 29.07.2026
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

### T15: training_apmt.py auf materialisierten Split + DD#58-Sync — ERLEDIGT 29.07.2026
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

### T16: Val-Monitoring Mittelpunkt + zentrale mask_to_center() — ERLEDIGT 29.07.2026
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

### T17: Supervised SAM-UNet auf Split-Kontrakt — ERLEDIGT 29.07.2026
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

### T18: Test-Auswertung per Aufnahme + APMT-Eval-Runner — ERLEDIGT 29.07.2026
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

### T10: 4 Runs konfigurieren und starten — ERLEDIGT 29.07.2026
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

### ConvexHull durch Raw Contour ersetzen (Postprocessing) — ERLEDIGT 30.07.2026
Problem: centroid.extract_centroid_from_mask() verwendet cv2.convexHull()
    auf der RETR_EXTERNAL-Kontur vor dem Ellipsenfit. Die konvexe
    Hülle erzeugt einen systematischen Auswärts-Bias (False Positives
    werden voll mitgenommen, Einbuchtungen überbrückt). Bei guter
    Segmentierung (IoU >95%) ist dieser Bias die dominante
    Fehlerquelle statt Schutzmaßnahme.
Task:
1. In centroid.extract_centroid_from_mask():
    - cv2.convexHull()-Aufruf entfernen
    - Größte Kontur aus cv2.findContours(RETR_EXTERNAL,
    CHAIN_APPROX_NONE) direkt an cv2.fitEllipseDirect übergeben
    - Konturauswahl: max(contours, key=cv2.contourArea)
    (bereits vorhanden, nur Hull-Schritt entfällt)
    - Mindestpunktzahl für fitEllipseDirect (>=5) als Guard
    beibehalten
2. Degenerate Fälle: Verhalten unverändert — leere Maske /
    keine Kontur → (None, None), konsistent zu mask_to_center()
3. DD#6 in CLAUDE.md aktualisieren: "äußere Kontur direkt
    (ohne ConvexHull)" statt "ConvexHull → fitEllipseDirect"
4. WICHTIG: Alle bestehenden K1-Ergebnisse werden durch diese
    Änderung invalidiert. Nach Implementierung müssen alle
    Evaluationen (Supervised + APMT, alle Aufnahmen) neu
    durchlaufen werden.
Affected files: Yang_Algorithmus/centroid.py,
    CLAUDE.md (DD#6 Formulierung)
Test: Synthetischer Test — perfekte Ringmaske: Ergebnis identisch
    zu ConvexHull-Variante (konvexe Kontur, Hull ist No-Op).
    Ringmaske mit 1px-Einbuchtung: Raw Contour liefert leicht
    anderen Zentroid als ConvexHull (Bias-Differenz messbar).
    Ringmaske mit 1px-Vorsprung: Raw Contour Zentroid näher
    am wahren Zentrum als ConvexHull-Variante.

---

### Boundary IoU in Test-Eval integrieren — ERLEDIGT 30.07.2026
Problem: Region-IoU kann Kontur-Wackeln verdecken, das über den
      Ellipsenfit die Zentroid-Präzision beeinflusst. Boundary IoU
      (d=1px) diagnostiziert gezielt die Außenkontur-Qualität.
Task:
  1. Neue Hilfsfunktion in evaluate.py:
     fill_outer_contour(mask) -> filled_disc
       - cv2.findContours(mask, RETR_EXTERNAL, CHAIN_APPROX_NONE)
       - Größte Kontur auswählen (nach cv2.contourArea)
       - cv2.drawContours(..., thickness=cv2.FILLED) -> gefüllte Scheibe
       - Rückgabe: (filled_disc, n_contours)
       - Degenerate Fälle (leere Maske / keine Kontur): return (None, 0)
  2. Neue Funktion boundary_iou(pred_mask, gt_mask, d=1) -> (float, bool):
       - Beide Masken via fill_outer_contour() zur Scheibe konvertieren
       - Boundary-Streifen: morphologische Erosion (disk d=1px),
         XOR mit Original -> 1px-Rand
       - IoU nur auf den Boundary-Pixeln berechnen
       - Rückgabe: (boundary_iou_value, single_contour_flag)
       - single_contour: True wenn n_contours der Pred-Maske == 1,
         False wenn > 1
       - Degenerate (eine oder beide Masken None): return (NaN, False)
  3. In evaluate_recording_cross_domain() einhängen:
       - Pro Frame boundary_iou() aufrufen (nach argmax, vor/nach
         Ellipsenfit — Reihenfolge egal, ist unabhängig)
       - Neue Spalten in per-Frame B5-CSV: boundary_iou, single_contour
       - DD#36-Zeitmessung (inference_ms) NICHT beeinflussen —
         boundary_iou-Berechnung läuft außerhalb des gemessenen Blocks
  4. Auflösung: 512×512 (Netzwerk-Output, konsistent zum Ellipsenfit)
  5. GT-Symmetrie: Holland-Ringmaske wird identisch via
     fill_outer_contour() behandelt — beide Seiten gleich
Affected files: Yang_Algorithmus/evaluate.py
Test: Synthetischer Test: perfekte Ringmaske vs. um 1px verschobene
      Ringmaske -> boundary_iou < 1.0, single_contour=True.
      Leere Maske -> (NaN, False). Fragmentierte Maske (2 Konturen)
      -> single_contour=False, boundary_iou berechnet auf größter.
      Bestehende inference_ms-Werte unverändert (Diff-Check).

---

### centroid_dev_std in Aggregation — ERLEDIGT 30.07.2026
Problem: Aggregierte CSVs enthalten avg/min/max der Mittelpunkt-
      abweichung, aber keine Streuung — die Präzision (nicht nur
      Genauigkeit) ist für die Käfigorbit-Frage entscheidend.
Task:
  1. aggregate_yang.py: neue Spalte centroid_dev_std (np.std der
     per-Frame centroid_dev_mm-Werte über alle Frames einer Aufnahme,
     pro Run). Im 36-Spalten-Schema: centroid_dev_mm_std einfügen
     (analog zu bestehenden _avg/_min/_max-Spalten).
  2. aggregate_ouellet.py: analog centroid_dev_mm_std einfügen
     (14-Spalten-Schema erweitern).
  3. Neue Spalte boundary_iou_avg in beide Aggregations-Skripte
     aufnehmen (Mittelwert der per-Frame boundary_iou-Werte,
     NaN-Frames ignoriert).
Affected files: Validierung/aggregate_yang.py,
      Validierung/aggregate_ouellet.py
Test: Aggregierte CSV enthält neue Spalten; Werte plausibel
      (std > 0, boundary_iou_avg im Bereich [0, 1]).

---

### Full-Recording Eval-Modus (Orbit-Daten) — ERLEDIGT 30.07.2026
Problem: Bestehende Test-Eval-CSVs decken nur den Test-Split ab
      (~250 Frames). Für qualitative Käfigorbit-Visualisierungen
      (stabil/Rasseln/Tickling) werden alle validen Frames benötigt.
Task:
  1. Neues Skript oder Erweiterung des APMT-Eval-Runners (T18):
     --full-recording Flag (oder eigenständiges Skript, z.B.
     eval_full_recording.py)
  2. CLI-Argumente:
     - --checkpoint: voller Pfad zum best_model.pt (Teacher)
     - --recording: Aufnahme-Buchstabe (A–G, via RECORDING_LETTERS)
     - --output-dir: Zielverzeichnis für CSV
  3. Ablauf:
     - Alle validen Frames der Aufnahme laden (metadata.csv,
       flag='OK', KEIN Split — alle Frames)
     - Teacher-Modell laden, Inferenz auf 512×512
     - argmax → fill_outer_contour() → cv2.fitEllipseDirect → Zentroid
     - CSV-Output: frame_nr, x_center, y_center, inference_ms
     - Dateiname: {Aufnahme}_{method}_run_{run_index}_full.csv
       (Suffix _full ist Pflicht)
  4. Kein K1-Vergleich, kein Holland-Join — reine Vorhersagedaten
Affected files: neues Skript (z.B. Yang_Algorithmus/eval_full_recording.py
      oder Validierung/eval_full_recording.py), Yang_Algorithmus/evaluate.py
      (Import fill_outer_contour, mask_to_center)
Test: CSV enthält alle flag='OK'-Frames der Aufnahme (nicht nur
      Test-Split); Dateiname endet auf _full.csv; Frameanzahl
      stimmt mit metadata.csv flag='OK'-Count überein.

---

### aggregate_yang.py Kontaminationsschutz — ERLEDIGT 30.07.2026
Problem: _full-CSVs dürfen nicht in die K1-Aggregation einfließen,
      da sie alle Frames enthalten (inkl. Train/Val).
Task:
  1. Glob-Pattern in aggregate_yang.py prüfen und sicherstellen,
     dass *_full.csv explizit ausgeschlossen wird.
  2. Konkret: nach dem Glob ein Filter
     [f for f in files if not f.stem.endswith('_full')]
     oder äquivalent.
  3. Kommentar im Code: warum _full ausgeschlossen wird.
Affected files: Validierung/aggregate_yang.py
Test: _full.csv in Ergebnis-Ordner legen, aggregate_yang.py
      laufen lassen → CSV wird ignoriert, Aggregation unverändert.

---

### Orbit-Plot-Skript erstellen — ERLEDIGT 30.07.2026
Problem: Qualitative Visualisierung des Käfigverhaltens je Aufnahme
      benötigt zeitaufgelöste Orbit-Darstellung (Teacher vs. Holland).
Task:
  1. Neues Skript: Validierung/plot_orbit.py (eigenständig,
     NICHT in plot_results.py integrieren)
  2. CLI-Argumente:
     - --recording: Aufnahme-Buchstabe (A–G)
     - --yang-csv: Pfad zur _full.csv (Teacher-Vorhersage)
     - --mat-file: Pfad zur evalParam.mat (Holland-Referenz)
     - --output: Output-Pfad für SVG/PNG
  3. Plot-Spezifikation:
     - Scatterplot: x = x_center, y = y_center (px, 512er-Koordinaten)
     - Teacher-Punkte: Farbverlauf über frame_nr (-1500 → +1500),
       Colormap z.B. viridis, Colorbar mit Frame-Achse
     - Holland-Punkte: einheitlich grau, alpha ~0.3, als Referenz
     - Lagerzentrum: großer schwarzer Marker (aus .mat,
       x_bearing_center / y_bearing_center)
     - Legende: "Teacher (Mixed)" / "Referenz (Holland)"
     - Kein Titel (konsistent mit Plot 1–3)
     - Keine Verbindungslinien
  4. Holland-Frames: alle validen Frames aus EvalParams
     (nicht nur Test-Split — konsistent zu Option B)
Affected files: neues Skript Validierung/plot_orbit.py
Test: Output-SVG zeigt Farbverlauf (visuell prüfen);
      Colorbar vorhanden; Holland in Grau; Lagerzentrum-Marker
      sichtbar und größer als Scatter-Punkte.

---

### T19: run_apmt_eval.py – Boundary IoU + --recording-Filter — ERLEDIGT 30.07.2026
Problem: Boundary IoU ist nur im alten run_yang_eval.py-Pfad (RECORDINGS
      A–G) verdrahtet, nicht im Split-Kontrakt-Pfad. Für Mixed-Ansatz-
      Checkpoints existiert kein Weg, Boundary IoU zu bekommen.
      Zusätzlich wertet run_apmt_eval.py immer alle Test-Aufnahmen im
      Manifest aus – kein Flag für gezielte Einzelauswertung.
Task: 1) Boundary IoU in eval_recording_mixed() ergänzen:
         - fill_outer_contour()/boundary_iou() aus dem bestehenden Modul
           IMPORTIEREN (dieselben Funktionen wie
           evaluate_recording_cross_domain() – keine Kopie, ein
           Importpfad, damit beide Eval-Pfade identisch rechnen).
         - GT-Masken: exakt denselben Pfad/Mechanismus nutzen, über den
           die bestehende Pixel-IoU im Summary berechnet wird – KEINE
           zweite Masken-Erzeugungslogik einführen.
         - Bad Frames: von der Boundary-IoU-Berechnung ausschließen,
           konsistent zur bestehenden Ausschlussregel im Skript.
         - Neue Spalten in Summary (pro kurz_id) und optional perframe-CSV,
           Benennung identisch zum cross_domain-Pendant.
      2) SUMMARY_COLS-Schemaerweiterung (DD#49): append_summary_row()
         gegen bestehende Summary-CSVs absichern – bei Spalten-Mismatch
         Fehler mit klarer Meldung ODER Migration (alte Zeilen mit
         Leerwert auffüllen), NICHT stilles Anhängen versetzter Spalten.
         Gewählte Variante im Code kommentieren.
      3) --recording-Filter (wiederholbar, z.B. --recording C03
         --recording F01): validiert gegen kurz_ids mit Test-Rolle im
         split_manifest.csv; unbekannte ID → Fehler mit Liste gültiger
         IDs; ohne Flag unverändert alle.
Affected files: run_apmt_eval.py; ggf. evaluate.py (SUMMARY_COLS)
Test: (a) Eval-Lauf auf run1_seed1 liefert Boundary-IoU-Werte für alle
      Test-kurz_ids; für einen Referenz-Frame stimmt der Wert mit einem
      manuellen Aufruf von boundary_iou() überein.
      (b) --recording mit einer kurz_id wertet exakt diese aus
      (Summary enthält genau eine neue Zeile); unbekannte ID bricht
      mit Fehlermeldung ab.
      (c) Anhängen an eine vor der Erweiterung erzeugte Summary-CSV
      erzeugt keinen stillen Spaltenversatz (Fehler oder Migration
      greift nachweislich).

### T20: _boundary_band() Korrektur – symmetrisch statt inner-only — ERLEDIGT 02.08.2026
Problem: _boundary_band() in evaluate.py berechnete den Boundary-Streifen
      inner-only (filled XOR erode): nur d Pixel nach innen. Cheng et al.
      2021 definieren A_d als alle Pixel innerhalb Distanz d von der
      Konturlinie – beidseitig. Bei d=1 (Default) war der Streifen dadurch
      nur einseitig 1 Pixel breit statt je 1 Pixel innen UND außen.
Fix: _boundary_band() auf Modulebene gezogen (vorher nested in
      boundary_iou()), Signatur (filled, d=1), und Streifenbildung auf
      symmetrisch umgestellt:
          dilated = cv2.dilate(filled, kernel)
          eroded  = cv2.erode(filled, kernel)
          return (dilated ^ eroded).astype(bool)
      Docstrings (Funktion + boundary_iou()) auf "symmetrischer Streifen je
      d Pixel nach innen und außen, d=1 → Gesamtbreite 2 Pixel" aktualisiert.
Wertänderung Referenz-Frame (GT-Scheibe cx=cy=100, r=80; Pred um 1 px
      nach x verschoben, cx=101; d=1):
          ALT (inner-only):  boundary_iou = 0.1710
          NEU (symmetrisch): boundary_iou = 0.4764
      (aktuelle Funktion liefert 0.4764 = NEU, verifiziert.)
Breaking Change: alle mit der inner-only-Variante berechneten
      Boundary-IoU-Werte (run_yang_eval.py Transfer-Läufe, run_apmt_eval.py
      Mixed-Ansatz) sind mit den neuen Werten NICHT vergleichbar und müssen
      neu ausgewertet werden. Für den Mixed-Ansatz existiert zum jetzigen
      Zeitpunkt noch kein Checkpoint (offenes TODO "reale Trainingsläufe"),
      und die K1/Transfer-Boundary-IoU-CSVs stehen nach dem ConvexHull-Fix
      (DD#6) ohnehin auf der Re-Eval-Liste – die T20-Neuauswertung fällt mit
      dieser bereits offenen Neuauswertung zusammen (run_yang_eval.py /
      run_apmt_eval.py profitieren automatisch über denselben Import, sobald
      Checkpoints vorliegen). KEINE Vergleiche alt (inner-only) ↔ neu
      (symmetrisch).
Affected files: Yang_Algorithmus/pipeline/evaluate.py (_boundary_band als
      Modul-Funktion + boundary_iou-Docstring); run_yang_eval.py /
      run_apmt_eval.py profitieren automatisch (gleicher Import).
Test: Yang_Algorithmus/tests/test_evaluate_boundary_iou.py – neuer Test
      test_boundary_band_symmetric_inside_and_outside_contour (gefüllte
      10×10-Scheibe, d=1 → Streifen enthält Pixel sowohl innerhalb als auch
      außerhalb der Originalkontur). Alle 8 Tests grün.

---

### Ellipsenparameter in per-Frame-CSV + single_contour in Summary — ERLEDIGT 03.08.2026
Problem: Per-Frame-CSV enthält nur Mittelpunkt (x_center, y_center),
      aber nicht die vollständigen Ellipsenparameter (a, b, angle_deg),
      die für die spätere Kontaktstellenanalyse (V6) benötigt werden.
      single_contour ist eine per-Frame-Spalte, deren Einzelwerte
      kaum interpretiert werden — relevanter ist der Anteil pro
      Aufnahme als Qualitätsindikator in der Summary-CSV.
Task:
  1. centroid.py — extract_centroid_from_mask() erweitern:
     - Aktuell: return (cx, cy) oder (None, None)
     - Neu: return (cx, cy, a, b, angle_deg) oder
       (None, None, None, None, None)
     - cv2.fitEllipseDirect liefert ((cx,cy), (w,h), angle) —
       a = w/2, b = h/2 (Halbachsen), angle_deg = angle
       (bereits in Grad, Konvention prüfen: OpenCV gibt Winkel
       der Hauptachse in Grad zurück, Wertebereich [0, 180))
     - Alle bestehenden Call-Sites anpassen (Unpacking cx,cy → 
       cx,cy,a,b,angle oder nur cx,cy = result[:2] wo die
       Ellipsenparameter nicht gebraucht werden)
  2. evaluate.py — mask_to_center():
     - Aktuell: return (cx, cy) via extract_centroid_from_mask()
     - Neu: return (cx, cy, a, b, angle_deg)
     - Alle Call-Sites in training.py, training_apmt.py,
       evaluate.py prüfen — dort wird nur (cx, cy) gebraucht,
       also Unpacking anpassen: cx, cy, *_ = mask_to_center(...)
       oder cx, cy = mask_to_center(...)[:2]
  3. run_apmt_eval.py — eval_recording_mixed():
     - Per-Frame-CSV neue Spalten: a, b, angle_deg
       (nach x_center, y_center, vor inference_ms)
     - Spalte single_contour aus per-Frame-CSV ENTFERNEN
     - Intern: single_contour-Zähler pro Aufnahme mitführen
       (n_single / n_evaluated * 100 = single_contour_pct)
     - single_contour_pct ins result-Dict für Summary
  4. evaluate.py — evaluate_recording_cross_domain():
     - Per-Frame-CSV (B5-Pfad): analog a, b, angle_deg ergänzen,
       single_contour aus per-Frame entfernen
     - single_contour_pct intern berechnen und ans result-Dict
       anhängen (für Summary, falls Transfer-Task-Pfad genutzt)
  5. evaluate.py — SUMMARY_COLS erweitern:
     - single_contour_pct anhängen (nach boundary_iou_avg)
     - Schema-Guard in append_summary_row() greift automatisch
       bei alten CSVs (DD#75 Mechanismus, ValueError bei Mismatch)
  6. eval_full_recording.py:
     - Per-Frame-CSV (frame_nr, x_center, y_center, inference_ms)
       um a, b, angle_deg erweitern — kein single_contour
       (dort gibt es kein GT)
  7. Tests aktualisieren:
     - test_centroid.py: Rückgabewert-Assertions auf 5-Tupel
     - test_evaluate_boundary_iou.py: fill_outer_contour()-Tests
       unverändert; boundary_iou() unverändert; aber Call-Sites
       von mask_to_center() in evaluate.py anpassen falls betroffen
     - test_run_apmt_eval.py: per-Frame-CSV Spaltenprüfung
       (a/b/angle_deg vorhanden, single_contour NICHT vorhanden)
     - test_evaluate_summary_schema.py: SUMMARY_COLS enthält
       single_contour_pct; Schema-Guard-Test mit alter CSV
       ohne single_contour_pct wirft ValueError
  8. Downstream-Kompatibilität prüfen:
     - aggregate_yang.py: liest per-Frame-CSV für boundary_iou_avg
       (DD#71) — neue Spalten stören nicht (liest per Spaltenname)
     - aggregate_ouellet.py: nicht betroffen (Ouellet-CSV separat)
     - plot_results.py: liest per Spaltenname, nicht betroffen
     - plot_orbit.py: liest x_center/y_center aus _full.csv,
       neue Spalten stören nicht
     - mittelpunkt_csv.py: eigener Pfad, prüfen ob
       mask_to_center()-Unpacking angepasst werden muss
     - validierung.py: liest Summary-CSV, neue Spalte wird
       ignoriert (kein delta_single_contour_pct nötig)
Affected files: Yang_Algorithmus/centroid.py,
      Yang_Algorithmus/pipeline/evaluate.py,
      Yang_Algorithmus/tools/mittelpunkt_csv.py,
      Yang_Algorithmus/tools/eval_full_recording.py,
      run_apmt_eval.py,
      Yang_Algorithmus/tests/test_centroid.py,
      Yang_Algorithmus/tests/test_evaluate_boundary_iou.py,
      Yang_Algorithmus/tests/test_evaluate_summary_schema.py,
      tests/test_run_apmt_eval.py
Test: (a) Per-Frame-CSV aus run_apmt_eval.py enthält Spalten
      frame_nr, x_center, y_center, a, b, angle_deg, inference_ms,
      boundary_iou — KEINE single_contour-Spalte.
      (b) Summary-CSV enthält single_contour_pct; Wert plausibel
      (0–100, bei guter Segmentierung nahe 100).
      (c) Synthetischer Test: perfekte Ringmaske → a, b konsistent
      mit bekanntem Radius; angle_deg im Bereich [0, 180).
      (d) Degenerate: leere Maske → a=NaN, b=NaN, angle_deg=NaN
      in CSV (oder Zeile übersprungen, konsistent zu cx/cy-Handling).
      (e) Anhängen an alte Summary-CSV ohne single_contour_pct →
      ValueError (Schema-Guard).

---

### U0 – Abgabestand sichern + Referenzen erzeugen — ERLEDIGT 27.09.2026

**Problem:** Der Umbau verschiebt, löscht und refaktoriert Inferenz- und Eval-Code. Ohne eingefrorenen Ausgangsstand und ohne Referenzergebnisse lässt sich weder die Arbeit reproduzieren noch nachweisen, dass der Umbau keine Mittelpunkte verändert.

**Task:**
- Git-Tag `abgabe-2026-08-31` auf den Commit setzen, der den Abgabestand abbildet; Tag pushen
- Aktuellen Working Tree committen (uncommitted CLAUDE_bereinigung.md etc.), damit der Umbau auf sauberem Stand startet
- Referenz A (apply): mit dem ALTEN `eval_full_recording.py` für eine Aufnahme (eine valide kurz_id) und einen finalen APMT-Checkpoint die Vorhersage-CSV erzeugen → `referenz/apply_ref.csv` (außerhalb des Repos ablegen)
- Referenz B (evaluate): mit dem ALTEN `run_apmt_eval.py` für denselben Split und denselben Checkpoint die Summary-CSV erzeugen (oder vorhandene `yang_eval_summary_apmt_run1.csv` als Referenz festhalten) → `referenz/eval_ref.csv`
- Verwendete Aufnahme, Checkpoint-Pfad und CLI-Aufrufe in `referenz/README.txt` notieren

**Affected files:** keine Codeänderung; Git-Tag, externer Ordner `referenz/`

**Test:** `git tag -l` zeigt den Tag; beide Referenz-CSVs existieren und sind nicht leer.

---

### U1 – Löschliste abarbeiten — ERLEDIGT 27.09.2026

**Problem:** Das Repo enthält Arbeitsartefakte, gelöschte Methoden (leeres Ouellet_Algorithmus/), Transfer-/Yang-Repro-Legacy und nicht-finale Trainingsläufe. Für Christiane und eine Nachfolgerin ist nicht erkennbar, was relevant ist.

**Task:**
- Löschen: `sss`, `YANG-ANALYSE.md`, `Yang_Algorithmus/Yang_Algorithmus.tex`, `run_yang_repro_chain.sh`, `Ouellet_Algorithmus/`, Legacy-Ordner `checkpoints/`
- `CLAUDE_bereinigung.md` erst in U6 löschen (wird für Doku noch gebraucht)
- Löschen: `tools/debug_teacher_heatmap.py`, `tools/analyze_apmt_supervised_metrik.py`
- `datensplit.split_transfer()` inkl. zugehöriger Hilfsfunktionen löschen; prüfen, dass `split_mixed()`/`materialize()` nichts davon importieren
- WSMT: prüfen, ob in `config.py`/`training_apmt.py` noch WSMT-Zweige existieren, die im Mixed-Ansatz nie liefen → entfernen
- `dataset.py`: Legacy `split_dataset()`/`get_dataloaders()` (Source-Legacy-Split) nur löschen, wenn kein Import mehr darauf verweist (`MaterializedSplitDataset`, `UnlabeledCageDataset` bleiben)
- experiments/: nur die 10 finalen Mixed-Läufe behalten (5 Seeds × `sam_unet_supervised_mixed` + `sam_unet_apmt_mixed`, je `checkpoints/` + `config.json`); diese nach außerhalb des Repos kopieren (Übergabe-Ordner). Alles andere löschen (Smoketests, `sam_unet_apmt`, `sam_unet_apmt_yang_repro`, `sam_unet_supervised`)
- Tests löschen, die gelöschte Funktionen testen
- NICHT in U1 löschen: `mittelpunkt_csv.py`, `eval_full_recording.py`, `RECORDINGS`/`RECORDING_LETTERS` (erst U3, da noch importiert)
- Prüf-Grep dokumentieren: `grep -rn "\['config'\]" --include=*.py .` → sicherstellen, dass kein Skript Pfade (`split_dir`, `checkpoint_dir`, `log_dir`) aus `ckpt['config']` liest

**Affected files:** Root, `datensplit.py`, `Yang_Algorithmus/config.py`, `training_apmt.py`, `pipeline/dataset.py`, `tools/`, `experiments/`, `tests/`

**Test:** `pytest` grün; `python -m ... run_mixed_apmt --help` und `run_apmt_eval.py --help` laufen ohne ImportError.

---

### U2 – Paketstruktur per git mv — ERLEDIGT 27.09.2026

**Problem:** Die Struktur folgt der Entstehungsgeschichte (Yang_Algorithmus/ nach Paper benannt, Bibliothekslogik im Root, zwei Test-Orte, Output im Quellbaum).

**Task:**
- Alle Verschiebungen mit `git mv` (History bleibt erhalten); Bezeichner/Dateinamen englisch
- Zielstruktur:
  - `kaefigdynamik/config.py` ← `Yang_Algorithmus/config.py` (TrainConfig); `paths.py` → `kaefigdynamik/paths.py`
  - `kaefigdynamik/io/` ← `mat_loader/` (mat_loader, eval_params, frame_alignment)
  - `kaefigdynamik/data/registry.py` ← `build_registry.py` + `validate_mat.py`
  - `kaefigdynamik/data/split.py` ← `datensplit.py` + Logik aus `tools/build_target_test_manifests.py`
  - `kaefigdynamik/data/masks.py` ← `pipeline/mask_generator.py`
  - `kaefigdynamik/data/crop.py` ← Logik aus `tools/crop_selector.py` + `tools/confirm_crop_all.py`
  - `kaefigdynamik/data/dataset.py` ← `pipeline/dataset.py`
  - `kaefigdynamik/model/sam_unet.py` ← `pipeline/model.py`
  - `kaefigdynamik/training/` ← `training.py`, `training_apmt.py`, `training_utils.py`
  - `kaefigdynamik/inference/centroid.py` ← `pipeline/centroid.py`
  - `kaefigdynamik/evaluation/metrics.py` ← `pipeline/evaluate.py`
  - `kaefigdynamik/evaluation/compare.py` ← `Validierung/validierung.py`
  - `kaefigdynamik/visualization/` ← `tools/visualisierung.py`, `Validierung/plot_orbit.py`
  - `diagnostics/` ← `tools/diagnose_teacher.py`, `tools/analyze_apmt_adaptation.py`
  - `tests/unit/` ← `Yang_Algorithmus/tests/*` + `tests/test_run_apmt_eval.py`
  - `tests/verification/` ← `Yang_Algorithmus/verification/*`
- `tools/analyze_contour_profile.py` bleibt vorerst liegen (wird in U5 zu `scripts/apply/check_contour.py`)
- Alle Imports auf `kaefigdynamik.*` umstellen; `outputs/` anlegen und in `.gitignore` aufnehmen (inkl. `experiments/`)
- Verhalten NICHT ändern — reine Verschiebung

**Affected files:** alle `.py`-Dateien (Imports), `.gitignore`

**Test:** `pytest tests/` grün; `grep -rn "Yang_Algorithmus\|mat_loader\|from datensplit\|import paths" --include=*.py .` liefert keine Treffer mehr.

---

### U3 – Inferenzkern extrahieren — ERLEDIGT 27.09.2026

**Problem:** `mittelpunkt_csv.py` und `eval_full_recording.py` sind nahezu identisch (gleiche Bausteine, andere Frame-Auswahl) und hängen an `RECORDINGS` (A–G, Transfer-Legacy). Die Frame-Auswahl über `metadata.csv`/`flag=='OK'` setzt eine `.mat` voraus und ist für neue Aufnahmen unbrauchbar. `run_apmt_eval.py` importiert `InferenceDataset`, `_load_model_from_checkpoint`, `_parse_frame_nr` direkt aus `mittelpunkt_csv.py`.

**Task:**
- Neue Module:
  - `kaefigdynamik/inference/model_loading.py` ← `_load_model_from_checkpoint` (unverändert)
  - `kaefigdynamik/inference/dataset.py` ← `InferenceDataset`, `_parse_frame_nr` (unverändert)
  - `kaefigdynamik/inference/predict.py` ← `run_inference()` (unverändert; `eval_frame_set` optional, `None` = alle TIFs im Ordner)
- `run_apmt_eval.py` (→ wird in U5 `scripts/train/evaluate.py`) auf die neuen Imports umstellen; Eval-Loop NICHT anfassen (Entscheidung: Option (i), Duplikat Forward-Pass/Ellipsenfit bleibt bewusst bestehen)
- Danach löschen: `tools/mittelpunkt_csv.py`, `tools/eval_full_recording.py`, `@test_split`/`@target_test_split`-Logik, `_full`-Suffix/Kontaminationsschutz, `RECORDINGS`/`RECORDING_LETTERS`/`RECORDINGS_BY_NAME`/`letter_to_path` aus `paths.py`
- Kommentar in `model_loading.py` (Deutsch): Supervised-Zweig rekonstruiert die Architektur aus aktuellen `TrainConfig()`-Defaults, nicht aus dem Checkpoint → Änderung dieser Defaults macht bestehende Supervised-Checkpoints unladbar (strict-Load bricht mit Size-Mismatch ab)
- Tests für die verschobenen Funktionen nach `tests/unit/` mitziehen/anpassen

**Affected files:** `kaefigdynamik/inference/*`, `run_apmt_eval.py`, `kaefigdynamik/paths.py`, `tests/unit/test_mittelpunkt_csv.py` (→ umbenennen), `tests/unit/test_run_apmt_eval.py`, `tests/unit/test_eval_full_recording.py` (löschen oder überführen)

**Test:** `pytest` grün; `grep -rn "RECORDINGS\|RECORDING_LETTERS\|mittelpunkt_csv\|eval_full_recording" --include=*.py .` ohne Treffer.

---

### U4 – Pfade aus YAML — ERLEDIGT 27.09.2026

**Problem:** `paths.py` enthält feste Pfade (`D:/Masterthesis/...`). Auf Christianes Rechner läuft der Code nicht ohne Codeänderung.

**Task:**
- `kaefigdynamik/paths.py` liest Basispfade aus `config/paths.yaml` (Pfad zur YAML optional über Umgebungsvariable `KAEFIGDYNAMIK_CONFIG` überschreibbar)
- `config/paths.example.yaml` mit allen Schlüsseln und deutschen Kommentaren ins Repo; `config/paths.yaml` in `.gitignore`
- Klare Fehlermeldung (Deutsch), wenn `paths.yaml` fehlt: Hinweis auf `paths.example.yaml`
- Pfade, die nur der Trainingspfad braucht (`.mat`, Registry, Masken, Splits), dürfen beim Anwendungspfad nicht erforderlich sein → erst bei Zugriff prüfen, nicht beim Import
- Alle Funktionen (`get_aufnahme()`, `list_tif_frames()`, `load_aufnahmen_registry()`) bleiben mit gleicher Signatur

**Affected files:** `kaefigdynamik/paths.py`, `config/paths.example.yaml`, `.gitignore`

**Test:** Unit-Test: fehlende YAML → verständliche Fehlermeldung; YAML nur mit Anwendungs-Schlüsseln → Import von `kaefigdynamik.inference` funktioniert.

---

### U5 – Einstiegsskripte prepare/apply/train — ERLEDIGT 27.09.2026

**Problem:** Es gibt keinen erkennbaren Einstieg. Für neue Aufnahmen existiert kein Skript, das nur mit Ordnerpfad, Crop und Checkpoint arbeitet.

**Task:**
- `scripts/prepare/select_crop.py`, `scripts/prepare/confirm_crop.py` ← aus `kaefigdynamik/data/crop.py`; zeigen ersten Frame + Crop-Overlay zur Prüfung (beide Pfade)
- `scripts/apply/predict_centroids.py --tif_dir --checkpoint --crop_config --out`:
  - `InferenceDataset(tif_dir, crop_config, eval_frame_set=None)` → `run_inference()`
  - Crop-Bestätigung standardmäßig aktiv, `--skip-crop-confirm` optional
  - Abbruch mit deutscher Fehlermeldung, wenn Dateinamen nicht der Frame-Nummer-Konvention (DD#15, `_parse_frame_nr`) entsprechen — kein stilles Überspringen
  - Ausgabe px in Originalbild-Koordinaten (Rückrechnung Crop + Resize wie bisher); Spaltennamen wie bisher in `eval_full_recording.py`; keine mm-Ausgabe
  - Verwendete `crop_config.json` neben die Ergebnis-CSV kopieren
- `scripts/apply/plot_orbit.py` ← liest die CSV aus `predict_centroids.py` (Dateinamens-Erwartung `_full` anpassen)
- `scripts/apply/check_contour.py` ← `tools/analyze_contour_profile.py` (visuelle Qualitätsprüfung ohne GT)
- `scripts/train/`: `build_registry.py`, `generate_masks.py`, `make_split.py` (materialize), `train.py --method sup|apmt` (← `run_mixed_apmt.py`), `evaluate.py` (← `run_apmt_eval.py`), `compare.py` (← evaluation/compare)
- Jedes Skript: `argparse` mit deutscher Hilfe, nur dünner Wrapper um Paketfunktionen

**Affected files:** `scripts/**`, `run_mixed_apmt.py`, `run_apmt_eval.py` (verschoben), `tools/` (danach leer → löschen)

**Test:** `--help` aller Skripte läuft; `predict_centroids.py` auf einem TIF-Ordner OHNE `.mat`/`metadata.csv` erzeugt CSV + kopierte `crop_config.json`; Ordner mit falsch benannten Dateien → Abbruch mit Fehlermeldung.

---

### U6 – README, environment.yml, Doku — ERLEDIGT 27.09.2026

**Problem:** Ohne README und Umgebungsdefinition kann Christiane nicht starten; eine Nachfolgerin kennt die bekannten Fallstricke nicht.

**Task:**
- `README.md` (Deutsch), Reihenfolge:
  1. Zweck + Verweis auf die Masterarbeit und Git-Tag `abgabe-2026-08-31`
  2. Installation (`environment.yml`), `paths.yaml` anlegen
  3. **Pfad „Anwenden"** (zuerst): Crop → `predict_centroids` → `plot_orbit`/`check_contour`; Dateinamen-Konvention der TIFs; Ausgabe in px (Originalbild-Koordinaten), mm-Umrechnung erfolgt nachgelagert
  4. Checkpoints: Tabelle der 10 finalen Läufe (Methode, Seed, IoU, Mittelpunktabweichung aus der Arbeit); Platzhalter Ablageort + Größe; Modellwahl manuell nach visueller Prüfung
  5. Pfad „Trainieren" (braucht `.mat`): Registry → Masken → Split → Training → Evaluation; `flag=='OK'` als Qualitätsfilter der Trainingslabels erklären
  6. Gültigkeitsbereich: gleicher Prüfstand + Kameraeinstellung; bei Änderungen Rücksprache, ggf. Nachtraining (APMT)
  7. Hinweise für Nachfolge: SAM = Spatial Attention Module (Yang et al.), nicht Segment Anything; Supervised-Loader nutzt `TrainConfig()`-Defaults; doppelter Forward-Pass in `evaluate.py` und `inference/predict.py` (bewusst, TODO Vereinheitlichung); TODO Qualitätsmerkmal je Frame in der apply-CSV; TODO Metrik-Auswertung ganzer Aufnahmen per kurz_id
  8. Mapping-Tabelle alte → neue Dateipfade (Bezug zur Arbeit)
- `environment.yml` aus der Trainingsumgebung exportieren und auf direkte Abhängigkeiten reduzieren
- Docstrings/Kommentare/CLI-Hilfe in allen verschobenen und neuen Dateien auf Deutsch prüfen bzw. ergänzen (NumPy-Stil)
- `CLAUDE_bereinigung.md` löschen

**Affected files:** `README.md`, `environment.yml`, alle `.py`-Dateien (Doku), `CLAUDE_bereinigung.md`

**Test:** Frische Umgebung aus `environment.yml` + nur README-Anleitung → `predict_centroids.py` läuft durch (idealerweise auf zweitem Rechner oder in neuem Env).

---

### U7 – Regressionstests + Abnahme — ERLEDIGT 27.09.2026

**Problem:** U3 refaktoriert die Inferenz; ohne Vergleich mit dem Abgabestand ist nicht belegt, dass Christiane dieselben Mittelpunkte erhält wie in der Arbeit.

**Task:**
- Apply-Regression: `predict_centroids.py` mit derselben Aufnahme + Checkpoint wie U0 → Vergleich mit `referenz/apply_ref.csv` auf der **Schnittmenge der Frames** (neu = alle TIFs, alt = nur `flag=='OK'`); Mittelpunkte identisch (Toleranz 1e-6 px); zusätzliche Frames nur in der neuen CSV sind erwartet
- Eval-Regression: `scripts/train/evaluate.py` mit demselben Split + Checkpoint → Vergleich mit `referenz/eval_ref.csv` (IoU, Boundary-IoU, Mittelpunktabweichung identisch)
- Vergleich als Skript `tests/verification/verify_handover_regression.py` festhalten
- Abschluss: Tag `uebergabe-v1.0` setzen

**Affected files:** `tests/verification/verify_handover_regression.py`

**Test:** Beide Vergleiche ohne Abweichung. Bei Abweichung: NICHT übergeben, Ursache in U2/U3 suchen.

---

### U8 – CLAUDE.md-Altlasten bereinigen — ERLEDIGT 27.09.2026

**Problem:** Repo-Umbau Variante B (U0–U7) hat Struktur, Pfade und Konventionen fundamental geändert (kaefigdynamik/-Package, config/paths.yaml, kurz_id-Registry statt RECORDINGS, Ouellet_Algorithmus/ gelöscht). CLAUDE.md selbst ist dadurch in weiten Teilen (Project Overview, Directory Structure, Data Flow, Key Configuration, Running the Pipelines, Design Decisions 1–76) auf dem Vor-Umbau-Stand eingefroren und beschreibt teils nicht mehr existierenden Code.

**Task:**
- Project Overview: Ouellet_Algorithmus als aktive zweite Methode entfernen/als verworfen kennzeichnen (in U1 gelöscht)
- Directory Structure durch aktuellen kaefigdynamik/-Baum ersetzen oder durch Verweis auf README.md ersetzen
- Data Flow / Key Configuration / Running the Pipelines auf scripts/{prepare,apply,train}/*-Einstiegspunkte + config/paths.yaml umstellen
- Design Decisions 1–76 durchgehen: die, die auf gelöschte/verschobene Symbole verweisen (mat_loader.py, RECORDINGS, mittelpunkt_csv.py, Ouellet_Algorithmus/), mit einem Supersession-Hinweis versehen statt sie zu löschen (Historie bleibt nachvollziehbar)

**Affected files:** CLAUDE.md

**Test:** Kein Verweis in CLAUDE.md mehr auf einen von `git log --diff-filter=D` als gelöscht gezeigten Pfad, ohne Supersession-Hinweis.