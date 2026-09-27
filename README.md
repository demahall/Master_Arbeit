# Bildbasierte Auswertung von Käfigmittelpunkt beim Schrägkugellagern in Motorspindeln

## 1. Zweck

Dieses Repository enthält den Code zur Masterarbeit *"Optimierung eines
bildbasierten Erkennungs- und Bewertungsverfahrens mittels Computer Vision
zur Analyse und Detektion der Käfigdynamik von Schrägkugellagern in
Motorspindeln"* (Danil Almahalli). Es ersetzt das bisherige, manuelle
Holland-Verfahren (MATLAB, ca. 3h pro 3000 Bilder) durch ein trainiertes
SAM-UNet-Segmentierungsmodell (Yang et al., APMT-Domänenadaption), das
denselben Käfigmittelpunkt in Sekunden statt Stunden bestimmt.

Der Abgabestand zur Masterarbeit ist als Git-Tag **`abgabe-2026-08-31`**
eingefroren:

```powershell
git checkout abgabe-2026-08-31   # historischen Stand ansehen, dann zurück zu main
```

Das vorliegende `main` enthält zusätzlich den Repo-Umbau für die Übergabe
(Paketstruktur `kaefigdynamik/`, konfigurierbare Pfade, Einstiegsskripte
unter `scripts/`) - die Modell-Ergebnisse selbst sind identisch zum
Abgabestand (siehe U7-Regressionstest, sofern bereits durchgeführt).

---

## 2. Installation

```powershell
git clone https://git.rwth-aachen.de/danil.almahalli/almahalli_thesis.git
cd almahalli_thesis

conda env create -f environment.yml
conda activate kaefigdynamik
```

Für GPU-Training torch anschließend mit dem zur eigenen CUDA-Version
passenden Build neu installieren (siehe Kommentar in `environment.yml`):

```powershell
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

### Pfad-Konfiguration anlegen

Nur für den Pfad **"Trainieren"** nötig (Registry, `.mat`, Masken, Splits) -
für den Pfad **"Anwenden"** (Abschnitt 3) kann dieser Schritt übersprungen
werden, `predict_centroids.py` & Co. brauchen keine `paths.yaml`.

```powershell
copy config\paths.example.yaml config\paths.yaml
notepad config\paths.yaml   # base_dir an die lokale Umgebung anpassen
```

`config/paths.yaml` ist in `.gitignore` (rechnerspezifisch, gehört nicht ins
Repo). Alternativ kann der Pfad zur Konfigurationsdatei über die
Umgebungsvariable `KAEFIGDYNAMIK_CONFIG` frei gewählt werden.

---

## 3. Pfad "Anwenden" (neue Aufnahme → Käfigmittelpunkte)

Dies ist der Weg für den **laufenden Betrieb**: eine neue Aufnahme
(TIF-Ordner) wird mit einem bereits trainierten Checkpoint ausgewertet.
Kein `config/paths.yaml`, kein `.mat`, keine `metadata.csv` nötig.

### Voraussetzung: Dateinamens-Konvention der TIFs

Jede `.tif`-Datei muss auf `<...><ggf. Minus><Ziffern>.tif` enden, z.B.
`Y Camera-000123.tif` (frame_nr = -123) oder `Y Camera000123.tif`
(frame_nr = 123). `predict_centroids.py` bricht mit einer Fehlermeldung ab,
wenn eine Datei nicht passt - **keine Datei wird still übersprungen**.

### Schritt 1 – Crop festlegen (einmalig pro Aufnahme-Serie)

```powershell
python -m scripts.prepare.select_crop --tif_dir <TIF-Ordner> --output crop_config.json
```

Öffnet das erste Bild, Crop-Box per Maus platzieren (siehe
`kaefigdynamik/data/crop.py` für die Bedienung: Klick=Mittelpunkt,
Maus=Größe, Klick=fixieren, Enter=speichern). Bei einer neuen Aufnahme mit
identischem Kameraaufbau kann eine vorhandene `crop_config.json` einfach
wiederverwendet werden - zur Kontrolle:

```powershell
python -m scripts.prepare.confirm_crop --tif_dir <TIF-Ordner> --crop_config crop_config.json
```

### Schritt 2 – Käfigmittelpunkte berechnen

```powershell
python -m scripts.apply.predict_centroids ^
    --tif_dir <TIF-Ordner> ^
    --checkpoint <Pfad zu best_model.pt, siehe Abschnitt 4> ^
    --crop_config crop_config.json ^
    --out ergebnis.csv
```

Zeigt den Crop zur Bestätigung (Y/Enter=weiter, N/ESC=Abbruch); für
Batch-Jobs `--skip-crop-confirm` anhängen. Die verwendete
`crop_config.json` wird zusätzlich neben `ergebnis.csv` kopiert
(Nachvollziehbarkeit).

**Ausgabe** (`ergebnis.csv`): `filename, frame_nr, x_center, y_center, a, b,
angle_deg, inference_ms` - Koordinaten in **Original-Bildkoordinaten [px]**
(0-1024), keine mm-Umrechnung. Die mm-Umrechnung ist ein **nachgelagerter**
Schritt: `x_center_mm = x_center_px * UmrechenfaktorPx2mm` (Faktor aus der
`evalParam.mat` der jeweiligen Aufnahme, siehe `EvalParams.pixel_to_mm`).

### Schritt 3 – Visuell prüfen

```powershell
# Käfigorbit über die Zeit, gegen Holland-Referenz (falls .mat vorhanden):
python -m scripts.apply.plot_orbit --recording <Name> --yang-csv ergebnis.csv --mat-file <evalParam.mat> --output orbit.svg

# Ohne .mat (neue Aufnahme ohne Holland-Referenz): --mat-file einfach weglassen -
# kein Dialog, nur die reine Vorhersage-Punktwolke ohne grauen Holland-Kontext:
python -m scripts.apply.plot_orbit --recording <Name> --yang-csv ergebnis.csv --output orbit.svg

# Einzelframe-Diagnose ohne Ground-Truth (Maske, Außenkontur, Ellipsenfit, Winkelprofil):
python -m scripts.apply.check_contour --tif_dir <TIF-Ordner> --checkpoint <best_model.pt> --out_dir <Ausgabeordner>
```

---

## 4. Checkpoints

10 finale Trainingsläufe (5 Seeds × APMT, 5 Seeds × Supervised-Baseline,
Mixed-Ansatz-Split `split_seed42`, 9 valide Aufnahmen). Metriken sind über
alle 9 Aufnahmen gemittelt (Mittelwert der jeweiligen Summary-Spalte,
`kaefigdynamik.data.split`-Split, siehe `scripts/train/evaluate.py`-Output).

| Methode | Seed | IoU | Mittelpunktabweichung [mm] | Checkpoint (relativ zu `kaefigdynamik/experiments/`) | Größe |
|---|---|---|---|---|---|
| APMT | 1 | 0.9478 | 0.0411 | `sam_unet_apmt_mixed/run1_seed1/checkpoints/best_model.pt` | 26 MB |
| APMT | 2 | 0.9461 | 0.0269 | `sam_unet_apmt_mixed/run2_seed2/checkpoints/best_model.pt` | 26 MB |
| APMT | 3 | 0.9434 | 0.0399 | `sam_unet_apmt_mixed/run3_seed3/checkpoints/best_model.pt` | 26 MB |
| APMT | 4 | 0.9498 | 0.0317 | `sam_unet_apmt_mixed/run4_seed4/checkpoints/best_model.pt` | 26 MB |
| APMT | 5 | 0.9539 | 0.0441 | `sam_unet_apmt_mixed/run5_seed5/checkpoints/best_model.pt` | 26 MB |
| Supervised | 1 | 0.9618 | 0.0446 | `sam_unet_supervised_mixed/run1_seed1/checkpoints/best_model.pt` | 17 MB |
| Supervised | 2 | 0.9623 | 0.0456 | `sam_unet_supervised_mixed/run2_seed2/checkpoints/best_model.pt` | 17 MB |
| Supervised | 3 | 0.9608 | 0.0448 | `sam_unet_supervised_mixed/run3_seed3/checkpoints/best_model.pt` | 17 MB |
| Supervised | 4 | 0.9554 | 0.0511 | `sam_unet_supervised_mixed/run4_seed4/checkpoints/best_model.pt` | 17 MB |
| Supervised | 5 | 0.9593 | 0.0439 | `sam_unet_supervised_mixed/run5_seed5/checkpoints/best_model.pt` | 17 MB |

**Ablageort:** `kaefigdynamik/experiments/` ist gitignored (Checkpoints sind
keine Quelldateien) - die 10 Ordner liegen zusätzlich im Übergabe-Ordner
`<Platzhalter: Ablagepfad bei Übergabe, z.B. Uebergabe_Checkpoints/ oder
Netzlaufwerk>` in identischer Struktur (siehe U1: 1:1-Kopie beim
Repo-Umbau). Bei fehlenden Checkpoints im Repo-Checkout von dort
kopieren.

**Modellwahl:** Nach reiner IoU-Zahl liegt die Supervised-Baseline sogar
leicht vor APMT - das allein ist **keine** Kaufempfehlung. IoU sagt nichts
über Kontur-Wackeln oder Robustheit auf ungesehenen Prüfstands-/
Kameraeinstellungen aus (APMT ist explizit auf Domänen-Robustheit trainiert,
Supervised nicht). Vor dem produktiven Einsatz eines Checkpoints daher
**visuell mit `scripts/apply/check_contour.py` auf mehreren Frames der
Ziel-Aufnahme prüfen**, nicht nur nach der Tabelle oben entscheiden.

---

## 5. Pfad "Trainieren" (braucht `.mat`)

Nur nötig, wenn ein neues Modell trainiert oder ein bestehendes mit neuen
Aufnahmen nachtrainiert werden soll (siehe Gültigkeitsbereich, Abschnitt 6).
Voraussetzung: `config/paths.yaml` (Abschnitt 2) mit `base_dir` zeigt auf
den Ordner, der `Ausgewertete_Bilder/<Aufnahme>/*.tif`,
`Ausgewertete_Bilder/mat/<Aufnahme>.mat` und
`Ausgewertete_Bilder/aufnahmen_registry.csv` enthält bzw. enthalten soll.

```powershell
# 1/8 – Neue Aufnahme(n) in die Registry aufnehmen
python -m scripts.train.build_registry

# 2/8 – .mat-Dateien validieren (befüllt Spalte 'valide' in aufnahmen_registry.csv)
python -m kaefigdynamik.data.registry validate

# 3/8 – Crop festlegen (falls für neue Aufnahmen nötig, siehe Abschnitt 3)
python -m scripts.prepare.select_crop --tif_dir <Ausgewertete_Bilder/Aufnahme> --output <...>

# 4/8 – Mixed-Split materialisieren (einmalig, Frame-Auswahl aus allen validen Aufnahmen)
python -m scripts.train.make_split --split_dir <Zielordner>

# 5/8 + 6/8 – Training (mehrfach mit unterschiedlichem --init_seed/--run_index)
python -m scripts.train.train --method apmt --split_dir <Zielordner> --init_seed 1 --run_index 1 --epochs 600 --skip-crop-confirm
python -m scripts.train.train --method sup  --split_dir <Zielordner> --init_seed 1 --run_index 1 --epochs 600 --skip-crop-confirm

# 7/8 – Evaluation je Checkpoint
python -m scripts.train.evaluate --method apmt --checkpoint <best_model.pt> --split_dir <Zielordner> --run_index 1
python -m scripts.train.evaluate --method sup  --checkpoint <best_model.pt> --split_dir <Zielordner> --run_index 1

# 8/8 – Delta Supervised vs. APMT
python -m scripts.train.compare --sup_summary <...>.csv --apmt_summary <...>.csv --out delta.csv
```

### `flag=='OK'` – Qualitätsfilter der Trainingslabels

Die Holland-Ellipsen aus der `.mat` werden nicht ungeprüft als
Trainings-Label übernommen: `kaefigdynamik.data.masks.check_quality()`
verwirft Frames mit zu schmalem Ringquerschnitt oder stark außermittiger
Maske (`BAD_MASK`/`EMPTY_MASK`) - nur Frames mit `flag=='OK'` gehen in
Source/Val ein (`kaefigdynamik.data.split._filter_bad_frames()`, läuft VOR
der Frame-Auswahl für `make_split.py`). Das verhindert, dass fehlerhafte
Holland-Referenzen (z.B. bei Vibration/Unschärfe) als falsches Trainingsziel
gelernt werden.

---

## 6. Gültigkeitsbereich

Die Checkpoints (Abschnitt 4) sind auf einem festen Prüfstand mit fester
Kameraposition/-optik trainiert (siehe Aufnahmen in
`aufnahmen_registry.csv`). Bei **Änderungen an Prüfstand, Kamera,
Beleuchtung oder Lagertyp** ist die Übertragbarkeit nicht automatisch
gegeben - vor produktivem Einsatz auf neuen Bedingungen:

1. Rücksprache mit Christiane Melzer (Betreuung) halten.
2. Mit `scripts/apply/check_contour.py` visuell prüfen, ob die Segmentierung
   auf den neuen Bildern noch plausibel ist.
3. Bei sichtbarer Verschlechterung: Nachtraining per APMT-Domänenadaption
   (Abschnitt 5) mit der neuen Aufnahme als ungelabeltem Target - genau
   dafür ist APMT gedacht (siehe Masterarbeit, Kap. zu Yang et al.).

---

## 7. Hinweise für die Nachfolge

- **SAM** = *Spatial Attention Module* (Yang et al., Aufmerksamkeitsblock im
  UNet-Decoder) - **nicht** Metas "Segment Anything Model". Namenskollision,
  in Code und Kommentaren tritt "SAM" ausschließlich in der Yang-Bedeutung
  auf.
- Der Supervised-Checkpoint-Loader (`kaefigdynamik/inference/
  model_loading.py::_load_model_from_checkpoint()`) rekonstruiert die
  Modell-Architektur aus den **aktuellen** `TrainConfig()`-Defaults
  (`n_classes`, `base_channels`), nicht aus dem Checkpoint selbst
  (supervised-Checkpoints speichern keine Architektur-Config). Ändert sich
  einer dieser Defaults künftig, werden bestehende Supervised-Checkpoints
  damit **unladbar** - `load_state_dict()` bricht mit einem
  Size-Mismatch-Fehler ab, nicht mit einer verständlichen Meldung. APMT-
  Checkpoints sind davon nicht betroffen (Architektur steckt im Checkpoint
  selbst).
- **Doppelter Forward-Pass:** `kaefigdynamik/evaluation/metrics.py`
  (Evaluation mit Ground-Truth) und `kaefigdynamik/inference/predict.py`
  (Anwenden-Pfad, ohne Ground-Truth) implementieren die Inferenz- und
  Ellipsenfit-Schleife unabhängig voneinander - bewusst so belassen (siehe
  U3-Entscheidung in der Repo-Umbau-Historie), da eine Vereinheitlichung
  beide Pfade koppeln würde, obwohl sie unterschiedliche Eingaben brauchen
  (GT-Maske vs. keine). **TODO für eine Nachfolgerin:** gemeinsame
  Inferenz-Kernfunktion extrahieren, falls sich die Ellipsenfit-Logik
  künftig ändert (sonst an zwei Stellen pflegen).
- **TODO:** Die Anwenden-Pfad-CSV (`predict_centroids.py`) enthält aktuell
  kein Qualitätsmerkmal pro Frame (z.B. Konturfragmentierung,
  Konfidenz) - eine Nutzerin sieht nicht ohne Weiteres, welchen Frames sie
  weniger vertrauen sollte. Der Trainingspfad hat mit `boundary_iou`/
  `single_contour_pct` (`scripts/train/evaluate.py`) bereits ein Vorbild
  dafür, das aber eine Ground-Truth-Maske braucht und daher nicht 1:1
  übertragbar ist.
- **TODO:** Es gibt aktuell keine automatisierte Metrik-Auswertung ganzer
  Aufnahmen (alle Frames, nicht nur der Test-Split) per `kurz_id` -
  `scripts/apply/plot_orbit.py` visualisiert die gesamte Aufnahme bereits,
  aber ohne quantitative Kennzahlen (IoU/Boundary-IoU/Mittelpunktabweichung)
  über die gesamte Zeitreihe.

---

## 8. Mapping alte → neue Dateipfade

Bezug zur Masterarbeit (Kapitel-Verweise auf Implementierungsdetails
beziehen sich auf die **linke** Spalte, den Stand zum Zeitpunkt der Abgabe
`abgabe-2026-08-31`). Der Repo-Umbau (U1-U6, nach der Abgabe) hat daran
**keine Logik geändert**, nur verschoben/umbenannt/zusammengeführt.

| Alt (Abgabestand) | Neu |
|---|---|
| `paths.py` | `kaefigdynamik/paths.py` (+ config/paths.yaml, U4) |
| `Yang_Algorithmus/config.py` | `kaefigdynamik/config.py` |
| `mat_loader/` | `kaefigdynamik/io/` |
| `build_registry.py` + `validate_mat.py` | `kaefigdynamik/data/registry.py` (+ `scripts/train/build_registry.py`) |
| `datensplit.py` | `kaefigdynamik/data/split.py` (+ `scripts/train/make_split.py`) |
| `Yang_Algorithmus/pipeline/mask_generator.py` | `kaefigdynamik/data/masks.py` |
| `Yang_Algorithmus/tools/crop_selector.py` + `confirm_crop_all.py` | `kaefigdynamik/data/crop.py` (+ `scripts/prepare/select_crop.py`, `confirm_crop.py`) |
| `Yang_Algorithmus/pipeline/dataset.py` | `kaefigdynamik/data/dataset.py` |
| `Yang_Algorithmus/pipeline/model.py` | `kaefigdynamik/model/sam_unet.py` |
| `Yang_Algorithmus/pipeline/training.py`, `training_apmt.py`, `training_utils.py` | `kaefigdynamik/training/` (+ `scripts/train/train.py --method sup\|apmt`) |
| `Yang_Algorithmus/pipeline/centroid.py` | `kaefigdynamik/inference/centroid.py` |
| `Yang_Algorithmus/tools/mittelpunkt_csv.py` | aufgeteilt in `kaefigdynamik/inference/{model_loading,dataset,predict}.py`, Original gelöscht (U3) |
| `Yang_Algorithmus/tools/eval_full_recording.py` | gelöscht (U3), ersetzt durch `scripts/apply/predict_centroids.py` |
| `Yang_Algorithmus/pipeline/evaluate.py` | `kaefigdynamik/evaluation/metrics.py` |
| `Validierung/validierung.py` | `kaefigdynamik/evaluation/compare.py` (+ `scripts/train/compare.py`) |
| `Yang_Algorithmus/tools/visualisierung.py` | `kaefigdynamik/visualization/visualisierung.py` |
| `Validierung/plot_orbit.py` | `kaefigdynamik/visualization/plot_orbit.py` (+ `scripts/apply/plot_orbit.py`) |
| `Yang_Algorithmus/tools/{diagnose_teacher,analyze_apmt_adaptation,analyze_inference_ellipsefit}.py` | `diagnostics/` |
| `Yang_Algorithmus/tools/analyze_contour_profile.py` | `scripts/apply/check_contour.py` (Dialog → CLI-Argumente) |
| `run_mixed_apmt.py materialize` | `scripts/train/make_split.py` |
| `run_mixed_apmt.py train` / `train-supervised` | `scripts/train/train.py --method apmt` / `--method sup` |
| `run_apmt_eval.py` | `scripts/train/evaluate.py` |
| `RECORDINGS`/`RECORDING_LETTERS`/`RECORDINGS_BY_NAME`/`letter_to_path` (`paths.py`) | entfernt (U3) - Legacy-Transfer-Konvention (A-G), abgelöst durch die registry-basierte `kurz_id`-Konvention (A-O) |
| `Yang_Algorithmus/tests/*`, root `tests/test_run_apmt_eval.py` | `tests/unit/` |
| `Yang_Algorithmus/verification/*` | `tests/verification/` |
| `Ouellet_Algorithmus/` | gelöscht (vor U1) - die Arbeit vergleicht seither nur noch Holland vs. Yang |

---

## Tests

```powershell
python -m pytest tests/
python -m tests.verification.verify_algorithm1
python -m tests.verification.verify_dataflow
```
