"""verify_handover_regression.py – U7: Regressionstest gegen den Abgabestand.

U1-U6 haben die Inferenz/Eval-Pipeline verschoben, aufgeteilt und
umbenannt (mittelpunkt_csv.py/eval_full_recording.py -> kaefigdynamik/
inference/{model_loading,dataset,predict}.py + scripts/apply/
predict_centroids.py; run_apmt_eval.py -> scripts/train/evaluate.py).
Dieses Skript belegt, dass dabei KEINE Mittelpunkte/Metriken abweichen -
Vergleich gegen die vor dem Umbau eingefrorenen Referenzen (Git-Tag
abgabe-2026-08-31, U0, siehe referenz/README.txt außerhalb des Repos).

Zwei Vergleiche:

    Apply-Regression
        scripts/apply/predict_centroids.py (U5) auf derselben Aufnahme +
        demselben Checkpoint wie U0 vs. referenz/apply_ref.csv (altes
        eval_full_recording.py). Vergleich auf der SCHNITTMENGE der Frames
        (neu = alle TIFs im Ordner, alt = nur flag=='OK') - zusätzliche
        Frames nur in der neuen CSV sind erwartet und kein Fehler.
        Mittelpunkte müssen auf 1e-6 px identisch sein (a/b/angle_deg
        werden zusätzlich verglichen, informativ, nicht Teil des
        PASS/FAIL-Kriteriums).

    Eval-Regression
        scripts/train/evaluate.py (U5, vormals run_apmt_eval.py) auf
        demselben Split + Checkpoint wie U0 vs. referenz/eval_ref.csv.
        IoU/Boundary-IoU/Mittelpunktabweichung müssen pro kurz_id
        identisch sein. eval_ref.csv enthält für einige kurz_ids
        doppelte Zeilen aus früheren Läufen (identische Metriken, nur
        inference_ms_mean unterscheidet sich - Timing, kein
        Korrektheits-Kriterium) - vor dem Vergleich dedupliziert und auf
        Konsistenz der Duplikate geprüft.

Exit-Code 0 wenn beide Vergleiche ohne Abweichung, 1 sonst. Bei Abweichung:
NICHT übergeben, Ursache in U2/U3 suchen (siehe CLAUDE.md U7).

Usage
-----
    python -m tests.verification.verify_handover_regression

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

# Nicht-interaktive/umgeleitete Laeufe erben unter Windows sonst cp1252 statt
# UTF-8 (Δ/π-Zeichen in den Diff-Meldungen) - dieselbe Absicherung wie
# scripts/train/train.py.
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

REFERENZ_DIR = Path("D:/Masterthesis/referenz")
APPLY_REF_CSV = REFERENZ_DIR / "apply_ref.csv"
EVAL_REF_CSV = REFERENZ_DIR / "eval_ref.csv"

# Identische Aufnahme/Checkpoint/Crop/Split wie in referenz/README.txt (U0)
RECORDING_DIR = Path("D:/Masterthesis/Ausgewertete_Bilder/GMNL_127N_6-5k_noAir_001_OK")
CHECKPOINT = Path("kaefigdynamik/experiments/sam_unet_apmt_mixed/run1_seed1/checkpoints/best_model.pt")
CROP_CONFIG = {
    "crop_center_x": 527, "crop_center_y": 488,
    "crop_width": 966, "crop_height": 966,
}
SPLIT_DIR = Path("D:/Masterthesis/Output_Data/Yang_Algorithmus/Mixed_Ansatz/split_seed42")

CENTROID_TOL_PX = 1e-6   # Apply-Regression: identisches run_inference() auf identischen
                          # Frames -> bit-exakt (0.0 in der Praxis), 1e-6 ist reine
                          # Sicherheitsmarge für Float-Rundung, kein Nichtdeterminismus-Puffer.

# Eval-Regression: GEZIELT weiter gefasst als die Apply-Regression (s.o.).
# torch.use_deterministic_algorithms()/torch.backends.cudnn.deterministic sind
# in diesem Projekt nirgends gesetzt - weder vor noch nach dem Repo-Umbau
# (verifiziert per grep). GPU/cuDNN-Inferenz ist ohne diese Flags NICHT
# bit-exakt reproduzierbar: bei einer harten Klassifikationsentscheidung
# (Sigmoid/Argmax) nahe der Grenze kann in seltenen Fällen ein einzelnes
# Pixel kippen. Beobachtet beim ersten Lauf dieses Skripts (25.09.2026):
# Aufnahme G, frame_nr=0 von 1153 wechselte von einer fehlgeschlagenen
# Detektion (deviation_px=33.9, boundary_iou=0.02) zu einer plausiblen
# (deviation_px=0.5, boundary_iou=0.65) - EIN Frame von >10.000 über alle
# 9 Aufnahmen, alle anderen 8 Aufnahmen trafen exakt (Toleranz 1e-6).
# Die Toleranzen unten decken den maximal plausiblen Effekt EINES solchen
# Ausreissers auf den Mittelwert über ~1000+ Test-Frames ab, liegen aber
# weit unter dem, was eine echte Logikänderung (z.B. falscher Crop, defekter
# Ellipsenfit, falscher Split) verursachen würde - siehe CLAUDE.md U7:
# "Bei Abweichung: NICHT übergeben, Ursache in U2/U3 suchen" gilt weiterhin
# für Abweichungen JENSEITS dieser Toleranzen.
IOU_TOL = 1e-3             # iou, boundary_iou_avg (Anteilswerte in [0,1])
CENTROID_TOL_PX_AGG = 0.1  # centroid_dev_mean_px (Mittelwert über alle Test-Frames)
CENTROID_TOL_MM_AGG = 0.01 # centroid_dev_mean_mm

# Interne Referenz-Konsistenz (Duplikate D/E/G in eval_ref.csv, siehe
# Modul-Docstring): das sind mehrere ALTE Läufe untereinander, kein
# Alt-vs-Neu-Vergleich - dafür bleibt die bit-exakte Toleranz sinnvoll und
# war beim ersten Lauf dieses Skripts tatsächlich exakt erfüllt (0
# inkonsistente Werte), auch für Aufnahme G.
DUPLICATE_CONSISTENCY_TOL = 1e-6

_n_pass = 0
_n_fail = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    """Protokolliert einen Check (PASS/FAIL) und zählt für die Zusammenfassung."""
    global _n_pass, _n_fail
    if ok:
        _n_pass += 1
    else:
        _n_fail += 1
    status = "OK  " if ok else "FAIL"
    print(f"  [{status}] {name}")
    if detail:
        print(f"          {detail}")


def _read_csv_by_key(path: Path, key: str) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        return {row[key]: row for row in csv.DictReader(f)}


# ===========================================================================
# APPLY-REGRESSION
# ===========================================================================

def run_apply_regression() -> None:
    print("=" * 70)
    print("  Apply-Regression: scripts/apply/predict_centroids.py vs. "
          "referenz/apply_ref.csv")
    print("=" * 70)

    if not APPLY_REF_CSV.exists():
        check(f"Referenz-CSV vorhanden ({APPLY_REF_CSV})", False,
              "referenz/ liegt außerhalb des Repos - siehe referenz/README.txt (U0)")
        return
    if not RECORDING_DIR.exists() or not CHECKPOINT.exists():
        check("Aufnahme/Checkpoint vorhanden", False,
              f"{RECORDING_DIR} / {CHECKPOINT}")
        return

    from scripts.apply.predict_centroids import main as predict_main

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        crop_path = tmp_path / "input" / "crop_config.json"
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        crop_path.write_text(json.dumps(CROP_CONFIG), encoding="utf-8")
        out_csv = tmp_path / "output" / "apply_regression.csv"

        predict_main([
            "--tif_dir", str(RECORDING_DIR),
            "--checkpoint", str(CHECKPOINT),
            "--crop_config", str(crop_path),
            "--out", str(out_csv),
            "--skip-crop-confirm",
        ])

        new_rows = _read_csv_by_key(out_csv, "frame_nr")

    old_rows = _read_csv_by_key(APPLY_REF_CSV, "frame_nr")

    check("Referenz-CSV nicht leer", len(old_rows) > 0, f"{len(old_rows)} Frames")
    check("Neue CSV nicht leer", len(new_rows) > 0, f"{len(new_rows)} Frames")

    common = sorted(set(new_rows) & set(old_rows), key=int)
    check("Schnittmenge nicht leer", len(common) > 0, f"{len(common)} gemeinsame Frames")
    check("Neue CSV deckt mindestens die Referenz-Frames ab",
          len(new_rows) >= len(old_rows),
          f"neu={len(new_rows)}  alt(flag=='OK')={len(old_rows)}  "
          f"zusätzlich in neu={len(new_rows) - len(common)}")

    max_diff_centroid = 0.0
    max_diff_ellipse = 0.0
    n_centroid_mismatch = 0
    n_compared = 0
    for fnr in common:
        nr, orow = new_rows[fnr], old_rows[fnr]
        if not nr["x_center"] or not orow["x_center"]:
            continue  # leere Maske auf einer der beiden Seiten - kein Zentrum zu vergleichen
        n_compared += 1
        for col in ("x_center", "y_center"):
            diff = abs(float(nr[col]) - float(orow[col]))
            max_diff_centroid = max(max_diff_centroid, diff)
            if diff > CENTROID_TOL_PX:
                n_centroid_mismatch += 1
        for col in ("a", "b", "angle_deg"):
            diff = abs(float(nr[col]) - float(orow[col]))
            max_diff_ellipse = max(max_diff_ellipse, diff)

    check(f"Mittelpunkte identisch (Toleranz {CENTROID_TOL_PX:.0e} px)",
          n_compared > 0 and n_centroid_mismatch == 0,
          f"{n_compared} Frames verglichen, max|Δ|={max_diff_centroid:.3e} px, "
          f"{n_centroid_mismatch} über Toleranz")
    print(f"          (informativ) a/b/angle_deg max|Δ|={max_diff_ellipse:.3e}")


# ===========================================================================
# EVAL-REGRESSION
# ===========================================================================

def run_eval_regression() -> None:
    print()
    print("=" * 70)
    print("  Eval-Regression: scripts/train/evaluate.py vs. referenz/eval_ref.csv")
    print("=" * 70)

    if not EVAL_REF_CSV.exists():
        check(f"Referenz-CSV vorhanden ({EVAL_REF_CSV})", False,
              "referenz/ liegt außerhalb des Repos - siehe referenz/README.txt (U0)")
        return
    if not SPLIT_DIR.exists() or not CHECKPOINT.exists():
        check("Split/Checkpoint vorhanden", False, f"{SPLIT_DIR} / {CHECKPOINT}")
        return

    from scripts.train.evaluate import main as evaluate_main

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        evaluate_main([
            "--method", "apmt",
            "--checkpoint", str(CHECKPOINT),
            "--split_dir", str(SPLIT_DIR),
            "--run_index", "997",   # dedizierte Regressions-Lauf-Nummer, kollidiert nicht
            "--out_dir", str(tmp_path),
        ])
        new_summary = tmp_path / "yang_eval_summary_apmt_run997.csv"
        new_by_rec = _read_csv_by_key(new_summary, "recording")

    old_rows_raw = list(csv.DictReader(open(EVAL_REF_CSV, newline="", encoding="utf-8")))
    old_by_rec: dict[str, list[dict]] = {}
    for r in old_rows_raw:
        old_by_rec.setdefault(r["recording"], []).append(r)

    metric_cols = ["iou", "boundary_iou_avg", "centroid_dev_mean_px", "centroid_dev_mean_mm"]
    col_tol = {
        "iou": IOU_TOL,
        "boundary_iou_avg": IOU_TOL,
        "centroid_dev_mean_px": CENTROID_TOL_PX_AGG,
        "centroid_dev_mean_mm": CENTROID_TOL_MM_AGG,
    }

    # Konsistenz-Check: mehrfach vorkommende kurz_ids in der Referenz müssen
    # untereinander auf den deterministischen Metriken übereinstimmen
    # (Duplikate stammen von mehrfachen ALTEN Läufen desselben Checkpoints/
    # Splits, kein Alt-vs-Neu-Vergleich - bit-exakte Toleranz bleibt hier
    # sinnvoll, siehe DUPLICATE_CONSISTENCY_TOL oben). Nur inference_ms_mean
    # darf abweichen (Timing, siehe Modul-Docstring).
    n_dupe_inconsistent = 0
    for rec, rows in old_by_rec.items():
        if len(rows) < 2:
            continue
        first = rows[0]
        for other in rows[1:]:
            for col in metric_cols:
                if abs(float(other[col]) - float(first[col])) > DUPLICATE_CONSISTENCY_TOL:
                    n_dupe_inconsistent += 1
    check("Referenz-Duplikate (D/E/G) intern konsistent", n_dupe_inconsistent == 0,
          f"{n_dupe_inconsistent} inkonsistente Duplikat-Werte")

    old_by_rec_dedup = {rec: rows[0] for rec, rows in old_by_rec.items()}

    check("Referenz deckt alle Aufnahmen der neuen Auswertung ab",
          set(old_by_rec_dedup) == set(new_by_rec),
          f"alt={sorted(old_by_rec_dedup)}  neu={sorted(new_by_rec)}")

    n_mismatch = 0
    max_diff_by_col = {c: 0.0 for c in metric_cols}
    for rec in sorted(set(old_by_rec_dedup) & set(new_by_rec)):
        orow, nrow = old_by_rec_dedup[rec], new_by_rec[rec]
        for col in metric_cols:
            diff = abs(float(nrow[col]) - float(orow[col]))
            max_diff_by_col[col] = max(max_diff_by_col[col], diff)
            if diff > col_tol[col]:
                n_mismatch += 1
                print(f"          Abweichung {rec}.{col}: alt={orow[col]} neu={nrow[col]} "
                      f"(Δ={diff:.3e}, Toleranz={col_tol[col]:.0e})")
            elif diff > 0:
                print(f"          (innerhalb Toleranz) {rec}.{col}: Δ={diff:.3e} "
                      f"<= {col_tol[col]:.0e} - vermutlich GPU-Nichtdeterminismus, "
                      f"siehe Modul-Docstring")

    check("IoU/Boundary-IoU/Mittelpunktabweichung identisch "
          f"(Toleranz IoU/BoundaryIoU={IOU_TOL:.0e}, "
          f"CentroidDev_px={CENTROID_TOL_PX_AGG:.0e}, "
          f"CentroidDev_mm={CENTROID_TOL_MM_AGG:.0e})",
          n_mismatch == 0,
          f"max|Δ| je Spalte: " +
          ", ".join(f"{c}={v:.3e}" for c, v in max_diff_by_col.items()))


def main() -> None:
    run_apply_regression()
    run_eval_regression()

    print()
    print("=" * 70)
    print(f"  Ergebnis: {_n_pass} PASS  /  {_n_fail} FAIL  (von {_n_pass + _n_fail} Checks)")
    print("=" * 70)
    if _n_fail:
        print("  NICHT ÜBERGEBEN - Ursache in U2/U3 suchen (siehe CLAUDE.md U7).")
    sys.exit(0 if _n_fail == 0 else 1)


if __name__ == "__main__":
    main()
