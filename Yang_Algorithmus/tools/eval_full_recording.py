"""
eval_full_recording.py – Full-Recording Inferenz fuer Orbit-Visualisierungen

Problem: Die bestehenden Test-Eval-CSVs (mittelpunkt_csv.py --eval_frame_set
@test_split/@target_test_split, run_yang_eval.py) decken nur den jeweiligen
Test-Split ab (~250 Frames). Fuer qualitative Kaefigorbit-Visualisierungen
(stabil/Rasseln/Tickling, Validierung/plot_orbit.py) werden dagegen ALLE
validen Frames einer Aufnahme benoetigt, unabhaengig vom Train/Val/Test-Split.

Dieses Skript laedt daher ALLE Frames mit flag=='OK' aus metadata.csv (kein
Split) und schreibt reine Vorhersagedaten - KEIN K1-Vergleich, KEIN
Holland-Join (im Gegensatz zu run_yang_eval.py/evaluate_recording_cross_domain,
die GT-Masken und Holland-Zentren fuer die Metrik-Berechnung brauchen).

Nutzt dieselbe Inferenz-Infrastruktur wie mittelpunkt_csv.py
(_load_model_from_checkpoint fuer APMT-Teacher/Supervised-Checkpoints DD#30,
InferenceDataset, run_inference()) - ausschliesslich die Frame-Auswahl
(alle flag=='OK' statt Test-Split) und der Ziel-Dateiname (_full-Suffix,
Pflicht fuer die Kontaminationsschutz-Filterung in aggregate_yang.py) sind
neu.

Zentroid-Extraktion: run_inference() ruft intern bereits
centroid.extract_centroid_from_mask() auf (DD#6, groesste RETR_EXTERNAL-
Kontur -> cv2.fitEllipseDirect) - identisch zu dem, was evaluate.py's
mask_to_center() (T16) als duennen Wrapper darum bereitstellt. Ein separater
Aufruf von mask_to_center()/fill_outer_contour() ist hier bewusst NICHT
noetig: fill_outer_contour() (DD#70) dient der Boundary-IoU-Berechnung
gegen eine GT-Maske, die es hier nicht gibt (kein Holland-Join, s.u.).

Verwendung (aus Projektstamm):
    python -m Yang_Algorithmus.tools.eval_full_recording \\
        --checkpoint Yang_Algorithmus/experiments/sam_unet_apmt_yang_repro/A_nach_B/run1_seed1/checkpoints/best_model.pt \\
        --recording B --method apmt --run_index 1 --skip-crop-confirm

CSV-Spalten (identisch zu mittelpunkt_csv.py::run_inference()):
    filename, frame_nr, x_center, y_center, a, b, angle_deg, inference_ms
    (x_center/y_center/inference_ms sind die fuer Orbit-Plots relevanten
    Spalten; a/b/angle_deg sind zusaetzliche, harmlose Passagiere - kein
    Verstoss gegen die minimale Spalten-Vorgabe)

Dateiname: {Aufnahme}_{method}_run_{run_index}_full.csv (DD#35-Konvention
plus Pflicht-Suffix '_full', damit aggregate_yang.py diese Dateien aus der
K1-Aggregation ausschliessen kann, siehe offenes TODO "aggregate_yang.py
Kontaminationsschutz").
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from Yang_Algorithmus.tools.crop_selector import confirm_crop, load_crop_for_recording
from Yang_Algorithmus.tools.mittelpunkt_csv import run_inference
from paths import RECORDINGS, get_output_dir


# ===========================================================================
# ALLE VALIDEN FRAMES (metadata.csv, flag=='OK', KEIN Split)
# ===========================================================================

def _get_all_valid_frames(output_dir: Path) -> set[int]:
    """
    Liest ALLE frame_nrs mit flag=='OK' aus metadata.csv - im Gegensatz zu
    mittelpunkt_csv.py::_get_test_split_frames()/_get_target_test_split_frames()
    KEIN Split, sondern jeder valide Frame der Aufnahme (fuer Orbit-Plots wird
    der komplette Zeitverlauf benoetigt, nicht nur der zurueckgehaltene
    Test-Anteil).
    """
    meta_csv = output_dir / "metadata.csv"
    if not meta_csv.exists():
        raise FileNotFoundError(
            f"metadata.csv nicht gefunden: {meta_csv}\n"
            f"Zuerst Masken generieren: python -m Yang_Algorithmus.pipeline.mask_generator"
        )

    valid_fnrs: set[int] = set()
    with open(meta_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("flag", "").strip() == "OK":
                valid_fnrs.add(int(row["frame_nr"]))
    return valid_fnrs


def _full_output_csv_path(out_dir: Path, recording_name: str, method: str, run_index: int) -> Path:
    """DD#35-Namenskonvention + Pflicht-Suffix '_full' (Kontaminationsschutz)."""
    return out_dir / f"{recording_name}_{method}_run_{run_index}_full.csv"


# ===========================================================================
# EINSTIEGSPUNKT
# ===========================================================================

def main(args_list=None) -> None:
    parser = argparse.ArgumentParser(
        description="Full-Recording Inferenz (alle validen Frames, kein Split) "
                    "fuer qualitative Kaefigorbit-Visualisierungen."
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Voller Pfad zum Checkpoint (Teacher-APMT oder Supervised, DD#30)",
    )
    parser.add_argument(
        "--recording", type=str, required=True, choices=sorted(RECORDINGS),
        help="Aufnahme-Buchstabe (A-G, via RECORDING_LETTERS/RECORDINGS)",
    )
    parser.add_argument(
        "--method", type=str, required=True, choices=["sup", "apmt"],
        help="Methode (DD#35-Konvention) - Teil des Ziel-Dateinamens",
    )
    parser.add_argument(
        "--run_index", type=int, required=True,
        help="Lauf-Nummer - Teil des Ziel-Dateinamens",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Zielverzeichnis fuer die CSV (Standard: MASK_DIR/<aufnahme>/, DD#1)",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--skip-crop-confirm", dest="skip_crop_confirm", action="store_true",
        help="Crop-Bestaetigung ueberspringen (fuer Batch-Jobs)",
    )
    args = parser.parse_args(args_list)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint nicht gefunden: {checkpoint_path}")

    recording_dir = RECORDINGS[args.recording]["path"]
    recording_name = recording_dir.name
    print(f"  Aufnahme: {recording_name}  (Buchstabe {args.recording})")

    out_dir = Path(args.output_dir) if args.output_dir else get_output_dir("yang", recording_dir)

    # ── Alle validen Frames (kein Split) ──────────────────────────────────
    eval_frame_set = _get_all_valid_frames(out_dir)
    print(f"  Valide Frames (flag=='OK', kein Split): {len(eval_frame_set)}")

    # ── Crop-Konfiguration laden + bestaetigen ────────────────────────────
    crop_config, crop_source = load_crop_for_recording(recording_dir, out_dir)
    if crop_config is not None:
        print(f"  Crop ({crop_source}): cx={crop_config['crop_center_x']} "
              f"cy={crop_config['crop_center_y']}  "
              f"{crop_config['crop_width']}x{crop_config['crop_height']} px")
        if not args.skip_crop_confirm:
            ok = confirm_crop(recording_dir, crop_config)
            if not ok:
                print("\n  Crop nicht bestaetigt. Abbruch.")
                sys.exit(0)
    else:
        print("  [INFO] Keine crop_config.json - Vollbild-Resize wird verwendet.")

    output_csv = _full_output_csv_path(out_dir, recording_name, args.method, args.run_index)

    print(f"\n{'='*60}")
    print(f"  Full-Recording Inferenz (Orbit-Daten)")
    print(f"{'='*60}")
    print(f"  Aufnahme:    {recording_dir}")
    print(f"  Checkpoint:  {checkpoint_path}")
    print(f"  Ausgabe CSV: {output_csv}")
    print(f"  Kein K1-Vergleich, kein Holland-Join - reine Vorhersagedaten.")
    print(f"{'='*60}\n")

    n_ok, n_empty = run_inference(
        recording_dir=recording_dir,
        checkpoint_path=checkpoint_path,
        output_csv=output_csv,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        crop_config=crop_config,
        eval_frame_set=eval_frame_set,
    )

    n_total = n_ok + n_empty
    print(f"\n{'='*60}")
    print(f"  {n_ok}/{n_total} Bilder mit Mittelpunkt")
    if n_empty:
        print(f"  {n_empty} Bilder ohne Mittelpunkt (leere Maske) -> leere Zeilen im CSV")
    print(f"  CSV gespeichert: {output_csv}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
