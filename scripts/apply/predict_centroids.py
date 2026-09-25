"""predict_centroids.py – Wendet ein trainiertes SAM-UNet-Modell auf eine neue Aufnahme an.

Dünner Wrapper um kaefigdynamik.inference.predict.run_inference(): läuft auf
JEDEM Ordner mit .tif-Dateien, unabhängig davon ob dafür eine .mat oder
metadata.csv existiert (kein Trainingspfad nötig, siehe U4 - config/
paths.yaml wird hier nicht gebraucht). eval_frame_set=None verarbeitet ALLE
.tif-Dateien im Ordner.

Dateinamens-Konvention (Pflicht, DD#15/_parse_frame_nr): jede .tif-Datei
muss auf "<...><ggf. Minus><Ziffern>.tif" enden (z.B. "Y Camera-000123.tif"),
sonst bricht das Skript VOR der Inferenz mit einer Fehlermeldung ab statt
Dateien still zu überspringen oder mit einer unklaren Exception abzustürzen.

Verwendung
----------
    python -m scripts.apply.predict_centroids \\
        --tif_dir <Ordner> --checkpoint <checkpoint.pt> \\
        --crop_config <crop_config.json> --out <ergebnis.csv>

    # Crop-Bestätigung überspringen (Batch-Jobs):
    python -m scripts.apply.predict_centroids ... --skip-crop-confirm

Ausgabe: CSV in Original-Bildkoordinaten [px] (Spalten identisch zum
bisherigen eval_full_recording.py: filename, frame_nr, x_center, y_center,
a, b, angle_deg, inference_ms - keine mm-Umrechnung). Die verwendete
crop_config.json wird zusätzlich neben die Ergebnis-CSV kopiert.

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from kaefigdynamik.data.crop import confirm_crop
from kaefigdynamik.inference.predict import run_inference

_FRAME_NR_RE = re.compile(r"(-?\d+)\.tif$")


def _check_filenames(tif_dir: Path) -> None:
    """Bricht mit einer deutschen Fehlermeldung ab, wenn TIF-Dateien nicht der
    Frame-Nummer-Konvention entsprechen (DD#15: Dateiname endet auf
    "<ggf. Minus><Ziffern>.tif").

    Parameters
    ----------
    tif_dir : Path
        Ordner mit .tif-Dateien.

    Raises
    ------
    FileNotFoundError
        Wenn tif_dir keine .tif-Dateien enthält.
    ValueError
        Wenn mindestens eine Datei nicht der Konvention entspricht.
    """
    tif_files = sorted(tif_dir.glob("*.tif"))
    if not tif_files:
        raise FileNotFoundError(f"Keine .tif-Dateien gefunden in: {tif_dir}")

    bad = [p.name for p in tif_files if _FRAME_NR_RE.search(p.name) is None]
    if bad:
        raise ValueError(
            f"{len(bad)} Datei(en) in {tif_dir} entsprechen nicht der "
            f"erwarteten Frame-Nummer-Konvention (Dateiname muss auf "
            f"'<ggf. Minus><Ziffern>.tif' enden, z.B. 'Y Camera-000123.tif'):\n"
            + "\n".join(f"  - {name}" for name in bad)
            + "\nBitte Dateinamen korrigieren oder abweichende Dateien aus "
              "dem Ordner entfernen."
        )


def main(args_list: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Wendet ein trainiertes SAM-UNet-Modell auf eine Aufnahme "
                    "an und schreibt die Käfig-Mittelpunkte als CSV."
    )
    parser.add_argument(
        "--tif_dir", required=True, type=Path,
        help="Ordner mit den .tif-Dateien der Aufnahme",
    )
    parser.add_argument(
        "--checkpoint", required=True, type=Path,
        help="Pfad zum Modell-Checkpoint (.pt, APMT-Teacher oder Supervised)",
    )
    parser.add_argument(
        "--crop_config", required=True, type=Path,
        help="Pfad zur crop_config.json (siehe scripts/prepare/select_crop.py)",
    )
    parser.add_argument(
        "--out", required=True, type=Path,
        help="Zielpfad der Ergebnis-CSV",
    )
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Bilder pro Batch (Standard: 8)")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader-Worker (Standard: 4)")
    parser.add_argument(
        "--skip-crop-confirm", dest="skip_crop_confirm", action="store_true",
        help="Crop-Bestätigung überspringen (für Batch-Jobs)",
    )
    args = parser.parse_args(args_list)

    if not args.tif_dir.exists():
        raise FileNotFoundError(f"Aufnahme-Ordner nicht gefunden: {args.tif_dir}")
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint nicht gefunden: {args.checkpoint}")
    if not args.crop_config.exists():
        raise FileNotFoundError(f"crop_config.json nicht gefunden: {args.crop_config}")

    _check_filenames(args.tif_dir)

    with open(args.crop_config, encoding="utf-8") as f:
        crop_config = json.load(f)

    if not args.skip_crop_confirm:
        ok = confirm_crop(args.tif_dir, crop_config)
        if not ok:
            print("\nCrop nicht bestätigt. Abbruch.")
            sys.exit(0)

    print(f"\n{'=' * 60}")
    print("  SAM-UNet Inferenz (Anwenden-Pfad)")
    print(f"{'=' * 60}")
    print(f"  Aufnahme:    {args.tif_dir}")
    print(f"  Checkpoint:  {args.checkpoint}")
    print(f"  Crop:        {args.crop_config}")
    print(f"  Ausgabe CSV: {args.out}")
    print(f"{'=' * 60}\n")

    n_ok, n_empty = run_inference(
        recording_dir=args.tif_dir,
        checkpoint_path=args.checkpoint,
        output_csv=args.out,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        crop_config=crop_config,
        eval_frame_set=None,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    crop_config_copy = args.out.parent / "crop_config.json"
    if args.crop_config.resolve() != crop_config_copy.resolve():
        shutil.copyfile(args.crop_config, crop_config_copy)

    n_total = n_ok + n_empty
    print(f"\n{'=' * 60}")
    print(f"  {n_ok}/{n_total} Bilder mit Mittelpunkt")
    if n_empty:
        print(f"  {n_empty} Bilder ohne Mittelpunkt (leere Maske) → leere Zeilen im CSV")
    print(f"  CSV gespeichert: {args.out}")
    print(f"  crop_config.json kopiert nach: {args.out.parent / 'crop_config.json'}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
