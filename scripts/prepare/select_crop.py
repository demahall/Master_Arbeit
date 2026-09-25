"""select_crop.py – Interaktive Crop-Box-Auswahl für eine neue Aufnahme.

Dünner Wrapper um kaefigdynamik.data.crop.CropSelector: zeigt den ersten
Frame einer Aufnahme, lässt eine quadratische Crop-Box per Maus platzieren
(siehe kaefigdynamik/data/crop.py für die Bedienung) und speichert das
Ergebnis als eigenständige crop_config.json - unabhängig von der globalen
MASK_DIR/crop_config.json-Struktur des Trainingspfads, damit dieses Skript
auf einer beliebigen neuen Aufnahme läuft, auch ohne config/paths.yaml.

Verwendung
----------
    python -m scripts.prepare.select_crop --tif_dir <Ordner> --output <crop_config.json>

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from kaefigdynamik.data.crop import CropSelector, _find_first_tif


def main(args_list: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Wählt interaktiv eine quadratische Crop-Box für eine "
                    "Aufnahme aus und speichert sie als crop_config.json."
    )
    parser.add_argument(
        "--tif_dir", required=True, type=Path,
        help="Ordner mit den .tif-Dateien der Aufnahme",
    )
    parser.add_argument(
        "--output", required=True, type=Path,
        help="Zielpfad für die crop_config.json",
    )
    args = parser.parse_args(args_list)

    if not args.tif_dir.exists():
        raise FileNotFoundError(f"Aufnahme-Ordner nicht gefunden: {args.tif_dir}")

    first = _find_first_tif(args.tif_dir)
    print(f"Erstes Bild: {first.name}")
    img = cv2.imread(str(first), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Bild nicht lesbar: {first}")

    result = CropSelector(img, title=f"Crop-Selektor – {args.tif_dir.name}").run()
    if result is None:
        print("Crop-Selektor abgebrochen. Keine crop_config.json gespeichert.")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\nCrop-Konfiguration gespeichert: {args.output}")
    print(f"  cx={result['crop_center_x']}  cy={result['crop_center_y']}  "
          f"{result['crop_width']}×{result['crop_height']} px")
    print("\nZur Prüfung: python -m scripts.prepare.confirm_crop "
          f"--tif_dir {args.tif_dir} --crop_config {args.output}")


if __name__ == "__main__":
    main()
