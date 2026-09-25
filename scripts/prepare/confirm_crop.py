"""confirm_crop.py – Zeigt eine vorhandene Crop-Konfiguration zur Bestätigung.

Dünner Wrapper um kaefigdynamik.data.crop.confirm_crop(): zeigt den ersten
Frame einer Aufnahme mit der Crop-Box aus einer crop_config.json (Original +
Ausschnitt nebeneinander) und wartet auf Bestätigung (Y/Enter) oder Ablehnung
(N/ESC/Q).

Verwendung
----------
    python -m scripts.prepare.confirm_crop --tif_dir <Ordner> --crop_config <crop_config.json>

Exit-Code: 0 wenn bestätigt, 1 wenn abgelehnt.

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kaefigdynamik.data.crop import confirm_crop


def main(args_list: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Zeigt eine vorhandene crop_config.json auf dem ersten "
                    "Frame einer Aufnahme zur visuellen Bestätigung."
    )
    parser.add_argument(
        "--tif_dir", required=True, type=Path,
        help="Ordner mit den .tif-Dateien der Aufnahme",
    )
    parser.add_argument(
        "--crop_config", required=True, type=Path,
        help="Pfad zur crop_config.json (siehe scripts/prepare/select_crop.py)",
    )
    args = parser.parse_args(args_list)

    if not args.tif_dir.exists():
        raise FileNotFoundError(f"Aufnahme-Ordner nicht gefunden: {args.tif_dir}")
    if not args.crop_config.exists():
        raise FileNotFoundError(f"crop_config.json nicht gefunden: {args.crop_config}")

    with open(args.crop_config, encoding="utf-8") as f:
        crop_config = json.load(f)

    ok = confirm_crop(args.tif_dir, crop_config)
    if ok:
        print("Crop bestätigt.")
        sys.exit(0)
    else:
        print("Crop NICHT bestätigt.")
        sys.exit(1)


if __name__ == "__main__":
    main()
