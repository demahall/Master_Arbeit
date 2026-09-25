"""make_split.py – Materialisiert den Mixed-Split einmalig auf Platte (Pipeline step 4/8).

Dünner Wrapper um kaefigdynamik.data.split.split_mixed() + materialize():
wählt pro validem Aufnahme-Ordner (aufnahmen_registry.csv, valide==True)
Source/Target/Val/Test-Frames aus einer Permutation und kopiert Source/Val
(+ Masken) nach --split_dir. frame_selection_seed bleibt FIX (Default 42) -
identischer Split für alle Trainings-Seeds/Modi, die anschließend darauf
trainieren (scripts/train/train.py).

Verwendung
----------
    python -m scripts.train.make_split --split_dir <Zielordner>

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import argparse
from pathlib import Path

from kaefigdynamik.data.split import split_mixed, materialize


def main(args_list: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Materialisiert den Mixed-Split einmalig auf Platte "
                    "(Pipeline step 4/8)."
    )
    parser.add_argument(
        "--split_dir", required=True, type=Path,
        help="Zielordner für den materialisierten Split (source/target/val/ "
             "+ split_manifest.csv)",
    )
    parser.add_argument(
        "--frame_selection_seed", type=int, default=42,
        help="Seed für die Frame-Auswahl (Standard: 42, FIX über alle "
             "Trainings-Läufe halten)",
    )
    args = parser.parse_args(args_list)

    print(f"Mixed-Split (frame_selection_seed={args.frame_selection_seed}) wird berechnet ...")
    entries = split_mixed(seed=args.frame_selection_seed)
    manifest = materialize(entries, args.split_dir)

    print(f"\nMaterialisiert: {manifest}")
    print(f"  source/: {sum(1 for e in entries if e.rolle == 'source')} Frames")
    print(f"  target/: {sum(1 for e in entries if e.rolle == 'target')} Frames")
    print(f"  val/:    {sum(1 for e in entries if e.rolle == 'val')} Frames")
    print(f"  test:    {sum(1 for e in entries if e.rolle == 'test')} Frames "
          f"(Manifest-Referenz, nicht kopiert)")


if __name__ == "__main__":
    main()
