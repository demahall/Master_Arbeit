"""build_registry.py – Baut die Aufnahmen-Registry (Pipeline step 1/8).

Dünner Wrapper um kaefigdynamik.data.registry.main_build(): scannt
config/paths.yaml → base_dir/Ausgewertete_Bilder/ und schreibt
aufnahmen_registry.csv. Muss vor dem Validierungsschritt laufen:

    python -m kaefigdynamik.data.registry validate

(kein eigenes scripts/train/-Skript dafür - siehe kaefigdynamik/data/
registry.py's eigenen CLI-Dispatch build|validate).

Verwendung
----------
    python -m scripts.train.build_registry

Author: Danil Almahalli
Date: September 2026
"""
import argparse

from kaefigdynamik.data.registry import main_build


def main(args_list: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Baut aufnahmen_registry.csv aus config/paths.yaml -> "
                    "base_dir/Ausgewertete_Bilder/ (Pipeline step 1/8)."
    )
    parser.parse_args(args_list)
    main_build()


if __name__ == "__main__":
    main()
