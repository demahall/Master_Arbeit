"""plot_orbit.py – Käfigorbit-Visualisierung für eine mit predict_centroids.py erzeugte CSV.

Dünner Wrapper um kaefigdynamik.visualization.plot_orbit.main() (--mode full):
vergleicht die Vorhersage-CSV aus scripts/apply/predict_centroids.py gegen
die Holland-Referenz (.mat), farbcodiert über frame_nr.

Verwendung
----------
    python -m scripts.apply.plot_orbit \\
        --recording <Name, nur Konsolen-Logging> \\
        --yang-csv <ergebnis.csv aus predict_centroids.py> \\
        --mat-file <evalParam.mat> \\
        --output <orbit.svg>

    # Neue Aufnahme OHNE .mat (Anwenden-Pfad ohne Holland-Referenz):
    # --mat-file einfach weglassen - kein Dialog, nur die reine
    # Vorhersage-Punktwolke, kein grauer Holland-Kontext/Lagerzentrum.
    python -m scripts.apply.plot_orbit \\
        --recording <Name> --yang-csv <ergebnis.csv> --output <orbit.svg>

Siehe kaefigdynamik/visualization/plot_orbit.py --help für alle Optionen
(--xlim/--ylim für manuellen Zoom, --recording nur für Konsolen-Logging).

Author: Danil Almahalli
Date: September 2026
"""
from kaefigdynamik.visualization.plot_orbit import main

if __name__ == "__main__":
    main()
