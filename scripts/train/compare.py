"""compare.py – Delta Supervised vs. APMT pro Aufnahme (Pipeline step 7/8).

Dünner Wrapper um kaefigdynamik.evaluation.compare.main(): liest zwei mit
scripts/train/evaluate.py erzeugte Summary-CSVs (ein --method sup-Lauf, ein
--method apmt-Lauf, DESSELBEN Split-Ordners) und berechnet delta_iou/
delta_centroid_dev_px/mm pro kurz_id.

Verwendung
----------
    python -m scripts.train.compare \\
        --sup_summary <split_dir>/yang_eval_summary_sup_run1.csv \\
        --apmt_summary <split_dir>/yang_eval_summary_apmt_run1.csv \\
        --out <delta.csv>

Author: Danil Almahalli
Date: September 2026
"""
from kaefigdynamik.evaluation.compare import main

if __name__ == "__main__":
    main()
