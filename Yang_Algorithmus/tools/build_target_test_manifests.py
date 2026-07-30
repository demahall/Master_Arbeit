"""build_target_test_manifests.py – target_test_manifest.csv fuer alle 7 Aufnahmen (T15)

Erzeugt fuer jede Aufnahme in RECORDING_LETTERS (A-G) eine
target_test_manifest.csv unter MASK_DIR/<name>/ (via datensplit.py::
compute_target_test_manifest() + write_manifest(), NUR Test-Rolle, keine
Bildkopien - siehe T15/DD#58-Migration).

select_target_split() haengt nur von der Ziel-Aufnahme selbst ab (Frame-
Anzahl + seed), nicht vom gepaarten Source - ein Manifest pro Aufnahme
deckt daher JEDES Source/Target-Pairing ab, in dem diese Aufnahme als
Target auftritt (z.B. A_nach_B und spaeter B_nach_A brauchen je das
Manifest der jeweiligen TARGET-Aufnahme, nicht des Paares).

Wird fuer alle 7 RECORDINGS erzeugt (nicht nur B-G), weil B_nach_A (T10,
Yang-Reproduktion) A als Target verwendet.

Verwendung (aus Projektstamm):
    python -m Yang_Algorithmus.tools.build_target_test_manifests
"""
from paths import RECORDINGS, MASK_DIR
from datensplit import compute_target_test_manifest, write_manifest


def main() -> None:
    for letter, info in RECORDINGS.items():
        out_path = MASK_DIR / info['name'] / 'target_test_manifest.csv'
        entries = compute_target_test_manifest(letter, seed=42, train_count=1000, val_count=30)
        write_manifest(entries, out_path)
        print(f"  {letter} ({info['name']}): {len(entries)} Test-Frames -> {out_path}")


if __name__ == '__main__':
    main()
