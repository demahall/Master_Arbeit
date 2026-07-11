"""
confirm_crop_all.py – B1: Crop-Bestätigung für alle 7 Aufnahmen
===============================================================

Läuft alle SOURCE + TARGET-Aufnahmen der Reihe nach durch und zeigt
für jede Aufnahme das erste Frame mit der aktuellen Crop-Box.

Workflow pro Aufnahme:
  Y / Enter  → Crop bestätigt, weiter zur nächsten
  N / ESC    → Crop-Selektor öffnen, neue Box definieren (wird als
               Override in crop_config.json gespeichert)
  S          → Aufnahme überspringen (kein Override)

Ergebnis: crop_config.json enthält Default + Overrides für alle
Aufnahmen, bei denen der Default nicht passte.

Ausführen aus Projektwurzel:
    python -m Yang_Algorithmus.tools.confirm_crop_all
"""

import sys
import cv2
import numpy as np
from pathlib import Path



from paths import BASE_TIF_DIR, SOURCE_RECORDING, TARGET_RECORDINGS, get_output_dir
from Yang_Algorithmus.tools.crop_selector import (
    CropSelector, CropManager, confirm_crop, load_crop_for_recording,
)

ALL_RECORDINGS = [SOURCE_RECORDING] + TARGET_RECORDINGS


def _default_crop(recording_dir: Path, output_dir: Path) -> dict:
    """Gibt den Default-Crop (920×920, Bildmitte) zurück wenn kein Config existiert."""
    from Yang_Algorithmus.tools.crop_selector import _find_first_tif
    import cv2 as _cv2
    first = _find_first_tif(recording_dir)
    img = _cv2.imread(str(first), _cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Erstes Bild nicht lesbar: {first}")
    H, W = img.shape[:2]
    return {
        'crop_center_x': W // 2,
        'crop_center_y': H // 2,
        'crop_width':    920,
        'crop_height':   920,
    }


def run_for_recording(recording_dir: Path) -> str:
    """
    Bestätigt oder redefiniert den Crop für eine einzelne Aufnahme.
    Gibt 'confirmed', 'overridden' oder 'skipped' zurück.
    """
    output_dir = get_output_dir('yang', recording_dir)
    crop, source = load_crop_for_recording(recording_dir, output_dir)

    if crop is None:
        print(f"  [INFO] Kein Crop in config.json – verwende Bildmitte 920×920")
        crop = _default_crop(recording_dir, output_dir)

    source_label = {'override': 'Override', 'default': 'Global Default',
                    'legacy': 'Legacy', 'not_found': 'Nicht gefunden'}.get(source, source)
    print(f"\n{'─'*60}")
    print(f"  Aufnahme : {recording_dir.name}")
    print(f"  Quelle   : {source_label}")
    print(f"  Crop     : cx={crop['crop_center_x']}  cy={crop['crop_center_y']}  "
          f"{crop['crop_width']}×{crop['crop_height']} px")
    print(f"{'─'*60}")

    ok = confirm_crop(recording_dir, crop)

    if ok:
        print(f"  [✓] Crop bestätigt.")
        return 'confirmed'

    # Nicht bestätigt → Option: neu definieren oder überspringen
    print(f"\n  Crop nicht bestätigt.")
    print(f"  [N] Neu definieren (CropSelector öffnen)")
    print(f"  [S] Überspringen (kein Override speichern)")
    print(f"  Taste drücken … ", end='', flush=True)

    # Kurzes OpenCV-Fenster für die Wahl
    bar = np.full((60, 500, 3), 30, dtype=np.uint8)
    cv2.putText(bar, "N = neu definieren    S = ueberspringen",
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 230, 80), 1)
    cv2.namedWindow("Aktion", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Aktion", 500, 60)
    cv2.imshow("Aktion", bar)

    action = 'skip'
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k in (ord('n'), ord('N')):
            action = 'redefine'
            break
        if k in (ord('s'), ord('S'), 27):
            action = 'skip'
            break
        try:
            if cv2.getWindowProperty("Aktion", cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            break
    cv2.destroyAllWindows()
    print(action)

    if action == 'redefine':
        from Yang_Algorithmus.tools.crop_selector import _find_first_tif
        first = _find_first_tif(recording_dir)
        img = cv2.imread(str(first), cv2.IMREAD_COLOR)
        new_crop = CropSelector(img, title=f"Crop – {recording_dir.name}").run()
        if new_crop is None:
            print("  CropSelector abgebrochen. Aufnahme übersprungen.")
            return 'skipped'
        manager = CropManager(recording_dir, output_dir)
        manager.save(new_crop)
        print(f"  [✓] Override gespeichert: "
              f"cx={new_crop['crop_center_x']}  cy={new_crop['crop_center_y']}  "
              f"{new_crop['crop_width']}×{new_crop['crop_height']} px")
        return 'overridden'

    print("  Aufnahme übersprungen (kein Override).")
    return 'skipped'


def main():
    print("=" * 60)
    print("  B1 – Crop-Bestätigung für alle 7 Aufnahmen")
    print("=" * 60)
    print(f"  crop_config.json: D:/Masterthesis/Output_Data/Yang_Algorithmus/crop_config.json")
    print()

    results = {}
    for rec in ALL_RECORDINGS:
        recording_dir = BASE_TIF_DIR / rec
        if not recording_dir.exists():
            print(f"\n  [FEHLT] {rec}")
            results[rec] = 'missing'
            continue
        try:
            results[rec] = run_for_recording(recording_dir)
        except Exception as e:
            print(f"\n  [FEHLER] {rec}: {e}")
            results[rec] = 'error'

    print(f"\n{'='*60}")
    print("  Zusammenfassung:")
    print(f"{'='*60}")
    icons = {'confirmed': '✓', 'overridden': '→ Override', 'skipped': '⏭', 'missing': '✗', 'error': '!'}
    for rec, status in results.items():
        print(f"  [{icons.get(status, status)}] {rec}")

    n_ok = sum(1 for s in results.values() if s in ('confirmed', 'overridden'))
    print(f"\n  {n_ok}/{len(ALL_RECORDINGS)} Aufnahmen bestätigt/konfiguriert.")
    if n_ok == len(ALL_RECORDINGS):
        print("  B1 abgeschlossen. crop_config.json ist vollständig.")
    else:
        print("  Fehlende/übersprungene Aufnahmen erneut prüfen.")


if __name__ == "__main__":
    main()
