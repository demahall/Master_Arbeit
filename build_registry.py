"""build_registry.py – Aufnahmen-Registry (T11)

Erstellt aufnahmen_registry.csv unter BASE_DIR/Ausgewertete_Bilder/ mit den
Spalten kurz_id, original_ordner, original_mat_filename, mat_pfad,
n_frames_tif, valide (leer, wird von T12/validate_mat.py befuellt), kommentar.

Bewusst eigenstaendig vom Dateisystem abgeleitet, OHNE Rueckwirkung auf
RECORDING_LETTERS/RECORDINGS/ALL_RECORDINGS in paths.py: eine Erweiterung von
RECORDING_LETTERS wuerde ALL_RECORDINGS sofort von 7 auf 15 Eintraege
vergroessern und damit run_yang_eval.py/aggregate_yang.py/confirm_crop_all.py/
plot_results.py beim naechsten Lauf auf 8 noch unvorbereitete Aufnahmen
(keine Masken/Crop-Config) treffen lassen. Die tatsaechliche Verdrahtung
(get_aufnahme(kurz_id), flache Konvention) ist T13s Aufgabe.

kurz_id A-G: identisch zu RECORDING_LETTERS uebernommen (Cross-Check in
_check_consistency). kurz_id H-O: neu vergeben in alphabetischer
Ordnername-Reihenfolge fuer die restlichen Aufnahmen.

Pfade (AUFNAHMEN_DIR/AUFNAHMEN_MAT_DIR/AUFNAHMEN_REGISTRY_CSV) kommen seit
T13 aus paths.py (SSOT, Do-NOT-Regel: keine hartkodierten Pfade ausserhalb
paths.py) statt hier lokal zusammengesetzt zu werden.
"""
import csv
from pathlib import Path
from typing import Optional

from paths import AUFNAHMEN_DIR, AUFNAHMEN_MAT_DIR, AUFNAHMEN_REGISTRY_CSV, RECORDING_LETTERS

MAT_DIR = AUFNAHMEN_MAT_DIR
REGISTRY_CSV = AUFNAHMEN_REGISTRY_CSV

FIELDS = [
    "kurz_id", "original_ordner", "original_mat_filename", "mat_pfad",
    "n_frames_tif", "valide", "kommentar",
]


def _find_mat_copy(
    folder_name: str, mat_dir: Path, original_mat: Optional[Path]
) -> tuple[Optional[Path], str]:
    """Findet die mat/-Kopie fuer eine Aufnahme.

    Erst per exaktem Namensabgleich (mat/{folder_name}.mat); falls das
    fehlschlaegt (Namensabweichung Ordner vs. mat-Kopie), per
    Dateigroessen-Abgleich gegen das noch vorhandene Original in
    Evaluation/Data/. Rueckgabe: (Pfad oder None, Kommentar-Fragment).
    """
    exact = mat_dir / f"{folder_name}.mat"
    if exact.exists():
        return exact, ""

    if original_mat is not None and original_mat.exists():
        target_size = original_mat.stat().st_size
        for candidate in mat_dir.glob("*.mat"):
            if candidate.stat().st_size == target_size:
                return candidate, (
                    f"mat_pfad per Dateigroesse gematcht (Namensabweichung: "
                    f"Ordner={folder_name!r} vs. mat-Kopie={candidate.name!r})"
                )

    return None, "mat_pfad nicht gefunden - manuell pruefen"


def build_registry() -> list[dict]:
    if not AUFNAHMEN_DIR.exists():
        raise FileNotFoundError(f"{AUFNAHMEN_DIR} nicht gefunden")
    if not MAT_DIR.exists():
        raise FileNotFoundError(f"{MAT_DIR} nicht gefunden")

    recording_dirs = sorted(
        p for p in AUFNAHMEN_DIR.iterdir() if p.is_dir() and p.name != "mat"
    )

    name_to_letter = {name: letter for letter, name in RECORDING_LETTERS.items()}
    used_letters = set(name_to_letter.values())
    next_letters = iter(
        l for l in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if l not in used_letters
    )

    rows = []
    for folder in recording_dirs:
        name = folder.name
        kommentar_parts = []

        kurz_id = name_to_letter[name] if name in name_to_letter else next(next_letters)

        # original_mat_filename: aus Evaluation/Data/ rekonstruieren, falls vorhanden
        eval_data = folder / "Evaluation" / "Data"
        original_mat_files = sorted(eval_data.glob("*.mat")) if eval_data.exists() else []
        if len(original_mat_files) >= 1:
            original_mat = original_mat_files[0]
            original_mat_filename = original_mat.name
            if len(original_mat_files) > 1:
                kommentar_parts.append(
                    f"{len(original_mat_files)} .mat in Evaluation/Data gefunden, erste genommen"
                )
        else:
            original_mat = None
            original_mat_filename = ""
            kommentar_parts.append(
                "original_mat_filename nicht rekonstruierbar (kein Evaluation/Data) - manuell nachtragen"
            )

        mat_pfad, match_kommentar = _find_mat_copy(name, MAT_DIR, original_mat)
        if match_kommentar:
            kommentar_parts.append(match_kommentar)

        n_frames_tif = len(list(folder.glob("*.tif")))

        rows.append({
            "kurz_id": kurz_id,
            "original_ordner": name,
            "original_mat_filename": original_mat_filename,
            "mat_pfad": str(mat_pfad) if mat_pfad else "",
            "n_frames_tif": n_frames_tif,
            "valide": "",
            "kommentar": "; ".join(kommentar_parts),
        })

    rows.sort(key=lambda r: r["kurz_id"])
    return rows


def _check_consistency(rows: list[dict]) -> None:
    ids = [r["kurz_id"] for r in rows]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Doppelte kurz_id in Registry: {sorted(dupes)}")

    for letter, name in RECORDING_LETTERS.items():
        matching = [r for r in rows if r["kurz_id"] == letter]
        if not matching:
            raise ValueError(f"RECORDING_LETTERS[{letter!r}]={name!r} fehlt in Registry")
        if matching[0]["original_ordner"] != name:
            raise ValueError(
                f"Widerspruch: RECORDING_LETTERS[{letter!r}]={name!r} != "
                f"Registry original_ordner={matching[0]['original_ordner']!r}"
            )


def write_registry(rows: list[dict]) -> None:
    with open(REGISTRY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = build_registry()
    _check_consistency(rows)
    write_registry(rows)

    print(f"{len(rows)} Aufnahmen -> {REGISTRY_CSV}")
    for r in rows:
        flag = "  [!]" if r["kommentar"] else ""
        print(f"  {r['kurz_id']}: {r['original_ordner']} ({r['n_frames_tif']} tif){flag}")
        if r["kommentar"]:
            print(f"       {r['kommentar']}")


if __name__ == "__main__":
    main()
