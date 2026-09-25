"""Baut die Aufnahmen-Registry fuer alle Aufnahmen unter Ausgewertete_Bilder/ auf.

Scannt jeden Aufnahme-Ordner, ordnet ihm eine eindeutige Kurz-ID (kurz_id) zu
und sucht die passende .mat-Kalibrierungsdatei in der mat/-Kopie (zuerst per
Namensabgleich, bei Abweichungen per Dateigroessen-Abgleich gegen das Original
in Evaluation/Data/). Das Ergebnis wird als aufnahmen_registry.csv geschrieben;
die Spalte 'valide' bleibt leer und wird erst von validate_mat.py befuellt.

kurz_id A-G ist fest an RECORDING_LETTERS in paths.py gebunden (Cross-Check in
_check_consistency); kurz_id H-O wird alphabetisch nach Ordnername neu
vergeben. Eine Erweiterung dieser Registry wirkt sich NICHT auf
RECORDING_LETTERS/RECORDINGS/ALL_RECORDINGS in paths.py aus.

Pipeline step 1/8: Erster Schritt der Mixed-Ansatz-Pipeline - registriert eine
neue Aufnahme, bevor sie validiert (validate_mat.py) und fuer das Training
gesplittet werden kann (run_mixed_apmt.py materialize).

Usage
-----
    python build_registry.py

Author: Danil Almahalli
Date: September 2026
"""
import csv
from pathlib import Path
from typing import Optional

from paths import AUFNAHMEN_DIR, AUFNAHMEN_MAT_DIR, AUFNAHMEN_REGISTRY_CSV

MAT_DIR = AUFNAHMEN_MAT_DIR
REGISTRY_CSV = AUFNAHMEN_REGISTRY_CSV

# Lokale, unabhaengige Kopie der urspruenglichen 7 Aufnahmenamen statt Import
# aus paths.RECORDING_LETTERS: RECORDING_LETTERS liest selbst aus
# aufnahmen_registry.csv, ein Import hier wuerde einen Zirkelbezug erzeugen
# (Registry lesen, um die Registry zu schreiben).
_BOOTSTRAP_NAMES = {
    "A": "GMNL_127N_6-5k_noAir_001_OK",
    "B": "GMNS_6_5k_127N_noAir_norattle_001_OK",
    "C": "GMNL_127N_6-5k_Air_001_OK",
    "D": "GMNS_6_5k_127N_withAir_tickle_001_OK",
    "E": "GMNS_6_5k_221_noAir_001_OK",
    "F": "GMNS_6_5k_221_withAir_001_OK",
    "G": "GMNL_127N_7-5k_Air_001_OK",
}

FIELDS = [
    "kurz_id", "original_ordner", "original_mat_filename", "mat_pfad",
    "n_frames_tif", "valide", "kommentar",
]


def _find_mat_copy(
    folder_name: str, mat_dir: Path, original_mat: Optional[Path]
) -> tuple[Optional[Path], str]:
    """Findet die mat/-Kopie fuer eine Aufnahme.

    Erst per exaktem Namensabgleich (mat_dir/{folder_name}.mat); falls das
    fehlschlaegt (Namensabweichung Ordner vs. mat-Kopie), per
    Dateigroessen-Abgleich gegen das noch vorhandene Original in
    Evaluation/Data/.

    Parameters
    ----------
    folder_name : str
        Name des Aufnahme-Ordners (original_ordner).
    mat_dir : Path
        Verzeichnis mit den mat/-Kopien aller Aufnahmen.
    original_mat : Path or None
        Pfad zur Original-.mat in Evaluation/Data/, falls vorhanden.

    Returns
    -------
    match : Path or None
        Gefundene mat/-Kopie, oder None falls keine gefunden wurde.
    kommentar : str
        Hinweistext fuer die kommentar-Spalte der Registry, leer falls
        der exakte Namensabgleich bereits erfolgreich war.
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
    """Scannt Ausgewertete_Bilder/ und baut die Registry-Zeilen auf.

    Iteriert ueber alle Aufnahme-Ordner (ausser mat/), vergibt kurz_id,
    rekonstruiert original_mat_filename aus Evaluation/Data/ und sucht die
    zugehoerige mat/-Kopie ueber _find_mat_copy().

    Returns
    -------
    rows : list of dict
        Eine Zeile pro Aufnahme, sortiert nach kurz_id. Spalten siehe FIELDS
        (kurz_id, original_ordner, original_mat_filename, mat_pfad,
        n_frames_tif, valide, kommentar).

    Raises
    ------
    FileNotFoundError
        Wenn AUFNAHMEN_DIR oder MAT_DIR nicht existiert.
    """
    if not AUFNAHMEN_DIR.exists():
        raise FileNotFoundError(f"{AUFNAHMEN_DIR} nicht gefunden")
    if not MAT_DIR.exists():
        raise FileNotFoundError(f"{MAT_DIR} nicht gefunden")

    recording_dirs = sorted(
        p for p in AUFNAHMEN_DIR.iterdir() if p.is_dir() and p.name != "mat"
    )

    name_to_letter = {name: letter for letter, name in _BOOTSTRAP_NAMES.items()}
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
    """Prueft die Registry gegen RECORDING_LETTERS (A-G) aus paths.py.

    Wirft eine Exception bei doppelten kurz_id oder falls eine der
    urspruenglichen 7 Aufnahmen (A-G) fehlt oder unter einem anderen
    original_ordner registriert wurde.

    Parameters
    ----------
    rows : list of dict
        Registry-Zeilen wie von build_registry() zurueckgegeben.

    Raises
    ------
    ValueError
        Bei doppelten kurz_id oder Widerspruch zu RECORDING_LETTERS.
    """
    ids = [r["kurz_id"] for r in rows]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Doppelte kurz_id in Registry: {sorted(dupes)}")

    for letter, name in _BOOTSTRAP_NAMES.items():
        matching = [r for r in rows if r["kurz_id"] == letter]
        if not matching:
            raise ValueError(f"RECORDING_LETTERS[{letter!r}]={name!r} fehlt in Registry")
        if matching[0]["original_ordner"] != name:
            raise ValueError(
                f"Widerspruch: RECORDING_LETTERS[{letter!r}]={name!r} != "
                f"Registry original_ordner={matching[0]['original_ordner']!r}"
            )


def write_registry(rows: list[dict]) -> None:
    """Schreibt die Registry-Zeilen als CSV nach REGISTRY_CSV.

    Parameters
    ----------
    rows : list of dict
        Registry-Zeilen wie von build_registry() zurueckgegeben.
    """
    with open(REGISTRY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Baut die Registry, prueft sie und schreibt sie nach REGISTRY_CSV.

    Druckt anschliessend eine Zusammenfassung auf stdout: Anzahl der
    Aufnahmen sowie eine Zeile pro Aufnahme mit einer '[!]'-Markierung fuer
    Eintraege mit nicht-leerem kommentar-Feld.
    """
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
