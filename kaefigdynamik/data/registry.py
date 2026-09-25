"""Aufnahmen-Registry: aufbauen (build_registry) und validieren (validate_mat).

Zusammengeführt aus den früheren Root-Skripten build_registry.py +
validate_mat.py (Repo-Umbau U2, git history siehe dortige Commits). Beide
Arbeitsschritte bleiben inhaltlich unverändert, nur in einem Modul
zusammengefasst:

build_registry()/write_registry()/main_build()
    Scannt jeden Aufnahme-Ordner unter AUFNAHMEN_DIR, ordnet ihm eine
    eindeutige Kurz-ID (kurz_id) zu und sucht die passende .mat-
    Kalibrierungsdatei in der mat/-Kopie (zuerst per Namensabgleich, bei
    Abweichungen per Dateigroessen-Abgleich gegen das Original in
    Evaluation/Data/). Ergebnis: aufnahmen_registry.csv, Spalte 'valide'
    bleibt leer.

    kurz_id A-G ist fest an die urspruenglichen 7 Aufnahmenamen gebunden
    (_BOOTSTRAP_NAMES unten, Cross-Check in _check_consistency - historisch
    identisch zum inzwischen entfernten RECORDING_LETTERS aus paths.py, U3);
    kurz_id H-O wird alphabetisch nach Ordnername neu vergeben.

validate_entry()/validate_registry()/main_validate()
    Prueft fuer jeden Eintrag in aufnahmen_registry.csv, ob die zugeordnete
    mat-Datei fuer die Mixed-Ansatz-Pipeline nutzbar ist, und schreibt das
    Ergebnis in die Spalte 'valide' ("True"/"False") zurueck. Importiert
    ausschliesslich EvalParams.from_mat(), nie den rohen HDF5/MATLAB-Reader
    direkt.

    Drei Kriterien pro Eintrag:
        (a) mat ladbar        - EvalParams.from_mat(mat_pfad) wirft keine
                                 Exception.
        (b) Zhou-Parameter da - cage_outer vorhanden UND nach NaN/Inf-
                                 Filterung bleibt mindestens ein valider
                                 Frame (ep.n_frames > 0). Faellt in der
                                 Praxis mit (a) zusammen: from_mat() wirft
                                 bereits KeyError, wenn evalParam.cageZhouOuter
                                 die Pflicht-Unterfelder 'a'/'b'/'alpha' nicht
                                 enthaelt (mehrere Aufnahmen speichern dort
                                 nur einen Kreisfit - Felder
                                 'radius'/'u'/'xCenter'/'yCenter', keine
                                 Ellipsenparameter). Das zaehlt hier bereits
                                 als "nicht ladbar", kein separater
                                 Fehlerfall.
        (c) Plausibilitaet    - |n_frames_tif - n_frames_raw| <= Toleranz
                                 (tol = max(5, 1% von n_frames_tif)).

    Idempotenz: Validierungsnotizen werden hinter dem festen Marker
    T12_MARKER an das kommentar-Feld angehaengt. Ein erneuter Lauf entfernt
    zuerst den zuletzt von diesem Modul geschriebenen Abschnitt, bevor er
    die frische Notiz anhaengt - Kommentare aus build_registry() (vor dem
    Marker) bleiben dabei erhalten.

    Hartes Gate fuer die Split-Erzeugung: split.py darf ausschliesslich
    Zeilen mit valide==True konsumieren. validate_registry() berechnet
    'valide' bei jedem Lauf vollstaendig neu (kein Cache).

Pipeline steps 1/8 (build) und 2/8 (validate) der Mixed-Ansatz-Pipeline -
build muss vor validate laufen, validate vor der Split-Erzeugung
(kaefigdynamik/data/split.py::split_mixed()).

Usage
-----
    python -m kaefigdynamik.data.registry build
    python -m kaefigdynamik.data.registry validate

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Optional

from kaefigdynamik.io.eval_params import EvalParams
from kaefigdynamik.paths import AUFNAHMEN_DIR, AUFNAHMEN_MAT_DIR, AUFNAHMEN_REGISTRY_CSV

MAT_DIR = AUFNAHMEN_MAT_DIR
REGISTRY_CSV = AUFNAHMEN_REGISTRY_CSV

FIELDS = [
    "kurz_id", "original_ordner", "original_mat_filename", "mat_pfad",
    "n_frames_tif", "valide", "kommentar",
]

# Lokale, unabhaengige Kopie der urspruenglichen 7 Aufnahmenamen (vormals
# spiegelte dies paths.RECORDING_LETTERS, das seinerseits aus
# aufnahmen_registry.csv gelesen hat und beim Repo-Umbau U3 entfernt wurde,
# da sein einziger Konsument (mittelpunkt_csv.py) geloescht wurde). Ein
# Import wuerde ohnehin einen Zirkelbezug erzeugen (Registry lesen, um die
# Registry zu schreiben).
_BOOTSTRAP_NAMES = {
    "A": "GMNL_127N_6-5k_noAir_001_OK",
    "B": "GMNS_6_5k_127N_noAir_norattle_001_OK",
    "C": "GMNL_127N_6-5k_Air_001_OK",
    "D": "GMNS_6_5k_127N_withAir_tickle_001_OK",
    "E": "GMNS_6_5k_221_noAir_001_OK",
    "F": "GMNS_6_5k_221_withAir_001_OK",
    "G": "GMNL_127N_7-5k_Air_001_OK",
}

TOLERANCE_ABS_FRAMES = 5
TOLERANCE_REL = 0.01

T12_MARKER = " || T12: "


# ===========================================================================
# BUILD (frueher build_registry.py)
# ===========================================================================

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
    """Prueft die Registry gegen die urspruenglichen 7 Aufnahmenamen (_BOOTSTRAP_NAMES).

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
        Bei doppelten kurz_id oder Widerspruch zu _BOOTSTRAP_NAMES.
    """
    ids = [r["kurz_id"] for r in rows]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Doppelte kurz_id in Registry: {sorted(dupes)}")

    for letter, name in _BOOTSTRAP_NAMES.items():
        matching = [r for r in rows if r["kurz_id"] == letter]
        if not matching:
            raise ValueError(f"_BOOTSTRAP_NAMES[{letter!r}]={name!r} fehlt in Registry")
        if matching[0]["original_ordner"] != name:
            raise ValueError(
                f"Widerspruch: _BOOTSTRAP_NAMES[{letter!r}]={name!r} != "
                f"Registry original_ordner={matching[0]['original_ordner']!r}"
            )


def write_registry(rows: list[dict], path: Path = REGISTRY_CSV) -> None:
    """Schreibt die Registry-Zeilen als CSV nach path.

    Parameters
    ----------
    rows : list of dict
        Registry-Zeilen wie von build_registry()/validate_registry()
        zurueckgegeben.
    path : Path, optional
        Zielpfad, Default REGISTRY_CSV.
    """
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main_build() -> None:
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


# ===========================================================================
# VALIDATE (frueher validate_mat.py)
# ===========================================================================

def _frame_count_tolerance(n_frames_tif: int) -> int:
    """Berechnet die zulaessige Toleranz fuer Kriterium (c) (Plausibilitaet).

    Parameters
    ----------
    n_frames_tif : int
        Anzahl der .tif-Dateien im Aufnahme-Ordner.

    Returns
    -------
    tol : int
        max(TOLERANCE_ABS_FRAMES, TOLERANCE_REL * n_frames_tif), gerundet.
    """
    return max(TOLERANCE_ABS_FRAMES, round(TOLERANCE_REL * n_frames_tif))


def validate_entry(mat_pfad: str, n_frames_tif: int) -> tuple[bool, str]:
    """Prueft eine einzelne mat-Datei gegen die drei Validierungskriterien.

    Parameters
    ----------
    mat_pfad : str
        Pfad zur mat/-Kopie der Aufnahme.
    n_frames_tif : int
        Anzahl der .tif-Dateien im Aufnahme-Ordner (Kriterium c).

    Returns
    -------
    valide : bool
        True wenn alle drei Kriterien erfuellt sind.
    kommentar : str
        Leer bei Erfolg, sonst eine kurze Fehlerbeschreibung.
    """
    if not mat_pfad or not Path(mat_pfad).exists():
        return False, "mat_pfad fehlt oder existiert nicht"

    try:
        ep = EvalParams.from_mat(mat_pfad)
    except Exception as e:
        return False, f"mat nicht ladbar via EvalParams.from_mat(): {e}"

    try:
        if ep.cage_outer is None or ep.n_frames == 0:
            return False, "Keine validen Zhou-Frames nach NaN/Inf-Filterung (cage_outer leer)"

        diff = abs(n_frames_tif - ep.n_frames_raw)
        tol = _frame_count_tolerance(n_frames_tif)
        if diff > tol:
            return False, (
                f"Plausibilitaet fehlgeschlagen: n_frames_tif={n_frames_tif} vs. "
                f"n_frames_raw={ep.n_frames_raw} (Differenz={diff} > Toleranz={tol})"
            )
        return True, ""
    finally:
        ep.close()


def _update_kommentar(kommentar: str, note: str) -> str:
    """Ersetzt einen vorherigen T12_MARKER-Abschnitt idempotent durch die aktuelle Notiz.

    Parameters
    ----------
    kommentar : str
        Bisheriger Inhalt der kommentar-Spalte (kann Text vor dem Marker
        enthalten, z.B. von build_registry()).
    note : str
        Neue Validierungsnotiz, leer bei erfolgreicher Validierung.

    Returns
    -------
    kommentar : str
        kommentar mit ersetztem/angehaengtem T12_MARKER-Abschnitt.
    """
    idx = kommentar.find(T12_MARKER)
    base = kommentar[:idx] if idx != -1 else kommentar
    return f"{base}{T12_MARKER}{note}" if note else base


def validate_registry(rows: list[dict]) -> list[dict]:
    """Validiert alle Registry-Zeilen und aktualisiert 'valide'/'kommentar'.

    Parameters
    ----------
    rows : list of dict
        Registry-Zeilen wie von load_registry() zurueckgegeben.

    Returns
    -------
    rows : list of dict
        Dieselben Zeilen mit aktualisierten Feldern 'valide' und 'kommentar'.
    """
    for row in rows:
        valide, note = validate_entry(row["mat_pfad"], int(row["n_frames_tif"]))
        row["valide"] = str(valide)
        row["kommentar"] = _update_kommentar(row.get("kommentar", ""), note)
    return rows


def load_registry(path: Path = REGISTRY_CSV) -> list[dict]:
    """Laedt die Aufnahmen-Registry als Liste von Zeilen.

    Parameters
    ----------
    path : Path, optional
        Pfad zur aufnahmen_registry.csv, Default REGISTRY_CSV.

    Returns
    -------
    rows : list of dict
        Registry-Zeilen wie im CSV gespeichert.
    """
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify_swap_detection() -> bool:
    """Eigenstaendiger Verifikationstest fuer Kriterium (c) (kein pytest).

    Simuliert eine vertauschte mat-Datei, indem Aufnahme 'H' (1236
    tif-Dateien) die mat-Datei von Aufnahme 'A' (laedt fehlerfrei,
    n_frames_raw=1300) zugeordnet wird. Muss ueber Kriterium (c)
    (Plausibilitaet) als invalide erkannt werden.

    Returns
    -------
    ok : bool
        True wenn die Vertauschung korrekt als invalide erkannt wurde.
    """
    rows = load_registry()
    by_id = {r["kurz_id"]: r for r in rows}
    a, h = by_id["A"], by_id["H"]

    valide, note = validate_entry(a["mat_pfad"], int(h["n_frames_tif"]))
    ok = valide is False
    print(f"[verify_swap_detection] valide={valide} note={note!r}")
    print(
        "PASS - vertauschte mat-Datei als invalide erkannt" if ok
        else "FAIL - Vertauschung NICHT erkannt!"
    )
    return ok


def main_validate() -> None:
    """Laedt, validiert und schreibt die Registry, druckt eine Zusammenfassung.

    Beim direkten Aufruf als Skript folgt danach verify_swap_detection() als
    zusaetzlicher Selbsttest (siehe __main__-Block).
    """
    rows = load_registry()
    rows = validate_registry(rows)
    write_registry(rows)

    n_valid = sum(1 for r in rows if r["valide"] == "True")
    print(f"{len(rows)} Aufnahmen geprueft, {n_valid} valide, {len(rows) - n_valid} invalide.")
    for r in rows:
        status = "OK     " if r["valide"] == "True" else "INVALID"
        print(f"  {r['kurz_id']} [{status}] {r['original_ordner']}")
        if r["valide"] != "True":
            t12_note = r["kommentar"].split(T12_MARKER, 1)[-1]
            print(f"       {t12_note}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("build", "validate"):
        print("Usage: python -m kaefigdynamik.data.registry {build|validate}")
        sys.exit(1)

    if sys.argv[1] == "build":
        main_build()
    else:
        main_validate()
        print()
        ok = verify_swap_detection()
        sys.exit(0 if ok else 1)
