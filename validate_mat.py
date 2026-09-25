"""Validiert die aufnahmen_registry.csv gegen die zugeordneten Holland-.mat-Dateien.

Prueft fuer jeden Eintrag in aufnahmen_registry.csv, ob die zugeordnete
mat-Datei fuer die Mixed-Ansatz-Pipeline nutzbar ist, und schreibt das
Ergebnis in die Spalte 'valide' ("True"/"False") zurueck. Importiert
ausschliesslich EvalParams.from_mat(), nie mat_loader.py direkt.

Drei Kriterien pro Eintrag
--------------------------
(a) mat ladbar        - EvalParams.from_mat(mat_pfad) wirft keine Exception.
(b) Zhou-Parameter da - cage_outer vorhanden UND nach NaN/Inf-Filterung
                        bleibt mindestens ein valider Frame (ep.n_frames > 0).
                        Faellt in der Praxis mit (a) zusammen: from_mat()
                        wirft bereits KeyError, wenn evalParam.cageZhouOuter
                        die Pflicht-Unterfelder 'a'/'b'/'alpha' nicht enthaelt
                        (mehrere Aufnahmen speichern dort nur einen Kreisfit -
                        Felder 'radius'/'u'/'xCenter'/'yCenter', keine
                        Ellipsenparameter). Das zaehlt hier bereits als
                        "nicht ladbar", kein separater Fehlerfall.
(c) Plausibilitaet    - |n_frames_tif - n_frames_raw| <= Toleranz.

Toleranzregel (c), explizit dokumentiert
-----------------------------------------
tol = max(TOLERANCE_ABS_FRAMES=5, round(TOLERANCE_REL=1% * n_frames_tif))

Begruendung: Alle bisher fehlerfrei ladbaren Aufnahmen zeigen exakte
Uebereinstimmung n_frames_tif == n_frames_raw - es gibt also keinen
beobachteten Fall einer legitimen Differenz > 0. Die Toleranz ist trotzdem
bewusst nicht 0, um kuenftige, tatsaechlich legitime Trimm-Abweichungen an
der Aufnahme-Grenze (z.B. 1-2 Frames) nicht faelschlich als Vertauschung zu
markieren. Sie ist aber klein genug, um eine grobe Vertauschung (z.B. eine
1300-Frame-mat auf einem 1236-Frame-Ordner, Differenz=64) zuverlaessig
durchfallen zu lassen. Siehe verify_swap_detection().

Idempotenz
----------
Validierungsnotizen werden hinter dem festen Marker T12_MARKER an das
kommentar-Feld angehaengt. Ein erneuter Lauf entfernt zuerst den zuletzt von
diesem Skript geschriebenen Abschnitt, bevor er die frische Notiz anhaengt -
Kommentare aus build_registry.py (vor dem Marker) bleiben dabei erhalten.

Hartes Gate fuer die Split-Erzeugung
-------------------------------------
datensplit.py darf ausschliesslich Zeilen mit valide==True konsumieren.
validate_mat.py berechnet 'valide' bei jedem Lauf vollstaendig neu (kein
Cache, daher innerhalb eines Laufs nie veraltet).

Pipeline step 2/8: Zweiter Schritt der Mixed-Ansatz-Pipeline - validiert eine
neu registrierte Aufnahme (build_registry.py), bevor sie in den Trainingssplit
aufgenommen werden kann (run_mixed_apmt.py materialize).

Usage
-----
    python validate_mat.py

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from mat_loader.eval_params import EvalParams
from paths import AUFNAHMEN_REGISTRY_CSV

REGISTRY_CSV = AUFNAHMEN_REGISTRY_CSV

FIELDS = [
    "kurz_id", "original_ordner", "original_mat_filename", "mat_pfad",
    "n_frames_tif", "valide", "kommentar",
]

TOLERANCE_ABS_FRAMES = 5
TOLERANCE_REL = 0.01

T12_MARKER = " || T12: "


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
        enthalten, z.B. von build_registry.py).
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


def write_registry(rows: list[dict], path: Path = REGISTRY_CSV) -> None:
    """Schreibt die Registry-Zeilen als CSV nach path.

    Parameters
    ----------
    rows : list of dict
        Registry-Zeilen wie von validate_registry() zurueckgegeben.
    path : Path, optional
        Zielpfad, Default REGISTRY_CSV.
    """
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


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


def main() -> None:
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
    main()
    print()
    ok = verify_swap_detection()
    sys.exit(0 if ok else 1)
