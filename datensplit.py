"""Strategy-Pattern Split-Erzeugung für zwei Experimente (Transfer, Mixed).

Zwei Experimente (Transfer, Mixed) mit identischem Trainingssetup, aber
unterschiedlicher Dateiselektion. Die Selektion lebt hier, nicht im Training
(training_apmt.py) - Ablation braucht beweisbar identische Daten.

Wird importiert von run_mixed_apmt.py (materialize/train/train-supervised),
run_apmt_eval.py und Yang_Algorithmus/tools/build_target_test_manifests.py.

Einheitlicher Selektions-Mechanismus
-------------------------------------
Ausschließlich select_frames()/select_target_split() (choice-basiert,
Yang_Algorithmus.pipeline.training_apmt) - kein dritter RNG-Mechanismus.
dataset.split_dataset() ist für neue Splits DEPRECATED (Kommentar dort):
rng.permutation() liefert bei identischem Seed eine ANDERE Permutation als
rng.choice(n, n, replace=False) (empirisch verifiziert) - beide Ansätze
sind NICHT austauschbar.

split_transfer(source_id, target_id, seed)
-------------------------------------------
Reproduziert bit-identisch die Trainings-Selektion aus training_apmt.py
(Yang-Reproduktion): n_source_frames=60 Source-Frames via select_frames(),
Target 1000 Train / 30 Val / Rest Test via select_target_split().
source_id/target_id sind Buchstaben aus RECORDING_LETTERS (A-G). Auflösung
über paths.get_aufnahme() statt der aktuell defekten
BASE_TIF_DIR/RECORDINGS-Pfadkette - identische zugrunde liegende TIF-Dateien
und metadata.csv, nur über den neuen Registry-Resolver aufgelöst. Nutzt
CageBearingDataset (bestehende flag=='OK'-Filterung + Sortierung nach
frame_nr) - genau dieselbe "Bad-Frame-Filterung", die das Training real
durchläuft.

split_mixed(seed)
------------------
Pro validem Aufnahme-Ordner (aufnahmen_registry.csv, valide==True) dieselben
vier Rollen (Source/Target/Val/Test) aus EINER Permutation
(_select_four_way_split(), verallgemeinert die Methodik von
select_target_split() auf vier statt drei Slices). Quoten sind ABSOLUTE
Zahlen PRO ORDNER (nicht global) - siehe
N_SOURCE_PER_FOLDER/N_TARGET_PER_FOLDER/N_VAL_PER_FOLDER unten: bewusst so
parametrisiert, weil die Anzahl valider Ordner sich ändern kann (aktuell 9
von 15) und nicht garantiert durch eine schöne Zahl teilbar ist -
Gesamtsumme ergibt sich automatisch als n_valid_folders * Quote, ohne
Teilbarkeits-Neurechnung. Neue valide Ordner => nur die Konstanten hier
anpassen.

Bad-Frame-Filterung VOR Selektion: mask_generator.generate_mask()/
check_quality() (bestehende generische Funktion) wird auf ALLE validen
Holland-Frames eines Ordners angewandt (nicht nur Source/Val) - ein
gemeinsamer "guter Frames"-Pool für alle vier Rollen ist einfacher und
konservativer als rollen-spezifische Filterkriterien (Target/Test würden
mit einer schlechten Holland-Ellipse zwar nicht direkt supervisiert, aber
Test dient später dem Vergleich gegen Holland - auch dort sind kaputte
Frames unerwünscht).

Masken-Generierung (bestehende generische Funktion) NUR für Source+Val, und
nur für die tatsächlich selektierten Frames (nicht den ganzen Ordner) -
materialize() ruft generate_mask() gezielt für diese kleine Teilmenge auf.

materialize(entries, out_dir)
-------------------------------
Kopiert Frames (+ Masken für Source/Val) mit Herkunfts-Prefix
({kurz_id}_frame_{nr}.tif) nach out_dir/{source,target,val}/. Test-Rollen
werden NICHT kopiert (aus split_mixed() typischerweise tausende Frames pro
Ordner) - nur als Manifest-Referenz auf original_pfad gespeichert.
split_manifest.csv-Spalten: original_pfad, kurz_id, rolle, neuer_name, seed,
strategie.

Seeds
-----
frame_selection_seed (hier: seed-Parameter aller Split-Funktionen) ist FEST
je Experiment (Default 42) - unabhängig vom späteren Trainings-Seed
(init_seed in TrainConfig), der hier überhaupt nicht vorkommt.

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import csv
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import paths
from mat_loader.eval_params import EvalParams
from mat_loader.frame_alignment import build_frame_alignment, get_valid_frames
from Yang_Algorithmus.pipeline.mask_generator import (
    DEFAULT_IMAGE_SHAPE, EllipseFit, HollandResult, generate_mask,
)
from Yang_Algorithmus.pipeline.training_apmt import (
    select_frames, select_target_split, assert_disjoint_train_val,
)

DEFAULT_FRAME_SELECTION_SEED = 42

# ── Mixed-Ansatz Split-Quoten, ABSOLUT PRO ORDNER ────────────────────────────
# Nicht als globale Gesamtsumme parametrisiert: bei n=9 validen Ordnern waeren
# 64/1008/32 (alte n=16-Rechnung, 4/63/2 pro Ordner) nicht mehr ganzzahlig
# durch 9 teilbar. Stattdessen hier direkt die Pro-Ordner-Quote aendern, wenn
# sich die Anzahl valider Ordner aendert - keine Neurechnung.
N_SOURCE_PER_FOLDER = 10   # gelabelt
N_TARGET_PER_FOLDER = 120  # ungelabelt
N_VAL_PER_FOLDER    = 5    # gelabelt


def _extract_frame_nr(name: str) -> int:
    """Extrahiert das signed frame_nr aus einem Dateinamen/image_id.

    Parameters
    ----------
    name : str
        Dateiname oder image_id, enthält frame_nr als (ggf. negative) Zahl.

    Returns
    -------
    frame_nr : int

    Raises
    ------
    ValueError
        Wenn name keine Zahl enthält.
    """
    m = re.search(r"(-?\d+)", name)
    if m is None:
        raise ValueError(f"Kein frame_nr in {name!r} gefunden.")
    return int(m.group(1))


# ===========================================================================
# SPLIT-ENTRY (gemeinsame Zwischenrepraesentation beider Strategien)
# ===========================================================================

@dataclass
class SplitEntry:
    """Ein selektierter Frame mit Rollen-Zuordnung, vor materialize().

    Attributes
    ----------
    original_pfad : Path
        Pfad zur Original-.tif im Aufnahme-Ordner.
    kurz_id : str
        Kurz-ID der Aufnahme (aufnahmen_registry.csv) bzw. RECORDING_LETTERS-
        Buchstabe (Strategie 'transfer').
    rolle : str
        'source' | 'target' | 'val' | 'test'.
    frame_nr : int
        Signed frame_nr des Frames.
    seed : int
        frame_selection_seed, mit dem dieser Eintrag erzeugt wurde.
    strategie : str
        'transfer' | 'transfer_target_test' | 'mixed'.
    mask_source : Path or None
        Strategie 'transfer': Pfad zur bereits vorhandenen Maske (wird bei
        materialize() kopiert, nicht neu generiert).
    holland : HollandResult or None
        Strategie 'mixed': Holland-Ellipsendaten für die Frisch-Generierung
        der Maske bei materialize().
    """
    original_pfad: Path
    kurz_id:       str
    rolle:         str            # "source" | "target" | "val" | "test"
    frame_nr:      int
    seed:          int
    strategie:     str            # "transfer" | "mixed"
    mask_source:   Optional[Path] = None          # transfer: vorhandene Maske (Kopie)
    holland:       Optional[HollandResult] = None  # mixed: Ellipsendaten (Frisch-Generierung)

    @property
    def neuer_name(self) -> str:
        return f"{self.kurz_id}_frame_{self.frame_nr}.tif"


# ===========================================================================
# HOLLAND-DATEN LADEN (flache Konvention, OHNE Evaluation/Data-Abhaengigkeit)
# ===========================================================================

def _load_holland_data(frames_dir: Path, mat_path: Path) -> list[HollandResult]:
    """Lädt Holland-Ellipsendaten für alle validen Frames einer Aufnahme.

    mat_path kommt direkt aus paths.get_aufnahme() statt aus
    <frames_dir>/Evaluation/Data/ abgeleitet zu werden (DEPRECATED-Pfad,
    existiert nicht mehr für alle Aufnahmen). Importiert ausschließlich
    EvalParams.from_mat(), nie mat_loader.py direkt.

    Parameters
    ----------
    frames_dir : Path
        Aufnahme-Ordner (für das Frame-Alignment, siehe build_frame_alignment()).
    mat_path : Path
        Pfad zur Holland-.mat.

    Returns
    -------
    results : list of HollandResult
        Ein Eintrag pro validem (NaN/Inf-gefiltertem) Frame.
    """
    params = EvalParams.from_mat(mat_path)
    try:
        alignment = build_frame_alignment(params, frames_dir)
        valid = get_valid_frames(alignment)

        results = []
        for fnr, entry in valid.items():
            co, ci = entry["cage_outer"], entry["cage_inner"]
            results.append(HollandResult(
                filename=entry["tif_stem"],
                frame_nr=fnr,
                inner_ellipse=EllipseFit(
                    cx=ci["cx"] if ci is not None else 0.0,
                    cy=ci["cy"] if ci is not None else 0.0,
                    a=ci["a"] if ci is not None else 0.0,
                    b=ci["b"] if ci is not None else 0.0,
                    alpha=ci["alpha"] if ci is not None else 0.0,
                ),
                outer_ellipse=EllipseFit(
                    cx=co["cx"], cy=co["cy"], a=co["a"], b=co["b"], alpha=co["alpha"],
                ),
            ))
        return results
    finally:
        params.close()


def _filter_bad_frames(holland_data: list[HollandResult]) -> list[HollandResult]:
    """Filtert Bad Frames vor der Selektion.

    Behält nur flag=='OK', per mask_generator.generate_mask()/check_quality()
    (bestehende generische Funktion, MIN_RING_WIDTH_PX/MAX_CENTER_OFFSET_PX/
    leere Maske). Erhält die Reihenfolge von holland_data (Aufrufer sortiert
    nach frame_nr).

    Parameters
    ----------
    holland_data : list of HollandResult
        Zu prüfende Frames.

    Returns
    -------
    good : list of HollandResult
        Teilmenge mit flag=='OK', Reihenfolge erhalten.
    """
    good = []
    for h in holland_data:
        _, quality = generate_mask(DEFAULT_IMAGE_SHAPE, h)
        if quality.flag == "OK":
            good.append(h)
    return good


# ===========================================================================
# VIER-WEGE-SPLIT (Verallgemeinerung von select_target_split)
# ===========================================================================

def _select_four_way_split(
    n_total: int, n_source: int, n_target: int, n_val: int, seed: int,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Zerlegt n_total Positionen in vier disjunkte Gruppen (Source/Target/Val/Test).

    Eine Ordnung pro Ordner, Rollen als disjunkte Slices EINER Permutation.
    Nutzt exakt dieselbe RNG-Methode wie select_target_split() (choice-
    basiert: rng.choice(n_total, size=n_total, replace=False)) - nur auf
    vier statt drei Slices verallgemeinert. select_target_split() selbst
    kann das nicht liefern: es sortiert jede Gruppe vor der Rückgabe
    aufsteigend und zerstört damit die Permutationsordnung, die eine
    weitere Slice-Operation bräuchte. Keine dritte, abweichende RNG-Quelle -
    derselbe choice()-Aufruf, nur konsequent auf vier Rollen weitergeführt.

    Parameters
    ----------
    n_total : int
        Gesamtzahl der Positionen (guter Frames).
    n_source : int
        Anzahl Source-Positionen.
    n_target : int
        Anzahl Target-Positionen.
    n_val : int
        Anzahl Val-Positionen.
    seed : int
        RNG-Seed.

    Returns
    -------
    source_idx : list of int
    target_idx : list of int
    val_idx : list of int
    test_idx : list of int
        Vier disjunkte, aufsteigend sortierte Positionslisten (test_idx =
        alle restlichen Positionen).

    Raises
    ------
    ValueError
        Wenn Source+Target+Val > n_total.
    """
    n_test = n_total - n_source - n_target - n_val
    if n_test < 0:
        raise ValueError(
            f"Quoten zu gross fuer n_total={n_total}: "
            f"Source={n_source}+Target={n_target}+Val={n_val} > n_total"
        )

    rng = np.random.default_rng(seed)
    perm = rng.choice(n_total, size=n_total, replace=False)

    c1, c2, c3 = n_source, n_source + n_target, n_source + n_target + n_val
    source_idx = sorted(int(i) for i in perm[:c1])
    target_idx = sorted(int(i) for i in perm[c1:c2])
    val_idx    = sorted(int(i) for i in perm[c2:c3])
    test_idx   = sorted(int(i) for i in perm[c3:])
    return source_idx, target_idx, val_idx, test_idx


def assert_disjoint_roles(roles: dict[str, list[int]]) -> None:
    """Data-Leakage-Guard, analog zu assert_disjoint_train_val().

    Prüft paarweise Disjunktheit aller übergebenen Rollen. Durch
    _select_four_way_split() (disjunkte Slices EINER Permutation) bereits
    strukturell garantiert - explizite Absicherung gegen künftige
    Refactorings, die diese Invariante versehentlich brechen könnten.

    Parameters
    ----------
    roles : dict of str to list of int
        Rollenname -> Positionsliste (z.B. aus _select_four_way_split()).

    Raises
    ------
    AssertionError
        Wenn zwei Rollen sich überschneiden.
    """
    names = list(roles)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = set(roles[a]) & set(roles[b])
            assert not overlap, (
                f"Data Leakage: {a} und {b} ueberlappen in {len(overlap)} "
                f"Frame(s): {sorted(overlap)[:10]}{'...' if len(overlap) > 10 else ''}"
            )


# ===========================================================================
# STRATEGIE 1: TRANSFER (bit-identisch zur Yang-Reproduktion)
# ===========================================================================

def split_transfer(
    source_id: str,
    target_id: str,
    seed: int = DEFAULT_FRAME_SELECTION_SEED,
    n_source_frames: int = 60,
    target_train_count: int = 1000,
    n_target_val_frames: int = 30,
) -> list[SplitEntry]:
    """Transfer-Split: identische Parameter/Funktionen wie training_apmt.py.

    Bit-identisch zu den Yang-Reproduktions-Läufen, sofern metadata.csv/masks
    der Aufnahmen seither unverändert sind.

    Parameters
    ----------
    source_id : str
        Buchstabe aus RECORDING_LETTERS (A-G) für die Source-Aufnahme -
        identisch zur kurz_id aus aufnahmen_registry.csv, aber Auflösung
        hier bewusst über paths.get_aufnahme() statt RECORDINGS[...]['path']
        (BASE_TIF_DIR aktuell defekt) - identische TIF-Dateien, nur über den
        neuen Registry-Resolver aufgelöst.
    target_id : str
        Buchstabe aus RECORDING_LETTERS (A-G) für die Target-Aufnahme,
        Auflösung analog source_id.
    seed : int, optional
        frame_selection_seed (Default 42).
    n_source_frames : int, optional
        Anzahl Source-Frames (Default 60).
    target_train_count : int, optional
        Anzahl Target-Train-Frames (Default 1000).
    n_target_val_frames : int, optional
        Anzahl Target-Val-Frames (Default 30).

    Returns
    -------
    entries : list of SplitEntry
        Source-Frames (rolle='source') + Target-Frames (rolle='target'/
        'val'/'test').
    """
    from Yang_Algorithmus.pipeline.dataset import CageBearingDataset

    source_dir, _ = paths.get_aufnahme(source_id)
    target_dir, _ = paths.get_aufnahme(target_id)

    source_ds = CageBearingDataset(tif_dir=source_dir)
    source_idx = select_frames(len(source_ds), n_source_frames, seed)

    target_ds = CageBearingDataset(tif_dir=target_dir)
    target_train_idx, target_val_idx, target_test_idx = select_target_split(
        len(target_ds), target_train_count, n_target_val_frames, seed,
    )
    assert_disjoint_train_val(target_train_idx, target_val_idx)

    entries: list[SplitEntry] = []

    for i in source_idx:
        s = source_ds.samples[i]
        entries.append(SplitEntry(
            original_pfad=s['tif_path'], kurz_id=source_id, rolle='source',
            frame_nr=_extract_frame_nr(s['image_id']), seed=seed,
            strategie='transfer', mask_source=s['mask_path'],
        ))

    for rolle, idx_list in (
        ('target', target_train_idx), ('val', target_val_idx), ('test', target_test_idx),
    ):
        for i in idx_list:
            s = target_ds.samples[i]
            entries.append(SplitEntry(
                original_pfad=s['tif_path'], kurz_id=target_id, rolle=rolle,
                frame_nr=_extract_frame_nr(s['image_id']), seed=seed,
                strategie='transfer',
                mask_source=s['mask_path'] if rolle == 'val' else None,
            ))

    return entries


# ===========================================================================
# TARGET-TEST-MANIFEST (nur Test-Rolle, Pair-unabhängig)
# ===========================================================================

def compute_target_test_manifest(
    target_id: str,
    seed: int = DEFAULT_FRAME_SELECTION_SEED,
    train_count: int = 1000,
    val_count: int = 30,
) -> list[SplitEntry]:
    """Berechnet nur die Test-Rolle des Target-Splits.

    select_target_split() hängt ausschließlich von der Ziel-Aufnahme selbst
    (Frame-Anzahl + seed) ab, NICHT vom gepaarten Source - anders als
    split_transfer() braucht dieser Split daher keine Source/Target-Paar-
    Kopplung; ein Manifest pro TARGET-Aufnahme genügt für alle Source-
    Pairings (A_nach_B und C_nach_B hätten denselben Target-B-Testsplit).

    Nutzt CageBearingDataset (bestehende Masken/metadata.csv) - identisch
    zur Frame-Zählung, die build_target_val_loader() beim eigentlichen
    Training verwendet.

    Parameters
    ----------
    target_id : str
        Buchstabe aus RECORDING_LETTERS (A-G) für die Target-Aufnahme.
    seed : int, optional
        frame_selection_seed (Default 42).
    train_count : int, optional
        Anzahl Target-Train-Frames, wie im Training verwendet (Default 1000).
    val_count : int, optional
        Anzahl Target-Val-Frames, wie im Training verwendet (Default 30).

    Returns
    -------
    entries : list of SplitEntry
        Nur Test-Rollen-Frames (rolle='test').
    """
    from Yang_Algorithmus.pipeline.dataset import CageBearingDataset

    target_dir, _ = paths.get_aufnahme(target_id)
    target_ds = CageBearingDataset(tif_dir=target_dir, image_size=512, augment=False)
    _, _, test_idx = select_target_split(len(target_ds), train_count, val_count, seed)

    entries = []
    for i in test_idx:
        s = target_ds.samples[i]
        entries.append(SplitEntry(
            original_pfad=s['tif_path'], kurz_id=target_id, rolle='test',
            frame_nr=_extract_frame_nr(s['image_id']), seed=seed,
            strategie='transfer_target_test',
        ))
    return entries


def _manifest_row(e: SplitEntry) -> dict:
    """Wandelt einen SplitEntry in eine Manifest-CSV-Zeile (dict) um."""
    return {
        'original_pfad': str(e.original_pfad),
        'kurz_id':       e.kurz_id,
        'rolle':         e.rolle,
        'neuer_name':    e.neuer_name,
        'seed':          e.seed,
        'strategie':     e.strategie,
    }


def write_manifest(entries: list[SplitEntry], out_path: Path) -> Path:
    """Schreibt nur die Manifest-CSV (keine Bildkopien).

    Für Konsumenten, die ausschließlich die Rollen-/frame_nr-Zuordnung
    brauchen, nicht die Bilddateien selbst (z.B. target_test_manifest.csv
    für mittelpunkt_csv.py/analyze_inference_ellipsefit.py).

    Parameters
    ----------
    entries : list of SplitEntry
        Zu schreibende Einträge.
    out_path : Path
        Zielpfad der CSV.

    Returns
    -------
    out_path : Path
        Derselbe Pfad wie das Argument (zur Verkettung).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'original_pfad', 'kurz_id', 'rolle', 'neuer_name', 'seed', 'strategie',
        ])
        writer.writeheader()
        writer.writerows(_manifest_row(e) for e in entries)
    return out_path


# ===========================================================================
# STRATEGIE 2: MIXED (pro validem Ordner)
# ===========================================================================

def split_mixed(
    seed: int = DEFAULT_FRAME_SELECTION_SEED,
    n_source_per_folder: int = N_SOURCE_PER_FOLDER,
    n_target_per_folder: int = N_TARGET_PER_FOLDER,
    n_val_per_folder: int = N_VAL_PER_FOLDER,
) -> list[SplitEntry]:
    """Mixed-Split: pro validem Aufnahme-Ordner dieselben vier Rollen.

    Für jeden Ordner mit aufnahmen_registry.csv-Eintrag valide==True werden
    Source/Target/Val/Test aus einer Permutation gezogen
    (_select_four_way_split()). Quoten sind PRO ORDNER absolut (siehe
    Modul-Konstanten oben) - Gesamtsumme = n_valid_folders * Quote.

    Hartes Gate: bricht ab, wenn die Registry fehlt oder kein Ordner
    valide==True ist.

    Parameters
    ----------
    seed : int, optional
        frame_selection_seed (Default 42).
    n_source_per_folder : int, optional
        Source-Frames pro Ordner (Default N_SOURCE_PER_FOLDER).
    n_target_per_folder : int, optional
        Target-Frames pro Ordner (Default N_TARGET_PER_FOLDER).
    n_val_per_folder : int, optional
        Val-Frames pro Ordner (Default N_VAL_PER_FOLDER).

    Returns
    -------
    entries : list of SplitEntry
        Alle Frames aller validen Ordner, über alle vier Rollen.

    Raises
    ------
    RuntimeError
        Wenn kein Ordner valide==True ist.
    ValueError
        Wenn ein Ordner nach Bad-Frame-Filterung weniger gute Frames hat als
        für die Quoten benötigt.
    """
    registry = paths.load_aufnahmen_registry()
    valid_rows = [r for r in registry.values() if r['valide'] == 'True']

    if not valid_rows:
        raise RuntimeError(
            "Kein valider Aufnahme-Ordner in aufnahmen_registry.csv "
            "(valide==True). Zuerst validate_mat.py ausfuehren."
        )

    entries: list[SplitEntry] = []

    for row in valid_rows:
        kurz_id = row['kurz_id']
        frames_dir, mat_path = paths.get_aufnahme(kurz_id)

        holland_data = _load_holland_data(frames_dir, mat_path)
        holland_data.sort(key=lambda h: h.frame_nr)
        good = _filter_bad_frames(holland_data)

        n_total  = len(good)
        n_needed = n_source_per_folder + n_target_per_folder + n_val_per_folder
        if n_total < n_needed:
            raise ValueError(
                f"{kurz_id} ({row['original_ordner']}): nur {n_total} gute Frames "
                f"nach Bad-Frame-Filterung, benoetigt {n_needed} "
                f"(Source={n_source_per_folder}+Target={n_target_per_folder}"
                f"+Val={n_val_per_folder})."
            )

        source_pos, target_pos, val_pos, test_pos = _select_four_way_split(
            n_total, n_source_per_folder, n_target_per_folder, n_val_per_folder, seed,
        )
        assert_disjoint_roles({
            'source': source_pos, 'target': target_pos,
            'val': val_pos, 'test': test_pos,
        })

        for rolle, positions in (
            ('source', source_pos), ('target', target_pos),
            ('val', val_pos), ('test', test_pos),
        ):
            for pos in positions:
                h = good[pos]
                entries.append(SplitEntry(
                    original_pfad=frames_dir / f"{h.filename}.tif",
                    kurz_id=kurz_id, rolle=rolle, frame_nr=h.frame_nr,
                    seed=seed, strategie='mixed',
                    holland=h if rolle in ('source', 'val') else None,
                ))

    return entries


# ===========================================================================
# MATERIALISIERUNG (gemeinsam fuer beide Strategien)
# ===========================================================================

def materialize(entries: list[SplitEntry], out_dir: Path) -> Path:
    """Kopiert Frames (+ Masken für Source/Val) mit Herkunfts-Prefix.

    Kopiert nach out_dir/{source,target,val}/{kurz_id}_frame_{nr}.tif. Für
    Source/Val wird zusätzlich eine Maske kopiert (mask_source, Strategie
    'transfer') oder aus den Holland-Ellipsen frisch generiert (holland,
    Strategie 'mixed'). Test-Rollen werden NICHT kopiert (split_mixed()
    liefert typischerweise tausende Test-Frames pro Ordner) - nur als
    Manifest-Referenz auf original_pfad gespeichert.

    Parameters
    ----------
    entries : list of SplitEntry
        Zu materialisierende Einträge (aus split_transfer() oder
        split_mixed()).
    out_dir : Path
        Zielordner.

    Returns
    -------
    manifest_path : Path
        Pfad zu out_dir/split_manifest.csv (original_pfad, kurz_id, rolle,
        neuer_name, seed, strategie).

    Raises
    ------
    ValueError
        Wenn ein Source/Val-Eintrag weder mask_source noch holland gesetzt
        hat.
    """
    out_dir = Path(out_dir)
    for rolle in ('source', 'target', 'val'):
        (out_dir / rolle).mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for e in entries:
        manifest_rows.append(_manifest_row(e))

        if e.rolle == 'test':
            continue  # Manifest-Referenz, kein Kopieren

        dst_tif = out_dir / e.rolle / e.neuer_name
        shutil.copyfile(e.original_pfad, dst_tif)

        if e.rolle in ('source', 'val'):
            mask_name = e.neuer_name[:-4] + '_mask.png'
            dst_mask  = out_dir / e.rolle / mask_name
            if e.mask_source is not None:
                shutil.copyfile(e.mask_source, dst_mask)
            elif e.holland is not None:
                mask, _ = generate_mask(DEFAULT_IMAGE_SHAPE, e.holland)
                cv2.imwrite(str(dst_mask), mask)
            else:
                raise ValueError(
                    f"{e.neuer_name}: weder mask_source noch holland gesetzt - "
                    f"kann keine Maske materialisieren (rolle={e.rolle})."
                )

    manifest_path = out_dir / 'split_manifest.csv'
    with open(manifest_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'original_pfad', 'kurz_id', 'rolle', 'neuer_name', 'seed', 'strategie',
        ])
        writer.writeheader()
        writer.writerows(manifest_rows)

    return manifest_path
