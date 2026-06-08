"""
mask_generator.py – Geometrische Käfig-Ringmasken
=========================================================================

Methodische Entscheidung:
    Holland ist der validierte Benchmark (Ground Truth). Die Maske wird
    rein geometrisch aus den gefitteten Kreisparametern (Innenkante +
    Außenkante) erzeugt.

─────────────────────────────────────────────────────────────────────────
ABLAUF
─────────────────────────────────────────────────────────────────────────

Schritt 1 – .mat Datei auswählen
    evalParam.mat wird geöffnet.

Schritt 2 – Ergebnis-CSV auswählen
    CSV mit Bildnamen (Spalte 'filename') aus dem Yang-Algorithmus.
    Dient ausschließlich zur Zuordnung Bildname ↔ Frame-Index.

Schritt 3 – TIF-Bildverzeichnis auswählen
    Dient zur Ableitung des Ausgabepfads (MASK_DIR / <tif-ordner-name>/)
    und optional für Debug-Overlays.

Schritt 4 – Parameter laden und zusammenführen (intern)
    mat_loader lädt cageZhouInner und cageZhouOuter aus der .mat.
    Bildnamen aus der CSV werden den Frames zugeordnet.

Schritt 5 – Masken erzeugen
    Alle Bilder werden maskiert (kein Subset).
    Pro Bild: binäre Ringmaske (uint8, {0, 255}).
        Ring = (Pixel ≤ r_outer) AND (Pixel > r_inner)

Schritt 6 – metadata.csv + Debug-Overlays
    Eine einzige CSV mit allen Spalten für dataset.py und Qualitätsbericht.

─────────────────────────────────────────────────────────────────────────
AUSGABE  (MASK_DIR / <tif-ordner-name> /)
─────────────────────────────────────────────────────────────────────────

    MASK_DIR/<aufnahme>/
    ├── masks/
    │   ├── <image_id>_mask.png     ← binäre Ringmaske {0, 255}
    │   └── ...
    ├── debug/                      ← nur wenn Debug-Overlays aktiv
    │   └── ...
    └── metadata.csv                ← eine CSV für alles

metadata.csv – Spalten:
    image_id        Bildname ohne Extension
    cx_inner        Mittelpunkt Innenkante x [px]
    cy_inner        Mittelpunkt Innenkante y [px]
    r_inner         Radius Innenkante [px]
    cx_outer        Mittelpunkt Außenkante x [px]
    cy_outer        Mittelpunkt Außenkante y [px]
    r_outer         Radius Außenkante [px]
    flag            OK | CHECK
    problem         Leer, oder kommaseparierte Codes:
                    1 = Ringbreite < MIN_RING_WIDTH_PX
                    2 = Mittelpunkt-Offset > MAX_CENTER_OFFSET_PX
                    3 = Leere Maske

─────────────────────────────────────────────────────────────────────────
ABHÄNGIGKEIT
─────────────────────────────────────────────────────────────────────────

    paths.py muss MASK_DIR definieren:
        from pathlib import Path
        MASK_DIR = Path("/Users/.../almahalli_thesis/data/Yang_Algorithmus")

─────────────────────────────────────────────────────────────────────────
VERWENDUNG
─────────────────────────────────────────────────────────────────────────

    Interaktiv (GUI):
        python mask_generator.py

    Programmatisch:
        from mask_generator import load_from_mat, process_batch
        data = load_from_mat("evalParam.mat", "ergebnis.csv")
        process_batch(data, tif_dir=Path("/pfad/zur/aufnahme"))
"""
import csv
import sys
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
from dataclasses import dataclass,field
import numpy as np
import re
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mat_loader.eval_params import EvalParams
from paths import MASK_DIR

# ===========================================================================
# KONFIGURATION
# ===========================================================================

# Qualitätsprüfung: Schwellwerte
MAX_CENTER_OFFSET_PX = 10.0   # maximaler Mittelpunkt-Offset Innen/Außen [px]
MIN_RING_WIDTH_PX    = 5.0    # minimale Ringbreite [px]

# Standardgröße der Bilder
DEFAULT_IMAGE_SHAPE  = (1024, 1024)

# Ausgabe-Unterordner (relativ zum gewählten Ausgabeordner)
MASKS_SUBDIR = "masks"
DEBUG_SUBDIR = "debug"
METADATA_FILENAME    = "metadata.csv"

# ===========================================================================
# DATENSTRUKTUREN
# ===========================================================================

@dataclass
class CircleFit:
    """Kreisfit-Ergebnis (ein Kreis) von Hollands Newton-Verfahren.
    Wird zu EllipseFit erweitert, sobald Christiane Ellipsenparameter liefert.
    """
    cx: float   # Mittelpunkt x [Pixel]
    cy: float   # Mittelpunkt y [Pixel]
    r:  float   # Radius [Pixel]


@dataclass
class HollandResult:
    """Vollständige Holland-Auswertung für ein einzelnes Bild."""
    image_id:     str
    inner_circle: CircleFit          # Innenkante Käfig
    outer_circle: CircleFit          # Außenkante Käfig

@dataclass
class MaskQuality:
    """Qualitätsmetriken für eine erzeugte Maske."""
    image_id:         str
    flag:             str    # 'OK' | 'CHECK'
    ring_width_px:    float  # r_outer - r_inner [Pixel]
    center_offset_px: float  # Abstand Innen-/Außenkreis-Mittelpunkte [Pixel]
    cage_area_px:     int    # Anzahl Käfig-Pixel
    mask_coverage:    float  # Käfig-Pixel / Gesamt-Pixel [%]
    problems: list[int] = field(default_factory=list)
    # Problem-Codes: 1=Ringbreite, 2=Offset, 3=Leer


# ===========================================================================
# DATEN LADEN – aus .mat (Hauptweg) oder CSV (Fallback)
# ===========================================================================

def _sort_key(filename: str) -> int:
    """Vorzeichenbehafteter Frame-Index aus Dateiname: 'Y Camera-001500.tif' → -1500."""
    m = re.search(r'(-?\d+)', filename)
    return int(m.group(1)) if m else 0

def load_from_mat(mat_path: str, csv_path: str) -> list[HollandResult]:
    """
    Lädt Holland-Parameter direkt aus evalParam.mat und ordnet Bildnamen zu.

    Eingang
    -------
    mat_path : str  – Pfad zur evalParam.mat
    csv_path : str  – Pfad zur Ergebnis-CSV (muss Spalte 'filename' enthalten)

    Ausgang
    -------
    list[HollandResult]
        Eine HollandResult-Instanz pro Frame/Bild.
    """

    params = EvalParams.from_mat(mat_path)
    n_mat = params.n_frames

    # CSV laden und sortieren
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    filenames = sorted(
        [r['filename'].strip() for r in rows],
        key=_sort_key,
    )
    n_csv = len(filenames)

    #check wieviel Bilder haben die mat und csv Dateien

    n = min(n_mat, n_csv)
    if n_mat != n_csv:
        print(f"  ⚠  Längen: mat={n_mat}, csv={n_csv} → min={n}")

    results = []

    # -- HollandResult-Liste bauen --

    for i in range(n):
        # TODO Task 3: CircleFit → EllipseFit; generate_ring_mask → cv2.ellipse(cage_outer/inner)
        results.append(HollandResult(
            image_id=filenames[i],
            inner_circle=CircleFit(
                cx=float(params.cage_inner.x_center[i]) if params.cage_inner is not None else 0.0,
                cy=float(params.cage_inner.y_center[i]) if params.cage_inner is not None else 0.0,
                r=float((params.cage_inner.a[i] + params.cage_inner.b[i]) / 2) if params.cage_inner is not None else 0.0,
            ),
            outer_circle=CircleFit(
                cx=float(params.cage_outer.x_center[i]),
                cy=float(params.cage_outer.y_center[i]),
                r=float((params.cage_outer.a[i] + params.cage_outer.b[i]) / 2),
            ),
        ))

    params.close()

    return results


# ===========================================================================
# CSV-AUSGABE
# ===========================================================================

def _write_metadata_csv(
        holland_data: list[HollandResult],
        quality_reports: list[MaskQuality],
        path: Path,
):
    """
    Schreibt metadata.csv mit allen Spalten für dataset.py
    und dem Qualitätsbericht.

    Spalten:
        image_id, cx_inner, cy_inner, r_inner,
        cx_outer, cy_outer, r_outer,
        flag, problem

    dataset.py liest: image_id, cx_inner, cy_inner, r_inner,
                                cx_outer, cy_outer, r_outer
    und filtert nach flag == 'OK'.
    """
    # Holland-Daten als Dict für schnellen Zugriff
    holland_by_id = {h.image_id: h for h in holland_data}

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image_id",
            "cx_inner", "cy_inner", "r_inner",
            "cx_outer", "cy_outer", "r_outer",
            "flag", "problem",
        ])
        for q in quality_reports:
            h = holland_by_id[q.image_id]
            problem_str = ",".join(str(p) for p in q.problems)
            writer.writerow([
                q.image_id,
                f"{h.inner_circle.cx:.4f}",
                f"{h.inner_circle.cy:.4f}",
                f"{h.inner_circle.r:.4f}",
                f"{h.outer_circle.cx:.4f}",
                f"{h.outer_circle.cy:.4f}",
                f"{h.outer_circle.r:.4f}",
                q.flag,
                problem_str,
            ])
    print(f"  Metadata CSV:  {path}")


# ===========================================================================
# MASKENERZEUGUNG
# ===========================================================================

def generate_ring_mask(
    shape: tuple,
    inner: CircleFit,
    outer: CircleFit,
) -> np.ndarray:
    """
    Erzeugt eine binäre Ringmaske aus zwei Kreisfits.

    Eingang
    -------
    shape : tuple (H, W)  – Bildgröße
    inner : CircleFit     – Innenkante des Käfigs
    outer : CircleFit     – Außenkante des Käfigs

    Ausgang
    -------
    np.ndarray, dtype=uint8, shape=(H, W), Werte {0, 255}
    """

    H, W = shape[:2]
    Y, X = np.ogrid[:H, :W]

    dist_outer   = np.sqrt((X - outer.cx) ** 2 + (Y - outer.cy) ** 2)
    dist_inner   = np.sqrt((X - inner.cx) ** 2 + (Y - inner.cy) ** 2)
    inside_outer = dist_outer <= outer.r
    inside_inner = dist_inner <= inner.r

    return (inside_outer & ~inside_inner).astype(np.uint8) * 255


def generate_mask(
    shape: tuple,
    holland: HollandResult,
) -> tuple[np.ndarray, MaskQuality]:
    """
    Erzeugt Käfig-Ringmaske und Qualitätsbericht für ein einzelnes Bild.

    Eingang
    -------
    shape   : tuple (H, W)   – Bildgröße, typisch (1024, 1024)
    holland : HollandResult  – Holland-Parameter für dieses Bild

    Ausgang
    -------
    mask    : np.ndarray (H, W, uint8) – Ringmaske {0, 255}
    quality : MaskQuality              – Qualitätsbericht
    """
    mask = generate_ring_mask(shape, holland.inner_circle, holland.outer_circle)
    quality = check_quality(mask, holland)
    return mask, quality

# ===========================================================================
# QUALITÄTSPRÜFUNG
# ===========================================================================

def check_quality(
    mask: np.ndarray,
    holland: HollandResult,
) -> MaskQuality:
    """
    Prüft geometrische Konsistenz der erzeugten Maske.

    Checks: wie check
        - Ringbreite (r_outer - r_inner) > MIN_RING_WIDTH_PX, es ist eher geometrisches Problem.
         Die Ringbreite sollte idealerweise gleich wie die breite des Käfigs in Realität.
          Man kann aus den Lagerinformationen die Breite mit Umrechnungsfaktoren in pixel umgerechnet und eine Toleranz geben
        - Mittelpunkt-Offset < MAX_CENTER_OFFSET_PX, wie stabil das Bild von Holland ausgewertet ist
        - Maske nicht leer (cage_area > 0)

    Eingang
    -------
    mask    : np.ndarray (H, W, uint8)  – erzeugte Ringmaske
    holland : HollandResult             – zugehörige Holland-Parameter

    Ausgang
    -------
    MaskQuality mit Flag 'OK' oder 'CHECK'
    """

    ring_width = holland.outer_circle.r - holland.inner_circle.r

    dx = holland.outer_circle.cx - holland.inner_circle.cx
    dy = holland.outer_circle.cy - holland.inner_circle.cy
    center_offset = np.sqrt(dx ** 2 + dy ** 2)

    cage_area   = int(np.sum(mask > 0))
    total_px    = mask.shape[0] * mask.shape[1]
    coverage    = 100.0 * cage_area / total_px

    problems = []
    if ring_width < MIN_RING_WIDTH_PX:
        problems.append(1)
    if center_offset > MAX_CENTER_OFFSET_PX:
        problems.append(2)
    if cage_area == 0:
        problems.append(3)

    return MaskQuality(
        image_id=holland.image_id,
        flag="OK" if not problems else "CHECK",
        ring_width_px=ring_width,
        center_offset_px=center_offset,
        cage_area_px=cage_area,
        mask_coverage=coverage,
        problems=problems
    )

# ===========================================================================
# BATCH-VERARBEITUNG
# ===========================================================================

def process_batch(
        holland_data: list[HollandResult],
        tif_dir: Path,
        image_shape: tuple = DEFAULT_IMAGE_SHAPE,
        save_debug_overlays: bool = False,
) -> list[MaskQuality]:
    """
    Batch: alle Bilder maskieren → masks/ + metadata.csv.

    Ausgabepfad wird automatisch aus tif_dir.name abgeleitet:
        MASK_DIR / tif_dir.name /

    Eingang
    -------
    holland_data        : list[HollandResult]
    tif_dir             : Path – TIF-Bildverzeichnis (Eingabe)
    image_shape         : (H, W), Standard (1024, 1024)
    save_debug_overlays : Debug-Bilder erzeugen?

    Ausgang
    -------
    list[MaskQuality]
    """
    # Ausgabepfad automatisch aus TIF-Ordnername
    output_dir = MASK_DIR / tif_dir.name
    mask_dir = output_dir / MASKS_SUBDIR
    mask_dir.mkdir(parents=True, exist_ok=True)

    debug_dir = None
    if save_debug_overlays:
        debug_dir = output_dir / DEBUG_SUBDIR
        debug_dir.mkdir(exist_ok=True)

    print(f"\n  Aufnahme:  {tif_dir.name}")
    print(f"  Ausgabe:   {output_dir}")
    print(f"\nMasken erzeugen ({len(holland_data)} Bilder)...")

    quality_reports = []
    stats = {"OK": 0, "CHECK": 0}

    for holland in holland_data:
        mask, quality = generate_mask(image_shape, holland)
        quality_reports.append(quality)
        stats[quality.flag] += 1

        cv2.imwrite(str(mask_dir / f"{holland.image_id}_mask.png"), mask)

        if debug_dir:
            _try_save_debug(tif_dir, holland, mask, quality, debug_dir)

        icon = "✓" if quality.flag == "OK" else "?"
        problem_str = f"Problem {','.join(str(p) for p in quality.problems)}" if quality.problems else ""
        print(
            f"  {icon} {holland.image_id:30s} | "
            f"Ring={quality.ring_width_px:.1f}px | "
            f"Offset={quality.center_offset_px:.2f}px | "
            f"{quality.flag:5s} {problem_str}"
        )

    _write_metadata_csv(holland_data, quality_reports, output_dir / METADATA_FILENAME)

    n = len(quality_reports)
    print(f"\n{'─' * 55}")
    print(f"  Gesamt:  {n} Masken")
    print(f"  ✓ OK:    {stats['OK']:4d}  ({100 * stats['OK'] / max(n, 1):.1f}%)")
    print(f"  ? CHECK: {stats['CHECK']:4d}  ({100 * stats['CHECK'] / max(n, 1):.1f}%)")
    print(f"  Masken:  {mask_dir}")
    print(f"{'─' * 55}")

    return quality_reports


# ===========================================================================
# DEBUG-OVERLAY
# ===========================================================================

def _try_save_debug(
        tif_dir: Path,
        holland: HollandResult,
        mask: np.ndarray,
        quality: MaskQuality,
        debug_dir: Path,
):
    """Dreispaltiges Debug-Overlay. Robust bei fehlenden Bildern."""
    img = None
    for ext in [".tif", ".tiff", ".png", ".bmp", ".jpg"]:
        p = tif_dir / f"{holland.image_id}{ext}"
        if p.exists():
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            break
    if img is None:
        return

    problem_str = f"Problem {','.join(str(p) for p in quality.problems)}" if quality.problems else ""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"{holland.image_id} | {quality.flag} {problem_str} | "
        f"Ring={quality.ring_width_px:.1f}px",
        fontsize=11,
    )

    axes[0].imshow(img, cmap="gray")
    for circ, color, label in [
        (holland.inner_circle, "cyan", "Innen"),
        (holland.outer_circle, "yellow", "Außen"),
    ]:
        axes[0].add_patch(plt.Circle(
            (circ.cx, circ.cy), circ.r,
            fill=False, color=color, lw=1.5, label=label,
        ))
    cx = (holland.inner_circle.cx + holland.outer_circle.cx) / 2
    cy = (holland.inner_circle.cy + holland.outer_circle.cy) / 2
    axes[0].plot(cx, cy, "r+", ms=12, mew=2)
    axes[0].legend(fontsize=7, loc="upper right")
    axes[0].set_title("Rohbild + Kreisfit")
    axes[0].axis("off")

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Ringmaske")
    axes[1].axis("off")

    overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    green = np.zeros_like(overlay)
    green[mask > 0] = [0, 180, 0]
    blended = cv2.addWeighted(overlay, 0.65, green, 0.35, 0)
    axes[2].imshow(blended)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(debug_dir / f"{holland.image_id}_debug.png", dpi=100, bbox_inches="tight")
    plt.close()


# ===========================================================================
# GUI
# ===========================================================================

def main():
    root = tk.Tk()
    root.withdraw()

    # Schritt 1: .mat auswählen
    mat_path = filedialog.askopenfilename(
        title="Holland evalParam.mat auswählen",
        filetypes=[("MATLAB Dateien", "*.mat"), ("Alle Dateien", "*.*")],
    )
    if not mat_path:
        return

    # Schritt 2: Ergebnis-CSV auswählen
    csv_path = filedialog.askopenfilename(
        title="Ergebnis-CSV auswählen",
        filetypes=[("CSV Dateien", "*.csv"), ("Alle Dateien", "*.*")],
    )
    if not csv_path:
        return

    # Schritt 3: TIF-Bildverzeichnis auswählen
    # → Ausgabepfad wird daraus abgeleitet: MASK_DIR / <tif-ordner-name>
    tif_dir_str = filedialog.askdirectory(title="TIF-Bildverzeichnis auswählen")
    if not tif_dir_str:
        return
    tif_dir = Path(tif_dir_str)

    # Ausgabepfad anzeigen zur Bestätigung
    output_dir = MASK_DIR / tif_dir.name
    confirm = messagebox.askyesno(
        "Ausgabepfad bestätigen",
        f"Masken werden gespeichert in:\n\n{output_dir}\n\nFortfahren?",
    )
    if not confirm:
        return

    try:
        holland_data = load_from_mat(mat_path, csv_path)

        debug = messagebox.askyesno(
            "Debug-Overlays",
            "Debug-Overlays erzeugen?\n\n"
            "Benötigt die TIF-Bilder und ist langsamer.",
        )

        process_batch(
            holland_data,
            tif_dir=tif_dir,
            save_debug_overlays=debug,
        )

        messagebox.showinfo(
            "Fertig",
            f"{len(holland_data)} Masken erzeugt.\n\n{output_dir}",
        )

    except Exception as e:
        messagebox.showerror("Fehler", str(e))
        raise


if __name__ == "__main__":
    main()

