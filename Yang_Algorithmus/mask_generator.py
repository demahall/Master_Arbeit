"""
mask_generator.py – Geometrische Käfig-Ringmasken
=========================================================================

Methodische Entscheidung:
    Holland ist der validierte Benchmark (Ground Truth). Die Maske wird
    rein geometrisch aus den gefitteten Ellipsenparametern (Innenkante +
    Außenkante, Zhou-Operator) erzeugt.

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
        Außenellipse weiß gefüllt, Innenellipse schwarz ausgestanzt.

Schritt 6 – metadata.csv + Debug-Overlays
    Eine einzige CSV mit allen Spalten für dataset.py und Qualitätsbericht.

─────────────────────────────────────────────────────────────────────────
AUSGABE  (MASK_DIR / <tif-ordner-name> /)
─────────────────────────────────────────────────────────────────────────

    MASK_DIR/<aufnahme>/
    ├── masks/
    │   ├── <filename>_mask.png     ← binäre Ringmaske {0, 255}
    │   └── ...
    ├── debug/                      ← nur wenn Debug-Overlays aktiv
    │   └── ...
    └── metadata.csv                ← eine CSV für alles

metadata.csv – Spalten:
    filename        Bildname ohne Extension
    frame_nr        vorzeichenbehafteter Frame-Index (Join-Key)
    cx_inner        Ellipsen-Mittelpunkt Innenkante x [px]
    cy_inner        Ellipsen-Mittelpunkt Innenkante y [px]
    a_inner         große Halbachse Innenkante [px]
    b_inner         kleine Halbachse Innenkante [px]
    alpha_inner     Rotationswinkel Innenkante [rad]
    cx_outer        Ellipsen-Mittelpunkt Außenkante x [px]
    cy_outer        Ellipsen-Mittelpunkt Außenkante y [px]
    a_outer         große Halbachse Außenkante [px]
    b_outer         kleine Halbachse Außenkante [px]
    alpha_outer     Rotationswinkel Außenkante [rad]
    flag            OK | CHECK
    problem         Leer, oder kommaseparierte Codes:
                    1 = min(a_outer-a_inner, b_outer-b_inner) < MIN_RING_WIDTH_PX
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
from dataclasses import dataclass, field
import numpy as np
import re
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.patches
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mat_loader.eval_params import EvalParams
from paths import MASK_DIR

# ===========================================================================
# KONFIGURATION
# ===========================================================================

MAX_CENTER_OFFSET_PX = 10.0   # maximaler Mittelpunkt-Offset Innen/Außen [px]
MIN_RING_WIDTH_PX    = 5.0    # minimale Ringbreite [px]

DEFAULT_IMAGE_SHAPE  = (1024, 1024)

MASKS_SUBDIR      = "masks"
DEBUG_SUBDIR      = "debug"
METADATA_FILENAME = "metadata.csv"


# ===========================================================================
# DATENSTRUKTUREN
# ===========================================================================

@dataclass
class EllipseFit:
    """Ellipsenfit-Ergebnis (eine Ellipse) aus Hollands Zhou-Operator."""
    cx:    float   # Mittelpunkt x [px]
    cy:    float   # Mittelpunkt y [px]
    a:     float   # große Halbachse [px]
    b:     float   # kleine Halbachse [px]
    alpha: float   # Rotationswinkel [rad]


@dataclass
class HollandResult:
    """Vollständige Holland-Auswertung für ein einzelnes Bild."""
    filename:      str
    frame_nr:      int
    inner_ellipse: EllipseFit
    outer_ellipse: EllipseFit


@dataclass
class MaskQuality:
    """Qualitätsmetriken für eine erzeugte Maske."""
    filename:          str
    flag:              str    # 'OK' | 'CHECK'
    min_ring_width_px: float  # min(a_outer-a_inner, b_outer-b_inner) [px]
    center_offset_px:  float  # Abstand Innen-/Außenellipsen-Mittelpunkte [px]
    cage_area_px:      int    # Anzahl Käfig-Pixel
    mask_coverage:     float  # Käfig-Pixel / Gesamt-Pixel [%]
    problems: list[int] = field(default_factory=list)
    # Problem-Codes: 1=Ringbreite, 2=Offset, 3=Leer


# ===========================================================================
# DATEN LADEN – aus .mat (Hauptweg)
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

    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    filenames = sorted(
        [r['filename'].strip() for r in rows],
        key=_sort_key,
    )
    n_csv = len(filenames)

    n = min(n_mat, n_csv)
    if n_mat != n_csv:
        print(f"  ⚠  Längen: mat={n_mat}, csv={n_csv} → min={n}")

    results = []
    for i in range(n):
        fn = filenames[i]
        results.append(HollandResult(
            filename=fn,
            frame_nr=_sort_key(fn),
            inner_ellipse=EllipseFit(
                cx=float(params.cage_inner.x_center[i]) if params.cage_inner is not None else 0.0,
                cy=float(params.cage_inner.y_center[i]) if params.cage_inner is not None else 0.0,
                a=float(params.cage_inner.a[i])         if params.cage_inner is not None else 0.0,
                b=float(params.cage_inner.b[i])         if params.cage_inner is not None else 0.0,
                alpha=float(params.cage_inner.alpha[i]) if params.cage_inner is not None else 0.0,
            ),
            outer_ellipse=EllipseFit(
                cx=float(params.cage_outer.x_center[i]),
                cy=float(params.cage_outer.y_center[i]),
                a=float(params.cage_outer.a[i]),
                b=float(params.cage_outer.b[i]),
                alpha=float(params.cage_outer.alpha[i]),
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
    Schreibt metadata.csv.

    Spalten:
        filename, frame_nr,
        cx_inner, cy_inner, a_inner, b_inner, alpha_inner,
        cx_outer, cy_outer, a_outer, b_outer, alpha_outer,
        flag, problem

    dataset.py liest: filename, cx_inner, cy_inner, cx_outer, cy_outer, flag.
    alpha_* wird in rad gespeichert (Konsistenz mit eval_params).
    """
    holland_by_fn = {h.filename: h for h in holland_data}

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename", "frame_nr",
            "cx_inner", "cy_inner", "a_inner", "b_inner", "alpha_inner",
            "cx_outer", "cy_outer", "a_outer", "b_outer", "alpha_outer",
            "flag", "problem",
        ])
        for q in quality_reports:
            h = holland_by_fn[q.filename]
            problem_str = ",".join(str(p) for p in q.problems)
            writer.writerow([
                q.filename,
                h.frame_nr,
                f"{h.inner_ellipse.cx:.4f}",
                f"{h.inner_ellipse.cy:.4f}",
                f"{h.inner_ellipse.a:.4f}",
                f"{h.inner_ellipse.b:.4f}",
                f"{h.inner_ellipse.alpha:.6f}",
                f"{h.outer_ellipse.cx:.4f}",
                f"{h.outer_ellipse.cy:.4f}",
                f"{h.outer_ellipse.a:.4f}",
                f"{h.outer_ellipse.b:.4f}",
                f"{h.outer_ellipse.alpha:.6f}",
                q.flag,
                problem_str,
            ])
    print(f"  Metadata CSV:  {path}")


# ===========================================================================
# MASKENERZEUGUNG
# ===========================================================================

def generate_ring_mask(
    shape: tuple,
    inner: EllipseFit,
    outer: EllipseFit,
) -> np.ndarray:
    """
    Erzeugt eine binäre Ringmaske aus zwei Ellipsenfits.

    Eingang
    -------
    shape : tuple (H, W)   – Bildgröße
    inner : EllipseFit     – Innenkante des Käfigs
    outer : EllipseFit     – Außenkante des Käfigs

    Ausgang
    -------
    np.ndarray, dtype=uint8, shape=(H, W), Werte {0, 255}
    Außenellipse weiß (255) gefüllt, Innenellipse schwarz (0) ausgestanzt.
    """
    H, W = shape[:2]
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.ellipse(
        mask,
        (int(round(outer.cx)), int(round(outer.cy))),
        (int(round(outer.a)),  int(round(outer.b))),
        np.degrees(outer.alpha), 0, 360, 255, -1,
    )
    cv2.ellipse(
        mask,
        (int(round(inner.cx)), int(round(inner.cy))),
        (int(round(inner.a)),  int(round(inner.b))),
        np.degrees(inner.alpha), 0, 360, 0, -1,
    )
    return mask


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
    mask = generate_ring_mask(shape, holland.inner_ellipse, holland.outer_ellipse)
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
    Prüft geometrische Konsistenz der erzeugten Ellipsen-Ringmaske.

    Checks:
        1  min(a_outer-a_inner, b_outer-b_inner) < MIN_RING_WIDTH_PX
        2  Mittelpunkt-Offset (Euklidisch) > MAX_CENTER_OFFSET_PX
        3  Leere Maske (cage_area == 0)
    """
    min_ring_width = min(
        holland.outer_ellipse.a - holland.inner_ellipse.a,
        holland.outer_ellipse.b - holland.inner_ellipse.b,
    )
    dx = holland.outer_ellipse.cx - holland.inner_ellipse.cx
    dy = holland.outer_ellipse.cy - holland.inner_ellipse.cy
    center_offset = np.sqrt(dx ** 2 + dy ** 2)

    cage_area = int(np.sum(mask > 0))
    total_px  = mask.shape[0] * mask.shape[1]
    coverage  = 100.0 * cage_area / total_px

    problems = []
    if min_ring_width < MIN_RING_WIDTH_PX:
        problems.append(1)
    if center_offset > MAX_CENTER_OFFSET_PX:
        problems.append(2)
    if cage_area == 0:
        problems.append(3)

    return MaskQuality(
        filename=holland.filename,
        flag="OK" if not problems else "CHECK",
        min_ring_width_px=min_ring_width,
        center_offset_px=center_offset,
        cage_area_px=cage_area,
        mask_coverage=coverage,
        problems=problems,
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
    output_dir = MASK_DIR / tif_dir.name
    mask_dir   = output_dir / MASKS_SUBDIR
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

        cv2.imwrite(str(mask_dir / f"{holland.filename}_mask.png"), mask)

        if debug_dir:
            _try_save_debug(tif_dir, holland, mask, quality, debug_dir)

        icon = "✓" if quality.flag == "OK" else "?"
        problem_str = f"Problem {','.join(str(p) for p in quality.problems)}" if quality.problems else ""
        print(
            f"  {icon} {holland.filename:30s} | "
            f"Ring={quality.min_ring_width_px:.1f}px | "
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
        p = tif_dir / f"{holland.filename}{ext}"
        if p.exists():
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            break
    if img is None:
        return

    problem_str = f"Problem {','.join(str(p) for p in quality.problems)}" if quality.problems else ""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"{holland.filename} | {quality.flag} {problem_str} | "
        f"Ring={quality.min_ring_width_px:.1f}px",
        fontsize=11,
    )

    axes[0].imshow(img, cmap="gray")
    for ell, color, label in [
        (holland.inner_ellipse, "cyan",   "Innen"),
        (holland.outer_ellipse, "yellow", "Außen"),
    ]:
        axes[0].add_patch(matplotlib.patches.Ellipse(
            (ell.cx, ell.cy), 2 * ell.a, 2 * ell.b,
            angle=np.degrees(ell.alpha),
            fill=False, color=color, lw=1.5, label=label,
        ))
    cx = (holland.inner_ellipse.cx + holland.outer_ellipse.cx) / 2
    cy = (holland.inner_ellipse.cy + holland.outer_ellipse.cy) / 2
    axes[0].plot(cx, cy, "r+", ms=12, mew=2)
    axes[0].legend(fontsize=7, loc="upper right")
    axes[0].set_title("Rohbild + Ellipsenfit")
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
    plt.savefig(debug_dir / f"{holland.filename}_debug.png", dpi=100, bbox_inches="tight")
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
