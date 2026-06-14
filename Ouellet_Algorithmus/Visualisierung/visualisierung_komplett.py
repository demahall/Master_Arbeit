"""
Visualisuerung_komplett.py
===========================================
Zeigt alle Bilder aus dem Output-Ordner als Video
mit der detektierten Ellipse als Overlay.

Liest:
  <TIF-Ordner>/*.tif                         ← Originalbilder (1024×1024)
  Output/Output_{name}/{name}_ergebnisse.csv ← Ellipsenparameter
  Output/Output_{name}/*_roi_cache.json      ← Außenring-Parameter

Keyboard-Controls
-----------------
  Space       Pause / Weiter
  →           Nächstes Bild (auch im Pause-Modus)
  ←           Vorheriges Bild (auch im Pause-Modus)
  +  /  =     Schneller (−10ms)
  -           Langsamer (+10ms)
  R           Neustart (erstes Bild)
  S           Screenshot speichern
  Q / ESC     Beenden

Aufruf:
  python visualize_video.py --output Output/Output_Bilder
  python visualize_video.py           # → Finder öffnet sich
"""

import re
import sys
import os
import json
import argparse
import tkinter as tk
from tkinter import filedialog
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from mat_loader.eval_params import EvalParams, CageEllipse
    _HAS_EVAL_PARAMS = True
except ImportError:
    _HAS_EVAL_PARAMS = False
    print("[WARN] mat_loader nicht gefunden – Holland-Overlay deaktiviert.")


# ─────────────────────────────────────────────────────────────────────────────
# Konfiguration
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_WAIT_MS  = 50     # 20 fps – guter Kompromiss für Käfigdynamik
MIN_WAIT_MS      = 10     # max ~100 fps
MAX_WAIT_MS      = 2000   # 0.5 fps (Einzelbild-Analyse)
STEP_MS          = 10     # Schrittweite pro +/- Tastendruck

# Farben (BGR)
C_CAGE      = ( 50, 150, 255)  # Orange  – Käfig-Ellipse
C_ELLIPSE   = C_CAGE           # Alias für Abwärtskompatibilität
C_CENTER    = ( 50,  75, 226)  # Rot     – Käfig-Mittelpunkt
C_OUTER     = ( 50, 210,  50)  # Grün    – Außenring
C_HOLLAND   = (  0,   0, 255)  # Rot     – Holland Käfig-Referenzellipse
C_TEXT_BG   = ( 20,  20,  20)
C_TEXT_FG   = (220, 220, 220)
C_PAUSE     = ( 30, 210, 210)  # Cyan bei Pause


# ─────────────────────────────────────────────────────────────────────────────
# Laden
# ─────────────────────────────────────────────────────────────────────────────

def find_output_folder() -> Path:
    """Öffnet Dialog zur Auswahl des Output-Ordners (enthält CSV + roi_cache)."""
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    folder = filedialog.askdirectory(
        title="Output-Ordner auswählen (Output_XXX)",
        mustexist=True,
    )
    root.destroy()
    if not folder:
        print("Kein Ordner ausgewählt.")
        sys.exit(0)
    return Path(folder)


def find_tif_folder() -> Path:
    """Öffnet Dialog zur Auswahl des TIF-Bildordners."""
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    folder = filedialog.askdirectory(
        title="TIF-Bildordner auswählen (Aufnahme-Ordner mit *.tif)",
        mustexist=True,
    )
    root.destroy()
    if not folder:
        print("Kein TIF-Ordner ausgewählt.")
        sys.exit(0)
    return Path(folder)


def load_outer_ring(out_dir: Path) -> Optional[dict]:
    """
    Liest outer_ring_result aus *_roi_cache.json im Output-Ordner.

    Der Dateiname folgt dem Muster <aufnahme>_roi_cache.json (ohne "Output_"-Prefix),
    daher glob statt direktem Pfad.
    Returns None wenn kein Cache gefunden oder outer_ring_result fehlt.
    """
    cache_files = list(out_dir.glob("*_roi_cache.json"))
    if not cache_files:
        print(f"  [WARN] Keine *_roi_cache.json gefunden in {out_dir.name}/")
        return None
    cache_path = cache_files[0]
    with open(cache_path) as f:
        data = json.load(f)
    result = data.get('outer_ring_result')
    if result is None:
        print(f"  [WARN] outer_ring_result fehlt in {cache_path.name}")
        return None
    print(f"  Außenring [{cache_path.name}]: "
          f"x={result['x']:.1f}  y={result['y']:.1f}  "
          f"a={result['a']:.1f}  b={result['b']:.1f}  θ={result['angle_deg']:.1f}°")
    return result


def find_mat_file(tif_dir: Path) -> Optional[Path]:
    """Sucht evalParam.mat in <tif_dir>/Evaluation/Data/."""
    eval_data = tif_dir / "Evaluation" / "Data"
    if not eval_data.exists():
        print(f"  [WARN] Kein Evaluation/Data-Ordner unter {tif_dir.name}/")
        return None
    mat_files = list(eval_data.glob("*.mat"))
    if not mat_files:
        print(f"  [WARN] Keine *.mat in {eval_data}")
        return None
    if len(mat_files) > 1:
        print(f"  [INFO] {len(mat_files)} .mat-Dateien gefunden, nehme {mat_files[0].name}")
    return mat_files[0]


def _ellipse_tuple(cage: "CageEllipse", j: int) -> tuple:
    return (
        float(cage.x_center[j]),
        float(cage.y_center[j]),
        float(cage.a[j]),
        float(cage.b[j]),
        float(np.degrees(cage.alpha[j])),
    )


def build_holland_lookup(mat_data: "EvalParams", tif_dir: Path) -> dict:
    """
    Erstellt frame_nr → {'outer': (cx,cy,a,b,ang), 'inner': tuple|None} für valide Frames.

    Zuordnung: TIF-Dateien sortiert nach frame_nr → Holland-Array-Index (0-basiert).
    Nur Frames in valid_frame_indices werden in das Dict aufgenommen.
    """
    tif_frame_nrs = sorted(
        int(m.group(1))
        for p in tif_dir.glob("*.tif")
        if (m := re.search(r'(-?\d+)', p.name))
    )

    cage_out  = mat_data.cage_outer
    cage_in   = mat_data.cage_inner   # None wenn nicht vorhanden
    valid_orig = mat_data.valid_frame_indices

    lookup: dict[int, dict] = {}
    for j, orig_i in enumerate(valid_orig):
        orig_i = int(orig_i)
        if orig_i < len(tif_frame_nrs):
            fnr = tif_frame_nrs[orig_i]
            lookup[fnr] = {
                'outer': _ellipse_tuple(cage_out, j),
                'inner': _ellipse_tuple(cage_in,  j) if cage_in is not None else None,
            }

    has_inner = cage_in is not None
    print(f"  Holland: {len(lookup)} valide Frames "
          f"({len(valid_orig)} valide / {len(tif_frame_nrs)} gesamt)"
          f"  inner={'ja' if has_inner else 'nein'}")
    return lookup


def load_holland(tif_dir: Path) -> dict:
    """
    Lädt Holland-Ellipsendaten aus <tif_dir>/Evaluation/Data/*.mat.
    Gibt leeres Dict zurück wenn mat nicht gefunden oder EvalParams fehlt.
    """
    if not _HAS_EVAL_PARAMS:
        return {}
    mat_path = find_mat_file(tif_dir)
    if mat_path is None:
        return {}
    try:
        print(f"  Holland mat: {mat_path.name}")
        mat_data = EvalParams.from_mat(mat_path)
        lookup = build_holland_lookup(mat_data, tif_dir)
        mat_data.close()
        return lookup
    except Exception as e:
        print(f"  [WARN] Holland-Laden fehlgeschlagen: {e}")
        return {}


def load_data(out_dir: Path, tif_dir: Path) -> tuple[list, pd.DataFrame]:
    """
    Lädt CSV aus dem Output-Ordner und ordnet TIF-Dateien per frame_nr zu.

    Returns
    -------
    tif_paths : Liste der TIF-Pfade in frame_nr-Reihenfolge (None wenn fehlend)
    df        : DataFrame, nach frame_nr sortiert
    """
    # CSV finden und nach frame_nr sortieren
    csv_files = list(out_dir.glob("*_ergebnisse.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Keine *_ergebnisse.csv in {out_dir}")
    csv_path = csv_files[0]

    df = pd.read_csv(csv_path)
    df = df.sort_values('frame_nr').reset_index(drop=True)

    # TIF-Dateien indexieren: signed frame_nr → Path
    tif_by_frame_nr: dict[int, Path] = {}
    for p in tif_dir.glob("*.tif"):
        m = re.search(r'(-?\d+)\.tif$', p.name)
        if m:
            tif_by_frame_nr[int(m.group(1))] = p

    # TIF-Pfade in CSV-Reihenfolge (join per frame_nr)
    tif_paths = [tif_by_frame_nr.get(int(row['frame_nr'])) for _, row in df.iterrows()]

    n_found = sum(p is not None for p in tif_paths)
    print(f"  CSV:  {csv_path.name}  ({len(df)} Einträge)")
    print(f"  TIF:  {n_found}/{len(df)} Dateien gefunden in {tif_dir.name}/")

    return tif_paths, df


# ─────────────────────────────────────────────────────────────────────────────
# Frame-Rendering
# ─────────────────────────────────────────────────────────────────────────────

def render_frame(tif_path: Optional[Path],
                 row: pd.Series,
                 frame_idx: int,
                 n_frames: int,
                 wait_ms: int,
                 paused: bool,
                 outer_ring: Optional[dict] = None,
                 holland: Optional[dict] = None) -> np.ndarray:
    """
    Lädt ein originales TIF-Bild (1024×1024) und zeichnet
    Außenring + Holland-Referenzellipsen (rot: outer+inner) + Käfig-Ellipse (orange) + Info-Overlay.
    """
    # ── Bild laden ────────────────────────────────────────────────────────────
    if tif_path is None or not tif_path.exists():
        vis = np.zeros((1024, 1024, 3), dtype=np.uint8)
        cv2.putText(vis, "Datei fehlt", (20, 512),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 200), 2)
        return vis

    vis = cv2.imread(str(tif_path), cv2.IMREAD_COLOR)
    if vis is None:
        vis = np.zeros((1024, 1024, 3), dtype=np.uint8)
        cv2.putText(vis, f"Lesefehler: {tif_path.name}", (20, 512),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)
        return vis

    # ── Außenring zeichnen (Originalkoordinaten) ──────────────────────────────
    if outer_ring is not None:
        or_cx  = int(round(outer_ring['x']))
        or_cy  = int(round(outer_ring['y']))
        or_a   = int(round(outer_ring['a']))
        or_b   = int(round(outer_ring['b']))
        or_ang = float(outer_ring['angle_deg'])
        if or_a > 0 and or_b > 0:
            cv2.ellipse(vis, (or_cx, or_cy), (or_a, or_b),
                        or_ang, 0, 360, C_OUTER, 2, cv2.LINE_AA)

    # ── Holland-Referenzellipsen (rot: Außen- + Innenkante) ──────────────────
    if holland is not None:
        for key in ('outer', 'inner'):
            params = holland.get(key)
            if params is None:
                continue
            hx, hy, ha, hb, hang = params
            ha_i, hb_i = int(round(ha)), int(round(hb))
            if ha_i > 0 and hb_i > 0:
                cv2.ellipse(vis, (int(round(hx)), int(round(hy))), (ha_i, hb_i),
                            hang, 0, 360, C_HOLLAND, 2, cv2.LINE_AA)
        # Kreuz auf Außenkante-Mittelpunkt
        outer = holland.get('outer')
        if outer:
            hx_i, hy_i = int(round(outer[0])), int(round(outer[1]))
            cv2.line(vis, (hx_i-12, hy_i), (hx_i+12, hy_i), C_HOLLAND, 2, cv2.LINE_AA)
            cv2.line(vis, (hx_i, hy_i-12), (hx_i, hy_i+12), C_HOLLAND, 2, cv2.LINE_AA)

    # ── Käfig-Ellipse zeichnen (Originalkoordinaten aus CSV) ─────────────────
    if row['status'] == 'ok':
        cx  = float(row['x_center'])
        cy  = float(row['y_center'])
        a   = float(row['a'])
        b   = float(row['b'])
        ang = float(row['angle_deg'])

        cx_i, cy_i = int(round(cx)), int(round(cy))
        a_i,  b_i  = int(round(a)),  int(round(b))

        if a_i > 0 and b_i > 0:
            cv2.ellipse(vis, (cx_i, cy_i), (a_i, b_i),
                        ang, 0, 360, C_CAGE, 2, cv2.LINE_AA)

        cv2.line(vis, (cx_i-12, cy_i), (cx_i+12, cy_i),
                 C_CENTER, 2, cv2.LINE_AA)
        cv2.line(vis, (cx_i, cy_i-12), (cx_i, cy_i+12),
                 C_CENTER, 2, cv2.LINE_AA)
        cv2.circle(vis, (cx_i, cy_i), 3, C_CENTER, -1, cv2.LINE_AA)
    else:
        cv2.rectangle(vis, (2, 2), (vis.shape[1]-2, vis.shape[0]-2),
                      (0, 0, 200), 3)

    # ── Info-Overlay oben links ───────────────────────────────────────────────
    fps_disp   = 1000.0 / wait_ms if wait_ms > 0 else 0
    status_col = C_PAUSE if paused else (80, 230, 80)

    lines = [
        f"{'PAUSE' if paused else 'PLAY '}  {fps_disp:.0f} fps ({wait_ms}ms)",
        f"Frame {int(row['frame_nr']):>6} / {n_frames}   ({row['filename']})",
    ]
    if outer_ring is not None:
        lines.append(
            f"[AR]  x={outer_ring['x']:.1f}  y={outer_ring['y']:.1f}  "
            f"a={outer_ring['a']:.1f}  b={outer_ring['b']:.1f}  "
            f"θ={outer_ring['angle_deg']:.1f}°"
        )
    if holland is not None:
        for key, label in (('outer', 'Holland-O'), ('inner', 'Holland-I')):
            params = holland.get(key)
            if params is None:
                continue
            hx, hy, ha, hb, hang = params
            lines.append(
                f"[{label}]  x={hx:.1f}  y={hy:.1f}  "
                f"a={ha:.1f}  b={hb:.1f}  θ={hang:.1f}°"
            )
    if row['status'] == 'ok':
        lines += [
            f"[Käfig]  x={row['x_center']:.2f}  y={row['y_center']:.2f} px",
            f"         a={row['a']:.2f}  b={row['b']:.2f}  θ={row['angle_deg']:.2f}°",
        ]
    else:
        lines.append(f"FEHLER: {row['error_msg']}")

    _draw_info(vis, lines, status_col)

    # ── Fortschrittsbalken unten ──────────────────────────────────────────────
    _draw_progress(vis, frame_idx, n_frames)

    return vis


def _draw_info(img, lines, status_col):
    font  = cv2.FONT_HERSHEY_SIMPLEX
    lh    = 18
    h_box = len(lines) * lh + 10
    ov    = img.copy()
    cv2.rectangle(ov, (2, 2), (img.shape[1]-2, h_box+4), C_TEXT_BG, -1)
    cv2.addWeighted(ov, 0.65, img, 0.35, 0, img)
    for i, line in enumerate(lines):
        col = status_col if i == 0 else C_TEXT_FG
        cv2.putText(img, line, (6, 16 + i*lh),
                    font, 0.40, col, 1, cv2.LINE_AA)


def _draw_progress(img, idx, n):
    h, w = img.shape[:2]
    bar_y = h - 6
    bar_w = int((idx + 1) / n * w)
    cv2.rectangle(img, (0, bar_y), (w, h), (40, 40, 40), -1)
    cv2.rectangle(img, (0, bar_y), (bar_w, h), (50, 150, 255), -1)


# ─────────────────────────────────────────────────────────────────────────────
# Haupt-Player-Loop
# ─────────────────────────────────────────────────────────────────────────────

def run_player(out_dir: Path, tif_dir: Path,
               wait_ms: int = DEFAULT_WAIT_MS) -> None:

    print(f"\nLade Daten aus {out_dir.name}...")
    tif_paths, df = load_data(out_dir, tif_dir)
    outer_ring    = load_outer_ring(out_dir)
    holland_lookup = load_holland(tif_dir)

    # Auf Holland-valide Frames einschränken
    if holland_lookup:
        valid_mask = df['frame_nr'].isin(holland_lookup.keys()).values
        df         = df[valid_mask].reset_index(drop=True)
        tif_paths  = [p for p, keep in zip(tif_paths, valid_mask) if keep]
        print(f"  Gefiltert auf {len(df)} Holland-valide Frames.")

    n = len(df)

    if n == 0:
        print("Keine Bilder zum Anzeigen.")
        return

    win = f"Ouellet – {out_dir.name}  [Space=Pause  +/-=FPS  ←→=Step  Q=Quit]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1024, 1024)

    idx    = 0
    paused = False
    screenshots = 0

    print(f"\nPlayer gestartet: {n} Frames, {wait_ms}ms/Frame "
          f"({1000/wait_ms:.0f} fps)")
    print("  Space=Pause  +/-=FPS  ←→=Schritt  R=Reset  S=Screenshot  Q=Quit\n")

    while True:
        row   = df.iloc[idx]
        frame = render_frame(
            tif_paths[idx], row,
            idx, n, wait_ms, paused,
            outer_ring=outer_ring,
            holland=holland_lookup.get(int(row['frame_nr'])) if holland_lookup else None,
        )
        cv2.imshow(win, frame)

        # Warte-Zeit: bei Pause länger warten (spart CPU)
        effective_wait = wait_ms if not paused else 100
        key = cv2.waitKey(effective_wait) & 0xFF

        # ── Keyboard-Handling ────────────────────────────────────────────────
        if key in (ord('q'), 27):                     # Q / ESC → Beenden
            break

        elif key == ord(' '):                          # Space → Pause toggle
            paused = not paused
            print(f"  {'PAUSE' if paused else 'PLAY'}")

        elif key in (83, ord('d')):                    # → / D → nächstes Bild
            idx = min(idx + 1, n - 1)

        elif key in (81, ord('a')):                    # ← / A → vorheriges Bild
            idx = max(idx - 1, 0)

        elif key in (ord('+'), ord('='), 43):          # + → schneller
            wait_ms = max(MIN_WAIT_MS, wait_ms - STEP_MS)
            print(f"  {wait_ms}ms ({1000/wait_ms:.0f} fps)")

        elif key in (ord('-'), 45):                    # - → langsamer
            wait_ms = min(MAX_WAIT_MS, wait_ms + STEP_MS)
            print(f"  {wait_ms}ms ({1000/wait_ms:.0f} fps)")

        elif key == ord('r'):                          # R → Neustart
            idx = 0
            print("  Neustart")

        elif key == ord('s'):                          # S → Screenshot
            screenshots += 1
            fname = f"screenshot_{out_dir.name}_{idx+1:05d}.png"
            cv2.imwrite(fname, frame)
            print(f"  Screenshot: {fname}")

        elif key == 255 or key == -1:                  # kein Tastendruck
            pass

        # ── Fenster geschlossen ───────────────────────────────────────────────
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            break

        # ── Nächstes Frame (wenn nicht pausiert) ──────────────────────────────
        if not paused:
            idx = (idx + 1) % n     # Loop

    cv2.destroyAllWindows()
    print(f"\nPlayer beendet. Screenshots: {screenshots}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Ouellet Ellipsen-Video-Player')
    parser.add_argument('--output', default=None,
                        help='Output-Ordner mit CSV + roi_cache.json. '
                             'Falls nicht angegeben: Dialog öffnet sich.')
    parser.add_argument('--tif', default=None,
                        help='TIF-Bildordner (Aufnahme-Ordner). '
                             'Falls nicht angegeben: Dialog öffnet sich.')
    parser.add_argument('--fps', type=float, default=None,
                        help=f'Startgeschwindigkeit in fps '
                             f'(Standard: {1000/DEFAULT_WAIT_MS:.0f} fps)')
    args = parser.parse_args()

    if args.output:
        out_dir = Path(args.output)
        if not out_dir.exists():
            print(f"Output-Ordner nicht gefunden: {out_dir}")
            sys.exit(1)
    else:
        out_dir = find_output_folder()

    if args.tif:
        tif_dir = Path(args.tif)
        if not tif_dir.exists():
            print(f"TIF-Ordner nicht gefunden: {tif_dir}")
            sys.exit(1)
    else:
        tif_dir = find_tif_folder()

    wait_ms = DEFAULT_WAIT_MS
    if args.fps:
        wait_ms = max(MIN_WAIT_MS, min(MAX_WAIT_MS, int(1000 / args.fps)))

    run_player(out_dir, tif_dir, wait_ms)