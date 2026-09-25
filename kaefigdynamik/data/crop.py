"""Interaktive Crop-Box-Auswahl fuer das Yang-Preprocessing.

Zusammengeführt aus den früheren Yang_Algorithmus/tools/crop_selector.py +
confirm_crop_all.py (Repo-Umbau U2, git history siehe dortige Commits).

Oeffnet ein OpenCV-Fenster, in dem eine quadratische Crop-Box per Maus auf
dem ersten Frame einer Aufnahme platziert wird. Das Ergebnis wird als
crop_config.json gespeichert und von der Trainings-/Inferenz-Pipeline
genutzt, um jedes Frame vor der Netzwerk-Eingabe auf 512x512 zuzuschneiden.
Stellt daneben CropManager (Persistenz mit globalem Default + Overrides),
apply_crop() (Crop anwenden) und confirm_crop() (Crop vor einem Lauf visuell
bestaetigen) als wiederverwendbare Bausteine bereit.

Workflow (2-Klick, im CropSelector-Fenster):
    1. Linksklick   → Mittelpunkt setzen (Quadrat startet bei 920×920)
    2. Maus bewegen → Quadrat wächst symmetrisch um Mittelpunkt (Live)
                      Seite = 2 × max(|dx|, |dy|) → immer quadratisch
    3. Linksklick   → Größe fixieren
    4. Enter        → Speichern als crop_config.json

Tastatur:
    W / A / S / D   Pan
    Mausrad / +/-   Zoom
    R               Alles zurücksetzen
    Enter           Speichern (nur nach Schritt 2)
    ESC             Abbruch ohne Speichern

Gespeichertes Format (crop_config.json):
    {
      "recording_id":  "<Ordnername>",
      "crop_center_x": <int, px>,
      "crop_center_y": <int, px>,
      "crop_width":    <int, px>,
      "crop_height":   <int, px>
    }

main_all() (frueher confirm_crop_all.py, B1) laeuft alle validen Aufnahmen
aus aufnahmen_registry.csv (kurz_id A-O, paths.load_aufnahmen_registry(),
seit U3 statt der entfernten RECORDINGS/ALL_RECORDINGS A-G-Konvention) der
Reihe nach durch und zeigt fuer jede Aufnahme das erste Frame mit der
aktuellen Crop-Box:
    Y / Enter  → Crop bestätigt, weiter zur nächsten
    N / ESC    → Crop-Selektor öffnen, neue Box definieren (wird als
                 Override in crop_config.json gespeichert)
    S          → Aufnahme überspringen (kein Override)

Pipeline step 3/8: Dritter Schritt der Mixed-Ansatz-Pipeline, nur bei Bedarf
(sofern fuer die neue Aufnahme noch kein passender Crop-Default existiert).

Usage
-----
    python -m kaefigdynamik.data.crop single
    python -m kaefigdynamik.data.crop all

Author: Danil Almahalli
Date: September 2026
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import kaefigdynamik.paths as paths
from kaefigdynamik.paths import get_recording_dir, get_output_dir

CROP_DEFAULT = 920  # Standard-Cropgröße [px], quadratisch


def _find_first_tif(recording_dir: Path) -> Path:
    """Gibt das TIF mit der kleinsten frame_nr zurück.

    Parameters
    ----------
    recording_dir : Path
        Aufnahme-Ordner mit den .tif-Dateien.

    Returns
    -------
    path : Path
        Pfad zum TIF mit der kleinsten (ggf. negativen) frame_nr im Dateinamen.

    Raises
    ------
    FileNotFoundError
        Wenn recording_dir keine .tif-Dateien enthaelt.
    """
    def _frame_nr(p: Path) -> int:
        m = re.search(r'(-?\d+)\.tif$', p.name)
        return int(m.group(1)) if m else 0

    files = list(recording_dir.glob("Y Camera*.tif")) or list(recording_dir.glob("*.tif"))
    if not files:
        raise FileNotFoundError(f"Keine .tif-Dateien in {recording_dir}")
    return min(files, key=_frame_nr)

_STATE_CENTER = 0   # wartet auf ersten Klick (Mittelpunkt)
_STATE_SIZING = 1   # Mittelpunkt gesetzt, Maus steuert Größe
_STATE_FIXED  = 2   # Größe fixiert, Enter zum Speichern


# ===========================================================================
# GUI
# ===========================================================================

class CropSelector:
    """
    OpenCV-Fenster zur interaktiven Crop-Box-Auswahl.

    Parameters
    ----------
    image : np.ndarray
        Erstes Frame der Aufnahme (BGR oder Graustufen).
    title : str
        Fenstertitel.
    """

    ZOOM_FAC = 1.15
    ZOOM_MAX = 16.0
    ZOOM_MIN = 1.0

    C_BOX   = (0, 180, 255)    # Orange (Sizing-Phase)
    C_FIXED = (0, 230, 100)    # Grün (Größe fixiert)
    C_CTR   = (0, 255, 0)      # Mittelpunkt-Kreuz

    def __init__(self, image: np.ndarray, title: str = "Crop-Selektor"):
        self.src = (cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                    if image.ndim == 2 else image.copy())
        self.H, self.W = self.src.shape[:2]
        self.title = title

        self.dw = self.W
        self.dh = self.H

        self.zoom  = 1.0
        self.pan_x = 0
        self.pan_y = 0

        self._state    = _STATE_CENTER
        self._cx       = 0.0
        self._cy       = 0.0
        self._half_w   = float(CROP_DEFAULT // 2)
        self._half_h   = float(CROP_DEFAULT // 2)
        self._mouse_ix = 0.0
        self._mouse_iy = 0.0

        self._tb_updating = False
        self.result: Optional[dict] = None
        self.done = False

    # ── Public ──────────────────────────────────────────────────────────────

    def run(self) -> Optional[dict]:
        """Öffnet das GUI und wartet auf Nutzereingabe.

        Returns
        -------
        result : dict or None
            Crop-Dict (crop_center_x, crop_center_y, crop_width, crop_height)
            nach erfolgreicher Speicherung (Enter), oder None bei Abbruch
            (ESC oder Fenster geschlossen).
        """
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.title, self.dw, self.dh + 30)
        cv2.createTrackbar("Zoom x10", self.title, 10, 160, self._on_tb)
        cv2.setMouseCallback(self.title, self._on_mouse)

        print(f"\nCrop-Selektor  |  Bild {self.W}×{self.H}px")
        print("─" * 55)
        print("  Linksklick 1     Mittelpunkt setzen")
        print("  Maus bewegen     Quadrat-Größe anpassen (immer quadratisch)")
        print("  Linksklick 2     Größe fixieren")
        print("  Enter            Speichern  (nach Schritt 2)")
        print("  R                Zurücksetzen")
        print("  W A S D          Bild verschieben  (Pan)")
        print("  Mausrad / +/-    Zoom")
        print("  ESC              Abbruch")
        print("─" * 55 + "\n")

        while not self.done:
            cv2.imshow(self.title, self._draw())
            k = cv2.waitKey(30) & 0xFF
            self._on_key(k)
            try:
                if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except Exception:
                break

        cv2.destroyAllWindows()
        return self.result

    # ── Zeichnen ─────────────────────────────────────────────────────────────

    def _draw(self) -> np.ndarray:
        """Rendert das aktuelle Frame mit Box-Overlay, Statuszeile und Zoom-Info."""
        nw = max(1, int(self.W / self.zoom))
        nh = max(1, int(self.H / self.zoom))
        x0, y0 = self.pan_x, self.pan_y

        vis = cv2.resize(self.src[y0:y0+nh, x0:x0+nw], (self.dw, self.dh),
                         interpolation=cv2.INTER_LINEAR)
        sx_sc = self.dw / nw
        sy_sc = self.dh / nh

        def i2s(ix, iy):
            return (int((ix - x0) * sx_sc), int((iy - y0) * sy_sc))

        if self._state >= _STATE_SIZING:
            if self._state == _STATE_SIZING:
                # Quadrat: immer max(|dx|, |dy|) als halbe Seite
                half = max(1.0,
                           abs(self._mouse_ix - self._cx),
                           abs(self._mouse_iy - self._cy))
                hw = hh = half
                col = self.C_BOX
            else:
                hw, hh = self._half_w, self._half_h
                col = self.C_FIXED

            sx1, sy1 = i2s(self._cx - hw, self._cy - hh)
            sx2, sy2 = i2s(self._cx + hw, self._cy + hh)
            cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), col, 2, cv2.LINE_AA)

            scx, scy = i2s(self._cx, self._cy)
            cv2.drawMarker(vis, (scx, scy), self.C_CTR,
                           cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)

            label = f"{int(hw*2)}×{int(hh*2)} px (Quadrat)"
            cv2.putText(vis, label, (sx1 + 4, sy1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

        _MSGS = {
            _STATE_CENTER: "Schritt 1/2: Mittelpunkt klicken",
            _STATE_SIZING: "Schritt 2/2: Maus bewegen → Klick zum Fixieren",
            _STATE_FIXED:  "Fertig – Enter=Speichern   R=Reset   ESC=Abbruch",
        }
        ov = vis.copy()
        cv2.rectangle(ov, (2, 2), (490, 44), (20, 20, 20), -1)
        cv2.addWeighted(ov, 0.6, vis, 0.4, 0, vis)
        txt_col = (80, 230, 80) if self._state == _STATE_FIXED else (80, 160, 255)
        cv2.putText(vis, _MSGS[self._state], (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, txt_col, 1)
        cv2.putText(vis,
                    f"Zoom {self.zoom:.1f}x   pan:({self.pan_x},{self.pan_y})",
                    (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 180, 180), 1)
        return vis

    # ── Koordinaten ──────────────────────────────────────────────────────────

    def _s2i(self, sx: int, sy: int) -> tuple[float, float]:
        """Wandelt Screen- in Bildkoordinaten um (unter Berücksichtigung von Zoom/Pan)."""
        nw = max(1, int(self.W / self.zoom))
        nh = max(1, int(self.H / self.zoom))
        return (sx / self.dw * nw + self.pan_x,
                sy / self.dh * nh + self.pan_y)

    def _clamp(self):
        """Begrenzt pan_x/pan_y auf den sichtbaren Bildbereich."""
        nw = max(1, int(self.W / self.zoom))
        nh = max(1, int(self.H / self.zoom))
        self.pan_x = int(np.clip(self.pan_x, 0, max(0, self.W - nw)))
        self.pan_y = int(np.clip(self.pan_y, 0, max(0, self.H - nh)))

    def _zoom_to(self, new_zoom: float, cx_screen: int, cy_screen: int):
        """Setzt den Zoom-Faktor so, dass der Punkt (cx_screen, cy_screen) fix bleibt."""
        ix, iy = self._s2i(cx_screen, cy_screen)
        self.zoom = float(np.clip(new_zoom, self.ZOOM_MIN, self.ZOOM_MAX))
        nw = max(1, int(self.W / self.zoom))
        nh = max(1, int(self.H / self.zoom))
        self.pan_x = int(ix - cx_screen / self.dw * nw)
        self.pan_y = int(iy - cy_screen / self.dh * nh)
        self._clamp()

    # ── Maus ─────────────────────────────────────────────────────────────────

    def _on_mouse(self, ev, x, y, flags, _):
        """OpenCV-Mouse-Callback: Klick 1 setzt den Mittelpunkt, Klick 2 fixiert die Größe, Mausrad zoomt."""
        ix, iy = self._s2i(x, y)
        self._mouse_ix = ix
        self._mouse_iy = iy

        if ev == cv2.EVENT_MOUSEWHEEL:
            fac = self.ZOOM_FAC if flags > 0 else 1.0 / self.ZOOM_FAC
            self._zoom_to(self.zoom * fac, x, y)
            self._sync_tb()

        elif ev == cv2.EVENT_LBUTTONDOWN:
            if self._state == _STATE_CENTER:
                self._cx = float(np.clip(ix, 0, self.W - 1))
                self._cy = float(np.clip(iy, 0, self.H - 1))
                # Box startet bei CROP_DEFAULT × CROP_DEFAULT
                self._half_w = float(CROP_DEFAULT // 2)
                self._half_h = float(CROP_DEFAULT // 2)
                self._state = _STATE_SIZING
                print(f"  Mittelpunkt gesetzt: ({self._cx:.0f}, {self._cy:.0f})")

            elif self._state == _STATE_SIZING:
                # Quadrat: immer max(|dx|, |dy|) als halbe Seite
                half = max(1.0, abs(ix - self._cx), abs(iy - self._cy))
                self._half_w = self._half_h = half
                self._state = _STATE_FIXED
                print(f"  Crop fixiert: {int(half*2)}×{int(half*2)} px (Quadrat)  "
                      f"cx={self._cx:.0f}  cy={self._cy:.0f}")

    # ── Tastatur ─────────────────────────────────────────────────────────────

    def _on_key(self, k: int):
        """OpenCV-Key-Callback: Pan (WASD), Zoom (+/-), Reset (R), Speichern (Enter), Abbruch (ESC)."""
        pan_step = max(5, int(40 / self.zoom))

        if k == 27:    # ESC
            self.done = True
        elif k == 13:  # Enter
            if self._state == _STATE_FIXED:
                self._save()
            else:
                print("  Bitte erst Mittelpunkt (Klick 1) und Größe (Klick 2) festlegen.")
        elif k == ord('w'): self.pan_y -= pan_step; self._clamp()
        elif k == ord('a'): self.pan_x -= pan_step; self._clamp()
        elif k == ord('s'): self.pan_y += pan_step; self._clamp()
        elif k == ord('d'): self.pan_x += pan_step; self._clamp()
        elif k == ord('+'):
            self._zoom_to(self.zoom * self.ZOOM_FAC, self.dw // 2, self.dh // 2)
            self._sync_tb()
        elif k == ord('-'):
            self._zoom_to(self.zoom / self.ZOOM_FAC, self.dw // 2, self.dh // 2)
            self._sync_tb()
        elif k == ord('r'):
            self._state  = _STATE_CENTER
            self._cx = self._cy = 0.0
            self._half_w = self._half_h = float(CROP_DEFAULT // 2)
            self.zoom = 1.0; self.pan_x = 0; self.pan_y = 0
            self._sync_tb()

    # ── Trackbar ─────────────────────────────────────────────────────────────

    def _on_tb(self, val: int):
        """Trackbar-Callback für den Zoom-Slider."""
        if self._tb_updating:
            return
        self._zoom_to(max(self.ZOOM_MIN, val / 10.0), self.dw // 2, self.dh // 2)

    def _sync_tb(self):
        """Synchronisiert die Trackbar-Position mit dem aktuellen Zoom-Faktor."""
        try:
            self._tb_updating = True
            cv2.setTrackbarPos("Zoom x10", self.title, int(round(self.zoom * 10)))
        except Exception:
            pass
        finally:
            self._tb_updating = False

    # ── Speichern ────────────────────────────────────────────────────────────

    def _save(self):
        """Rundet Mittelpunkt/Größe auf int und speichert das Ergebnis in self.result."""
        cx = int(round(self._cx))
        cy = int(round(self._cy))
        w  = int(round(self._half_w * 2))
        h  = int(round(self._half_h * 2))
        self.result = {
            'crop_center_x': cx,
            'crop_center_y': cy,
            'crop_width':    w,
            'crop_height':   h,
        }
        print(f"\n  -> cx={cx}  cy={cy}  {w}×{h} px")
        self.done = True


# ===========================================================================
# CROP-KONFIGURATION LADEN – globale Config mit Override-Unterstützung
# ===========================================================================

def load_crop_for_recording(
    recording_dir: Path,
    output_dir: Path,
) -> tuple[Optional[dict], str]:
    """Sucht die aktive Crop-Konfiguration für eine Aufnahme.

    Suchreihenfolge:
    1. MASK_DIR/crop_config.json → overrides[recording_id]   quelle='override'
    2. MASK_DIR/crop_config.json → default                    quelle='default'
    3. MASK_DIR/<rec>/crop_config.json (Legacy-Flat-Format)   quelle='legacy'
    4. Nicht gefunden                                          quelle='not_found'

    Der Operator sieht die Quelle im Log, damit klar ist welche Konfiguration
    aktiv ist.

    Parameters
    ----------
    recording_dir : Path
        Aufnahme-Ordner (recording_id = recording_dir.name).
    output_dir : Path
        Ausgabeordner der Aufnahme (MASK_DIR/<aufnahme>).

    Returns
    -------
    crop : dict or None
        Crop-Dict (crop_center_x, crop_center_y, crop_width, crop_height),
        oder None wenn keine Konfiguration gefunden wurde.
    quelle : str
        'override', 'default', 'legacy' oder 'not_found'.
    """
    recording_id = recording_dir.name
    global_path  = output_dir.parent / "crop_config.json"
    legacy_path  = output_dir / "crop_config.json"

    if global_path.exists():
        try:
            with open(global_path) as f:
                raw = json.load(f)
            # Legacy-Flat-Format direkt in globalem Pfad
            if 'crop_center_x' in raw:
                return raw, 'legacy'
            overrides = raw.get('overrides', {})
            if recording_id in overrides:
                return overrides[recording_id], 'override'
            default = raw.get('default')
            if default is not None:
                return default, 'default'
        except Exception:
            pass

    if legacy_path.exists():
        try:
            with open(legacy_path) as f:
                return json.load(f), 'legacy'
        except Exception:
            pass

    return None, 'not_found'


# ===========================================================================
# CROP MANAGER – Persistenz & Steuerung
# ===========================================================================

class CropManager:
    """Verwaltet die globale crop_config.json (MASK_DIR/crop_config.json).

    Format:
        {
          "default":   { crop_center_x, crop_center_y, crop_width, crop_height },
          "overrides": { "recording_id_A": {...}, "recording_id_B": {...} }
        }

    Erster Aufruf (noch keine globale Config vorhanden) speichert als
    'default'. Jeder weitere Aufruf für eine spezifische Aufnahme speichert
    als 'overrides[recording_id]'.

    Parameters
    ----------
    recording_dir : Path
        Aufnahme-Ordner mit TIF-Dateien.
    output_dir : Path
        MASK_DIR / recording_dir.name.
    """

    CONFIG_NAME = "crop_config.json"

    def __init__(self, recording_dir: Path, output_dir: Path):
        self.recording_dir = recording_dir
        self.output_dir    = output_dir

    @property
    def global_config_path(self) -> Path:
        """MASK_DIR/crop_config.json – eine Datei für alle Aufnahmen."""
        return self.output_dir.parent / self.CONFIG_NAME

    # ── Laden / Speichern ────────────────────────────────────────────────────

    def load(self) -> dict:
        """Gibt das Crop-Dict für diese Aufnahme zurück (ohne Quellen-Info).

        Returns
        -------
        crop : dict
            crop_center_x, crop_center_y, crop_width, crop_height.

        Raises
        ------
        FileNotFoundError
            Wenn keine Crop-Konfiguration gefunden wurde.
        """
        crop, _ = load_crop_for_recording(self.recording_dir, self.output_dir)
        if crop is None:
            raise FileNotFoundError(
                f"Keine Crop-Konfiguration für '{self.recording_dir.name}'"
            )
        return crop

    def save(self, result: dict) -> None:
        """Schreibt das Crop-Ergebnis in MASK_DIR/crop_config.json.

        Erster Aufruf (keine globale Config) speichert als 'default'.
        Folgeaufrufe für diese Aufnahme speichern als
        'overrides[recording_id]'. Ein vorhandenes Legacy-Flat-Format wird
        automatisch migriert.

        Parameters
        ----------
        result : dict
            crop_center_x, crop_center_y, crop_width, crop_height.
        """
        gpath = self.global_config_path
        gpath.parent.mkdir(parents=True, exist_ok=True)

        if gpath.exists():
            try:
                with open(gpath) as f:
                    config = json.load(f)
            except Exception:
                config = {}
            # Legacy-Flat-Format migrieren
            if 'crop_center_x' in config:
                config = {'default': config, 'overrides': {}}
            config.setdefault('overrides', {})
            config['overrides'][self.recording_dir.name] = result
            label = f"override für '{self.recording_dir.name}'"
        else:
            config = {'default': result, 'overrides': {}}
            label = 'default (erster Eintrag)'

        with open(gpath, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"  Crop gespeichert ({label}): {gpath}")

    # ── Hauptflow ────────────────────────────────────────────────────────────

    def ensure(self, ask_yes_no) -> dict:
        """Stellt sicher, dass eine gültige Crop-Konfiguration vorliegt.

        Prüft globale Config + Override-Hierarchie. Fragt via ask_yes_no, ob
        eine bestehende Konfiguration wiederverwendet werden soll; bei
        Ablehnung oder fehlender Konfiguration startet der interaktive
        CropSelector.

        Parameters
        ----------
        ask_yes_no : callable(title, message) -> bool
            Callback für die Ja/Nein-Abfrage (z.B. _ask_yes_no_tk).

        Returns
        -------
        crop : dict
            crop_center_x, crop_center_y, crop_width, crop_height.
        """
        crop, source = load_crop_for_recording(self.recording_dir, self.output_dir)

        if crop is not None:
            required = ('crop_center_x', 'crop_center_y', 'crop_width', 'crop_height')
            if all(k in crop for k in required):
                source_label = {
                    'override': f"Override für '{self.recording_dir.name}'",
                    'default':  'Global Default',
                    'legacy':   'Legacy (per-Aufnahme)',
                }.get(source, source)
                reuse = ask_yes_no(
                    title="Crop-Konfiguration gefunden",
                    message=(
                        f"Für '{self.recording_dir.name}' existiert bereits:\n\n"
                        f"  Quelle: {source_label}\n"
                        f"  cx={crop['crop_center_x']}  cy={crop['crop_center_y']}\n"
                        f"  {crop['crop_width']}×{crop['crop_height']} px\n\n"
                        "JA   → Vorhandene Konfiguration laden\n"
                        "NEIN → Neu definieren (als Override speichern)"
                    )
                )
                if reuse:
                    self._print_loaded(crop, source_label)
                    return crop

        return self._run_selector()

    # ── Interne Helfer ───────────────────────────────────────────────────────

    def _run_selector(self) -> dict:
        """Startet den interaktiven CropSelector und speichert das Ergebnis."""
        first = self._find_first_tif()
        print(f"\nLade erstes Bild: {first.name}")
        img = cv2.imread(str(first), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Bild konnte nicht geladen werden: {first}")

        result = CropSelector(img).run()
        if result is None:
            print("Crop-Selektor abgebrochen. Programm wird beendet.")
            sys.exit(0)

        self.save(result)
        return self.load()

    def _find_first_tif(self) -> Path:
        """Siehe Modul-Funktion _find_first_tif()."""
        return _find_first_tif(self.recording_dir)

    @staticmethod
    def _print_loaded(cfg: dict, source: str = ''):
        """Druckt die geladene Crop-Konfiguration mit Quellenangabe auf stdout."""
        src = f"  [{source}]" if source else ""
        print(f"  Crop geladen{src}:  cx={cfg['crop_center_x']}  cy={cfg['crop_center_y']}  "
              f"{cfg['crop_width']}×{cfg['crop_height']} px")


# ===========================================================================
# UTILITY
# ===========================================================================

def apply_crop(image: np.ndarray, config: dict,
               interp: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Wendet den gespeicherten Crop an und skaliert auf 512×512.

    Parameters
    ----------
    image : np.ndarray
        Eingabebild (beliebige Anzahl Kanäle).
    config : dict
        Aus crop_config.json geladenes Dict (crop_center_x/y, crop_width/height).
    interp : int, optional
        OpenCV-Interpolationsmodus. INTER_NEAREST für Masken verwenden.

    Returns
    -------
    cropped : np.ndarray, shape (512, 512[, C])
        Zugeschnittenes und skaliertes Bild.
    """
    cx = config['crop_center_x']
    cy = config['crop_center_y']
    cw = config['crop_width']
    ch = config['crop_height']
    H, W = image.shape[:2]

    x1 = max(0, cx - cw // 2)
    y1 = max(0, cy - ch // 2)
    x2 = min(W, x1 + cw)
    y2 = min(H, y1 + ch)

    return cv2.resize(image[y1:y2, x1:x2], (512, 512), interpolation=interp)


# ===========================================================================
# CROP-BESTÄTIGUNG
# ===========================================================================

def confirm_crop(recording_dir: Path, crop_config: dict) -> bool:
    """Zeigt das erste Frame mit Crop-Box und Ausschnitt nebeneinander (OpenCV).

    Tasten:
        Y / Enter   → bestätigen (weiter)
        N / ESC / Q → ablehnen (Abbruch)

    Parameters
    ----------
    recording_dir : Path
        Ordner mit den TIF-Bildern der Aufnahme.
    crop_config : dict
        Dict aus crop_config.json (crop_center_x/y, crop_width/height).

    Returns
    -------
    confirmed : bool
        True wenn der Benutzer den Crop bestätigt hat, sonst False.
    """
    first = _find_first_tif(recording_dir)
    img = cv2.imread(str(first), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Erstes Bild nicht lesbar: {first}")

    H, W = img.shape[:2]
    ccx = crop_config['crop_center_x']
    ccy = crop_config['crop_center_y']
    cw  = crop_config['crop_width']
    ch  = crop_config['crop_height']
    x1 = max(0, ccx - cw // 2)
    y1 = max(0, ccy - ch // 2)
    x2 = min(W, x1 + cw)
    y2 = min(H, y1 + ch)

    # ── Linkes Panel: Original + Box-Overlay ─────────────────────────────
    DISP_H = 640
    left = img.copy()
    cv2.rectangle(left, (x1, y1), (x2, y2), (0, 180, 255), 3, cv2.LINE_AA)
    cv2.drawMarker(left, (ccx, ccy), (0, 230, 80),
                   cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
    cv2.putText(left, f"Crop: {cw}x{ch}px  cx={ccx} cy={ccy}",
                (x1 + 4, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 255), 2, cv2.LINE_AA)
    scale_l = DISP_H / H
    left_d  = cv2.resize(left, (max(1, int(W * scale_l)), DISP_H),
                         interpolation=cv2.INTER_LINEAR)

    # ── Rechtes Panel: Ausschnitt ─────────────────────────────────────────
    crop_img = img[y1:y2, x1:x2]
    crop_h_px, crop_w_px = crop_img.shape[:2]
    scale_r = DISP_H / max(1, crop_h_px)
    right_d = cv2.resize(crop_img, (max(1, int(crop_w_px * scale_r)), DISP_H),
                         interpolation=cv2.INTER_LINEAR)

    # ── Zusammensetzen ────────────────────────────────────────────────────
    sep     = np.full((DISP_H, 8, 3), 50, dtype=np.uint8)
    display = np.hstack([left_d, sep, right_d])

    # Panel-Beschriftungen
    cv2.putText(display, "Original + Crop-Box", (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(display, "Ausschnitt (Netzwerk-Input)",
                (left_d.shape[1] + 16, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 1, cv2.LINE_AA)

    # Steuerleiste unten
    bar_h  = 36
    bar    = np.full((bar_h, display.shape[1], 3), 25, dtype=np.uint8)
    cv2.putText(bar, "Y / Enter = Crop korrekt, weiter     N / ESC / Q = Abbruch",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 230, 80), 1, cv2.LINE_AA)
    display = np.vstack([display, bar])

    print(f"\n  Crop-Bestätigung  –  {first.name}")
    print(f"  cx={ccx}  cy={ccy}  {cw}×{ch} px")
    print(f"  Y / Enter = bestätigen   N / ESC / Q = abbrechen\n")

    win = "Crop-Bestätigung"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    max_w = min(display.shape[1], 1600)
    cv2.resizeWindow(win, max_w, int(max_w * display.shape[0] / display.shape[1]))
    cv2.imshow(win, display)

    answer = False
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k in (13, ord('y'), ord('Y')):
            answer = True
            break
        if k in (27, ord('n'), ord('N'), ord('q'), ord('Q')):
            answer = False
            break
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except Exception:
            break

    cv2.destroyAllWindows()
    return answer


# ===========================================================================
# STANDALONE – Einzelne Aufnahme
# ===========================================================================

def _ask_yes_no_tk(title: str, message: str) -> bool:
    """Zeigt einen Tkinter-Ja/Nein-Dialog und gibt die Antwort zurück."""
    import tkinter as tk
    from tkinter import messagebox
    root = tk.Tk()
    root.withdraw()
    root.lift()
    root.attributes("-topmost", True)
    answer = messagebox.askyesno(title, message)
    root.destroy()
    return answer


def main_single():
    """Fragt den Aufnahme-Ordner ab und stellt eine Crop-Konfiguration sicher."""
    recording_dir = get_recording_dir()
    output_dir    = get_output_dir("yang", recording_dir)

    manager = CropManager(recording_dir, output_dir)
    config  = manager.ensure(_ask_yes_no_tk)

    print("\nCrop-Konfiguration:")
    for k, v in config.items():
        print(f"  {k}: {v}")


# ===========================================================================
# BATCH – B1: Crop-Bestätigung für alle 7 Aufnahmen (frueher confirm_crop_all.py)
# ===========================================================================

def _default_crop(recording_dir: Path, output_dir: Path) -> dict:
    """Gibt den Default-Crop (920×920, Bildmitte) zurück wenn kein Config existiert."""
    first = _find_first_tif(recording_dir)
    img = cv2.imread(str(first), cv2.IMREAD_COLOR)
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


def main_all():
    print("=" * 60)
    print("  B1 – Crop-Bestätigung für alle validen Aufnahmen (aufnahmen_registry.csv)")
    print("=" * 60)
    print(f"  crop_config.json: {paths.MASK_DIR / 'crop_config.json'}")
    print()

    registry = paths.load_aufnahmen_registry()
    valid_ids = sorted(kid for kid, row in registry.items() if row.get('valide') == 'True')

    results = {}
    for kurz_id in valid_ids:
        original_ordner = registry[kurz_id]['original_ordner']
        recording_dir = paths.AUFNAHMEN_DIR / original_ordner
        if not recording_dir.exists():
            print(f"\n  [FEHLT] {kurz_id} ({original_ordner})")
            results[kurz_id] = 'missing'
            continue
        try:
            results[kurz_id] = run_for_recording(recording_dir)
        except Exception as e:
            print(f"\n  [FEHLER] {kurz_id} ({original_ordner}): {e}")
            results[kurz_id] = 'error'

    print(f"\n{'='*60}")
    print("  Zusammenfassung:")
    print(f"{'='*60}")
    icons = {'confirmed': '✓', 'overridden': '→ Override', 'skipped': '⏭', 'missing': '✗', 'error': '!'}
    for kurz_id, status in results.items():
        print(f"  [{icons.get(status, status)}] {kurz_id}")

    n_ok = sum(1 for s in results.values() if s in ('confirmed', 'overridden'))
    print(f"\n  {n_ok}/{len(valid_ids)} Aufnahmen bestätigt/konfiguriert.")
    if n_ok == len(valid_ids):
        print("  B1 abgeschlossen. crop_config.json ist vollständig.")
    else:
        print("  Fehlende/übersprungene Aufnahmen erneut prüfen.")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("single", "all"):
        print("Usage: python -m kaefigdynamik.data.crop {single|all}")
        sys.exit(1)

    if sys.argv[1] == "single":
        main_single()
    else:
        main_all()
