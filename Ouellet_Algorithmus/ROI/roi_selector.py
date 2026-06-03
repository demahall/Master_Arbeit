"""
ROI-Selektor
================
Description:

Der Benutzer definiert mindestens 5 Punkten um den interessanten Kantenbereich.
Durch standard Ellipsenfit von OpenCV Bibliothek wird die Ellipse erstellt.
Der außeren und inneren Offset sind für kleinere und größere Ellipse mit gleicher Parameter.
Dadurch entsteht eine Ringmaske, wo innerhalb die Maske den aktiven Bereich ist.



Features:

Zoom   : Mausrad  ODER  Trackbar (beide gleichzeitig aktiv)
Pan    : WASD  (W=hoch, A=links, S=runter, D=rechts)
Punkt  : Linksklick
Undo   : Rechtsklick
Offset : +/-  (außen)   I/U  (innen)
Reset  : R
Speichern : Enter   (S ist für Pan reserviert!)
Abbruch   : ESC
"""

import sys
import json
import cv2
import numpy as np
from pathlib import Path
from typing import Callable, Optional, List, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# ROISelector – interaktive Ellipsen-Auswahl
# ─────────────────────────────────────────────────────────────────────────────

class ROISelector:
    MIN_PTS  = 5
    STEP     = 2
    ZOOM_FAC = 1.15
    ZOOM_MAX = 16.0
    ZOOM_MIN = 1.0

    C_PTS   = (220, 100,  50)
    C_OUTER = ( 50, 150, 255)
    C_INNER = ( 50, 210, 100)
    C_FIT   = (180, 180, 180)

    def __init__(self, image: np.ndarray, title: str = "ROI-Selektor"):
        self.src = (cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                    if image.ndim == 2 else image.copy())
        self.H, self.W = self.src.shape[:2]
        self.title = title

        s = min(860 / self.W, 860 / self.H, 1.0)
        self.dw = max(1, int(self.W * s))
        self.dh = max(1, int(self.H * s))

        self.zoom  = 1.0
        self.pan_x = 0
        self.pan_y = 0

        self.pts: List[Tuple[float, float]] = []
        self.fit: Optional[Tuple] = None

        self.off_out = 20
        self.off_in  = 20

        self._tb_updating = False   # verhindert Rekursion Trackbar↔Zoom

        self.result: Optional[dict] = None
        self.done   = False

    # ---------------------------------------------------------------- run
    def run(self) -> Optional[dict]:
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.title, self.dw, self.dh + 30)

        # Trackbar: Wert 10..160 → zoom 1.0x..16.0x  (Wert/10)
        cv2.createTrackbar("Zoom x10", self.title, 10, 160, self._on_tb)
        cv2.setMouseCallback(self.title, self._mouse)

        print(f"\nROI-Selektor  |  {self.W}×{self.H}px  →  Fenster {self.dw}×{self.dh}px")
        print("─"*52)
        print("  Linksklick        Punkt setzen")
        print("  Rechtsklick       Letzten Punkt löschen")
        print("  Mausrad           Zoom ein/aus")
        print("  Trackbar          Zoom (alternativ)")
        print("  W A S D           Bild verschieben (Pan)")
        print("  + / -             Außen-Offset ±2 px")
        print("  I / U             Innen-Offset ±2 px")
        print("  R                 Alles zurücksetzen")
        print("  Enter             Speichern & beenden")
        print("  ESC               Abbrechen")
        print("─"*52 + "\n")

        while not self.done:
            cv2.imshow(self.title, self._draw())
            k = cv2.waitKey(30) & 0xFF
            self._key(k)
            try:
                if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except Exception:
                break

        cv2.destroyAllWindows()
        return self.result

    # ------------------------------------------------------------ Trackbar
    def _on_tb(self, val):
        if self._tb_updating:
            return
        new_zoom = max(self.ZOOM_MIN, val / 10.0)
        self._zoom_to(new_zoom, cx_screen=self.dw//2, cy_screen=self.dh//2)

    def _sync_tb(self):
        """Trackbar-Position an aktuellen Zoom anpassen."""
        try:
            self._tb_updating = True
            cv2.setTrackbarPos("Zoom x10", self.title, int(round(self.zoom * 10)))
        except Exception:
            pass
        finally:
            self._tb_updating = False

    # ---------------------------------------------------------------- draw
    def _draw(self) -> np.ndarray:
        nw = max(1, int(self.W / self.zoom))
        nh = max(1, int(self.H / self.zoom))
        x0, y0 = self.pan_x, self.pan_y

        crop = self.src[y0:y0+nh, x0:x0+nw]
        vis  = cv2.resize(crop, (self.dw, self.dh),
                          interpolation=cv2.INTER_LINEAR)
        sx_sc = self.dw / nw
        sy_sc = self.dh / nh

        def i2s(ix, iy):
            return (int((ix - x0) * sx_sc),
                    int((iy - y0) * sy_sc))

        # Ellipsen
        if self.fit is not None:
            cx, cy, a, b, ang = self.fit
            scx, scy = i2s(cx, cy)
            def ell(da, db, col, t):
                sa = max(1, int((a+da)*sx_sc))
                sb = max(1, int((b+db)*sy_sc))
                cv2.ellipse(vis,(scx,scy),(sa,sb),ang,0,360,col,t,cv2.LINE_AA)
            ell(0, 0, self.C_FIT, 1)
            ell(+self.off_out, +self.off_out, self.C_OUTER, 2)
            ell(-self.off_in,  -self.off_in,  self.C_INNER, 2)
            cv2.drawMarker(vis,(scx,scy),self.C_FIT,
                           cv2.MARKER_CROSS,12,1,cv2.LINE_AA)

        # Punkte
        for px, py in self.pts:
            sx, sy = i2s(px, py)
            cv2.circle(vis,(sx,sy),5,self.C_PTS,-1,cv2.LINE_AA)
            cv2.circle(vis,(sx,sy),5,(255,255,255),1,cv2.LINE_AA)

        # Info-Overlay
        n  = len(self.pts)
        ok = n >= self.MIN_PTS and self.fit is not None
        msg = (f"{n}/{self.MIN_PTS} Punkte – klicken"
               if not ok else f"{n} Punkte  Fit OK  (Enter=Speichern)")
        ov = vis.copy()
        cv2.rectangle(ov,(2,2),(320,44),(20,20,20),-1)
        cv2.addWeighted(ov,0.6,vis,0.4,0,vis)
        cv2.putText(vis, msg, (6,18), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (80,230,80) if ok else (80,160,255), 1)
        cv2.putText(vis,
                    f"Zoom {self.zoom:.1f}x   +{self.off_out} / −{self.off_in} px  "
                    f"  pan:({self.pan_x},{self.pan_y})",
                    (6,36), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180,180,180), 1)
        return vis

    # ---------------------------------------------------- Koordinaten
    def _s2i(self, sx, sy):
        nw = max(1, int(self.W / self.zoom))
        nh = max(1, int(self.H / self.zoom))
        return (sx / self.dw * nw + self.pan_x,
                sy / self.dh * nh + self.pan_y)

    def _clamp(self):
        nw = max(1, int(self.W / self.zoom))
        nh = max(1, int(self.H / self.zoom))
        self.pan_x = int(np.clip(self.pan_x, 0, max(0, self.W - nw)))
        self.pan_y = int(np.clip(self.pan_y, 0, max(0, self.H - nh)))

    def _zoom_to(self, new_zoom: float, cx_screen: int, cy_screen: int):
        """Zoom auf new_zoom, Anker = Bildpunkt unter (cx_screen, cy_screen)."""
        ix, iy = self._s2i(cx_screen, cy_screen)
        self.zoom = float(np.clip(new_zoom, self.ZOOM_MIN, self.ZOOM_MAX))
        nw = max(1, int(self.W / self.zoom))
        nh = max(1, int(self.H / self.zoom))
        self.pan_x = int(ix - cx_screen / self.dw * nw)
        self.pan_y = int(iy - cy_screen / self.dh * nh)
        self._clamp()

    # ------------------------------------------------------ Fit
    def _refit(self):
        if len(self.pts) < self.MIN_PTS:
            self.fit = None; return
        try:
            arr = np.array(self.pts, np.float32).reshape(-1,1,2)
            (cx,cy),(w,h),ang = cv2.fitEllipse(arr)
            a,b = w/2, h/2
            if a < b: a,b,ang = b,a,(ang+90)%180
            self.fit = (float(cx),float(cy),a,b,float(ang))
        except Exception:
            self.fit = None

    # ------------------------------------------------------ Maus
    def _mouse(self, ev, x, y, flags, _):
        # Mausrad-Zoom (beide Richtungen)
        if ev == cv2.EVENT_MOUSEWHEEL:
            delta = flags   # positiv = rauf = rein
            fac   = self.ZOOM_FAC if delta > 0 else 1.0 / self.ZOOM_FAC
            self._zoom_to(self.zoom * fac, x, y)
            self._sync_tb()

        # Linksklick → Punkt
        elif ev == cv2.EVENT_LBUTTONDOWN:
            ix, iy = self._s2i(x, y)
            self.pts.append((ix, iy))
            self._refit()

        # Rechtsklick → Undo
        elif ev == cv2.EVENT_RBUTTONDOWN:
            if self.pts:
                self.pts.pop()
                self._refit()

    # ------------------------------------------------------ Tastatur
    def _key(self, k):
        pan_step = max(5, int(40 / self.zoom))

        if   k == 27:    self.done = True              # ESC
        elif k == 13:    self._save()                  # Enter

        # Pan: WASD  (S = runter, kein Konflikt mehr mit Speichern)
        elif k == ord('w'): self.pan_y -= pan_step; self._clamp()
        elif k == ord('a'): self.pan_x -= pan_step; self._clamp()
        elif k == ord('s'): self.pan_y += pan_step; self._clamp()
        elif k == ord('d'): self.pan_x += pan_step; self._clamp()

        # Zoom mit Tasten (zusätzlich)
        elif k == ord('+'): self._zoom_to(self.zoom*self.ZOOM_FAC,
                                          self.dw//2, self.dh//2); self._sync_tb()
        elif k == ord('-'): self._zoom_to(self.zoom/self.ZOOM_FAC,
                                          self.dw//2, self.dh//2); self._sync_tb()

        # Offset
        elif k == ord('i') or k == ord('I'): self.off_in += self.STEP
        elif k == ord('u') or k == ord('U'):
            self.off_in = max(self.STEP, self.off_in - self.STEP)

        # Außen-Offset mit ö/Ö (da + manchmal belegt)
        elif k == ord('o') or k == ord('O'): self.off_out += self.STEP
        elif k == ord('p') or k == ord('P'):
            self.off_out = max(self.STEP, self.off_out - self.STEP)

        # Reset
        elif k == ord('r'):
            self.pts.clear(); self.fit = None
            self.zoom = 1.0; self.pan_x = 0; self.pan_y = 0
            self._sync_tb()

    # ------------------------------------------------------ Speichern
    def _save(self):
        if self.fit is None:
            print(f"Bitte erst {self.MIN_PTS} Punkte setzen."); return
        cx, cy, a, b, ang = self.fit
        self.result = dict(
            ellipse_fit  = self.fit,
            offset_outer = self.off_out,
            offset_inner = self.off_in,
            points       = list(self.pts),
        )
        print(f"\nFit:  cx={cx:.1f}  cy={cy:.1f}  a={a:.1f}  b={b:.1f}  θ={ang:.1f}°")
        print(f"Ring: außen+{self.off_out}px  innen-{self.off_in}px\n")
        self.done = True


def select_roi(image: np.ndarray) -> Optional[dict]:
    return ROISelector(image).run()


# ─────────────────────────────────────────────────────────────────────────────
# ROIManager – Cache-Verwaltung und geführte ROI-Selektion
# ─────────────────────────────────────────────────────────────────────────────

class ROIManager:
    """
    Kapselt die gesamte ROI-Logik: Cache laden/speichern und interaktive
    Selektion. Wird von run.py über ``ensure()`` aufgerufen.

    Parameters
    ----------
    folder   : Quellordner der Bilddaten.
    out_base : Ausgabeordner (hier wird der Cache abgelegt).
    """

    TIF_PATTERN_PRIMARY  = "Y Camera*.tif"
    TIF_PATTERN_FALLBACK = "*.tif"

    def __init__(self, folder: Path, out_base: Path) -> None:
        self.folder   = folder
        self.out_base = out_base

    # ---------------------------------------------------------------- Pfad
    @property
    def cache_path(self) -> Path:
        return self.out_base / f"{self.folder.name}_roi_cache.json"

    # ------------------------------------------------------------ Speichern
    def save(self, cache: dict) -> None:
        """Serialisiert cache (mit outer_ring_roi, bearing_cage_roi, outer_ring_result) als JSON."""
        def _serialize_roi(roi: dict) -> dict:
            d = roi.copy()
            d["ellipse_fit"] = list(d["ellipse_fit"])
            d["points"]      = [list(p) for p in d["points"]]
            return d

        data = {
            "outer_ring_roi":    _serialize_roi(cache["outer_ring_roi"]),
            "bearing_cage_roi":  _serialize_roi(cache["bearing_cage_roi"]),
            "outer_ring_result": cache["outer_ring_result"],
        }
        with open(self.cache_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"ROI gespeichert: {self.cache_path}")

    # -------------------------------------------------------------- Laden
    def load(self) -> dict:
        """Liest den Cache und stellt Typen wieder her."""
        with open(self.cache_path) as f:
            data = json.load(f)

        def _restore_roi(roi: dict) -> dict:
            roi["ellipse_fit"] = tuple(roi["ellipse_fit"])
            roi["points"]      = [tuple(p) for p in roi["points"]]
            return roi

        data["outer_ring_roi"]   = _restore_roi(data["outer_ring_roi"])
        data["bearing_cage_roi"] = _restore_roi(data["bearing_cage_roi"])
        return data

    # ------------------------------------------------------------ Hauptflow
    def ensure(self, ask_yes_no: Callable[[str, str], bool]) -> None:
        """
        Stellt sicher, dass eine gültige ROI-Konfiguration vorliegt.

        Falls ein Cache existiert, fragt die Methode via ``ask_yes_no``
        ob er wiederverwendet werden soll. Andernfalls wird der interaktive
        ROISelector geöffnet und das Ergebnis gespeichert.

        Parameters
        ----------
        ask_yes_no : Callable(title, message) → bool
            Plattformspezifischer Dialog (wird von run.py übergeben, damit
            ROIManager kein tkinter importieren muss).
        """
        if self.cache_path.exists():
            try:
                cached = self.load()
                has_all = all(k in cached for k in
                              ('outer_ring_roi', 'bearing_cage_roi', 'outer_ring_result'))
            except Exception:
                has_all = False

            if has_all:
                use_existing = ask_yes_no(
                    title="ROI-Konfiguration gefunden",
                    message=(
                        f"Für den Ordner '{self.folder.name}' existiert bereits eine "
                        f"ROI-Konfiguration:\n\n"
                        f"{self.cache_path.name}\n\n"
                        f"Möchtest du diese verwenden?\n\n"
                        f"JA   → Vorhandene ROI laden\n"
                        f"NEIN → ROI neu definieren (erstes Bild öffnen)"
                    )
                )
                if use_existing:
                    self._print_loaded(cached)
                    return

        self._run_selector()

    # ------------------------------------------------------- interne Helfer
    def _run_selector(self) -> None:
        """Öffnet den ROISelector zweimal (Außenring, dann Käfig) und erkennt den Außenring."""
        first_img_path = self._find_first_tif()
        print(f"\nErstes Bild: {first_img_path.name}")

        img = cv2.imread(str(first_img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"Bild konnte nicht geladen werden: {first_img_path}")

        print("\nSchritt 1/2: Außenring-ROI")
        print("  → Mindestens 5 Punkte auf Außenring-Innenkante klicken")
        print("  → Offset mit +/- und I/U anpassen")
        print("  → Enter zum Bestätigen")
        outer_roi = ROISelector(img, title="Außenring-ROI (Schritt 1/2)").run()
        if outer_roi is None:
            print("ROI-Selektor abgebrochen. Programm wird beendet.")
            sys.exit(0)

        print("\nSchritt 2/2: Käfig-Außenkante-ROI")
        print("  → Mindestens 5 Punkte auf Käfig-Außenkante klicken")
        print("  → Offset mit +/- und I/U anpassen")
        print("  → Enter zum Bestätigen")
        cage_roi = ROISelector(img, title="Käfig-ROI (Schritt 2/2)").run()
        if cage_roi is None:
            print("ROI-Selektor abgebrochen. Programm wird beendet.")
            sys.exit(0)

        print("\nErkenne Außenring auf erstem Bild ...")
        outer_result = self._detect_outer_ring(img, outer_roi)
        print(f"  Außenring: x={outer_result['x']:.1f}  y={outer_result['y']:.1f}  "
              f"a={outer_result['a']:.1f}  b={outer_result['b']:.1f}  "
              f"θ={outer_result['angle_deg']:.1f}°")

        self.save({
            'outer_ring_roi':    outer_roi,
            'bearing_cage_roi':  cage_roi,
            'outer_ring_result': outer_result,
        })
        print("ROI abgespeichert.")

    def _detect_outer_ring(self, image: np.ndarray, outer_roi: dict) -> dict:
        """Führt den Ouellet-Fit einmalig auf dem Außenring durch (erstes Bild)."""
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

        from Ouellet_Algorithmus.ROI.roi_auto import (
            create_ring_mask, bounding_box, compute_auto_mask)
        from Ouellet_Algorithmus.Detector.detector import OuelletEllipseDetector

        cx, cy, a, b, ang = outer_roi['ellipse_fit']
        coarse_mask = create_ring_mask(
            image.shape, cx, cy, a, b, ang,
            outer_roi['offset_outer'], outer_roi['offset_inner'],
        )
        x, y, w, h = bounding_box(coarse_mask)
        crop        = image[y:y+h, x:x+w]
        coarse_crop = coarse_mask[y:y+h, x:x+w]

        fine_mask, _ = compute_auto_mask(crop, coarse_crop)
        result = OuelletEllipseDetector().fit(crop, mask=fine_mask)

        return {
            'x':         round(result.x_center + x, 4),
            'y':         round(result.y_center + y, 4),
            'a':         round(result.a, 4),
            'b':         round(result.b, 4),
            'angle_deg': round(result.angle_deg, 4),
        }

    def _find_first_tif(self) -> Path:
        """Gibt das erste TIF-Bild im Quellordner zurück (nach Name sortiert)."""
        files = sorted(self.folder.glob(self.TIF_PATTERN_PRIMARY))
        if not files:
            files = sorted(self.folder.glob(self.TIF_PATTERN_FALLBACK))
        if not files:
            raise FileNotFoundError(f"Keine .tif-Dateien in {self.folder}")
        return files[0]

    @staticmethod
    def _print_loaded(cache: dict) -> None:
        for key, label in [('outer_ring_roi', 'Außenring'), ('bearing_cage_roi', 'Käfig')]:
            roi = cache[key]
            cx, cy, a, b, ang = roi["ellipse_fit"]
            print(f"  [{label}]  cx={cx:.1f}  cy={cy:.1f}  "
                  f"a={a:.1f}  b={b:.1f}  θ={ang:.1f}°")
            print(f"  Offset außen: +{roi['offset_outer']}px  "
                  f"innen: -{roi['offset_inner']}px")
        r = cache['outer_ring_result']
        print(f"  [Außenring-Ergebnis]  x={r['x']:.1f}  y={r['y']:.1f}  "
              f"a={r['a']:.1f}  b={r['b']:.1f}  θ={r['angle_deg']:.1f}°")


# ─────────────────────────────────────────────────────────────────────────────
# Standalone-Aufruf
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    img = cv2.imread(sys.argv[1]) if len(sys.argv) > 1 else None
    if img is None:
        print("Verwendung: python roi_selector.py <bild>")
        sys.exit(1)
    r = select_roi(img)
    if r:
        print(r)