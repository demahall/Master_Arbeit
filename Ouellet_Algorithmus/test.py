"""
test.py – Interaktive Einzelbild-Visualisierung (Entry Point)
==============================================================
GUI-Ablauf:
  1. TIF-Bild und ROI-Cache per Dateidialog auswählen
  2. Gewünschte Visualisierungen per Checkbox markieren
  3. „Ausführen" startet die gewählten Plots sequenziell

Gruppen:
  Preprocessing
    • Außenring ROI Analyse   → show_roi_steps(img, outer_roi)
    • Käfig ROI Analyse       → show_roi_steps(img, cage_roi)

  Operator – Käfig
    • Gradienten              → show_gradient(gray, mask, cage_roi)
    • Gewichtete Tangenten    → show_weighted_tangenten_linien(gray, result, mask)
    • Residuen                → show_residuals(gray, result, mask)

  Operator-Visualisierungen erfordern einen Detektor-Lauf; dieser
  wird einmalig vor dem ersten Operator-Plot durchgeführt.
"""

import sys
import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from Ouellet_Algorithmus.Visualisierung.visualisierung_test import (
    show_roi_steps,
    show_gradient,
    show_weighted_tangenten_linien,
    show_residuals,
)
from Ouellet_Algorithmus.ROI.roi_auto import create_ring_mask, bounding_box, compute_auto_mask
from Ouellet_Algorithmus.Detector.detector import OuelletEllipseDetector


# ─── Hilfsfunktionen ──────────────────────────────────────────────────────────

def _restore_roi(roi: dict) -> dict:
    roi["ellipse_fit"] = tuple(roi["ellipse_fit"])
    roi["points"]      = [tuple(p) for p in roi["points"]]
    return roi


# ─── GUI ──────────────────────────────────────────────────────────────────────

class VisuApp(tk.Tk):

    _PAD = dict(padx=12, pady=5)

    def __init__(self):
        super().__init__()
        self.title("Ouellet – Einzelbild-Visualisierung")
        self.resizable(False, False)
        self._build_ui()

    # ── Layout ────────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.columnconfigure(0, weight=1)

        # Datei-Auswahl
        frm_files = ttk.LabelFrame(self, text="Eingabe", padding=10)
        frm_files.grid(row=0, column=0, sticky="ew", **self._PAD)
        frm_files.columnconfigure(1, weight=1)

        self._var_tif = tk.StringVar()
        self._var_roi = tk.StringVar()

        for row, (label, var, cmd) in enumerate([
            ("TIF-Bild:",  self._var_tif, self._pick_tif),
            ("ROI-Cache:", self._var_roi, self._pick_roi),
        ]):
            ttk.Label(frm_files, text=label).grid(row=row, column=0, sticky="w", padx=(0, 6))
            ttk.Entry(frm_files, textvariable=var, width=52).grid(row=row, column=1, sticky="ew")
            ttk.Button(frm_files, text="Öffnen …", command=cmd).grid(row=row, column=2, padx=(6, 0))

        # Checkboxen
        frm_chk = ttk.Frame(self, padding=(12, 4, 12, 4))
        frm_chk.grid(row=1, column=0, sticky="ew")

        # Preprocessing
        ttk.Label(frm_chk, text="Preprocessing",
                  font=("TkDefaultFont", 10, "bold")).grid(
            row=0, column=0, sticky="w", pady=(4, 2))

        self._v_outer_roi = tk.BooleanVar()
        self._v_cage_roi  = tk.BooleanVar()

        ttk.Checkbutton(frm_chk, text="Außenring ROI Analyse",
                        variable=self._v_outer_roi).grid(row=1, column=0, sticky="w", padx=18)
        ttk.Checkbutton(frm_chk, text="Käfig ROI Analyse",
                        variable=self._v_cage_roi).grid(row=2, column=0, sticky="w", padx=18)

        ttk.Separator(frm_chk, orient="horizontal").grid(
            row=3, column=0, sticky="ew", pady=8)

        # Operator
        ttk.Label(frm_chk, text="Operator – Käfig",
                  font=("TkDefaultFont", 10, "bold")).grid(
            row=4, column=0, sticky="w", pady=(0, 2))

        self._v_gradient  = tk.BooleanVar()
        self._v_tangenten = tk.BooleanVar()
        self._v_residuen  = tk.BooleanVar()

        ttk.Checkbutton(frm_chk, text="Gradienten",
                        variable=self._v_gradient).grid(row=5, column=0, sticky="w", padx=18)
        ttk.Checkbutton(frm_chk, text="Gewichtete Tangentiallinien",
                        variable=self._v_tangenten).grid(row=6, column=0, sticky="w", padx=18)
        ttk.Checkbutton(frm_chk, text="Residuen",
                        variable=self._v_residuen).grid(row=7, column=0, sticky="w", padx=18)

        # Status + Button
        ttk.Separator(self, orient="horizontal").grid(row=2, column=0, sticky="ew", padx=12)

        self._lbl_status = tk.Label(self, text="", fg="gray", anchor="w")
        self._lbl_status.grid(row=3, column=0, sticky="ew", padx=12, pady=(4, 0))

        ttk.Button(self, text="Ausführen", command=self._run,
                   style="Accent.TButton").grid(row=4, column=0, pady=(4, 12))

    # ── Dateidialoge ──────────────────────────────────────────────────────────

    def _pick_tif(self):
        p = filedialog.askopenfilename(
            title="TIF-Bild auswählen",
            filetypes=[("TIFF-Bilder", "*.tif *.tiff"), ("Alle Dateien", "*.*")])
        if p:
            self._var_tif.set(p)

    def _pick_roi(self):
        p = filedialog.askopenfilename(
            title="ROI-Cache auswählen  (*_roi_cache.json)",
            filetypes=[("JSON-Dateien", "*.json"), ("Alle Dateien", "*.*")])
        if p:
            self._var_roi.set(p)

    # ── Ausführen ─────────────────────────────────────────────────────────────

    def _run(self):
        tif_path = self._var_tif.get().strip()
        roi_path = self._var_roi.get().strip()

        if not tif_path or not roi_path:
            self._status("Bitte TIF-Bild und ROI-Cache auswählen.", error=True)
            return

        selected_any = any([
            self._v_outer_roi.get(), self._v_cage_roi.get(),
            self._v_gradient.get(), self._v_tangenten.get(), self._v_residuen.get(),
        ])
        if not selected_any:
            self._status("Keine Visualisierung ausgewählt.", error=True)
            return

        # ── Daten laden ───────────────────────────────────────────────────
        img_bgr = cv2.imread(tif_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            self._status(f"Bild nicht lesbar: {Path(tif_path).name}", error=True)
            return

        try:
            with open(roi_path) as f:
                cache = json.load(f)
            cage_roi  = _restore_roi(cache["bearing_cage_roi"])
            outer_roi = _restore_roi(cache["outer_ring_roi"])
        except Exception as e:
            self._status(f"JSON-Fehler: {e}", error=True)
            return

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # ── Operator-Vorberechnung (einmalig, nur wenn nötig) ─────────────
        need_operator = (self._v_gradient.get() or
                         self._v_tangenten.get() or
                         self._v_residuen.get())
        result, crop, fine_mask = None, None, None

        if need_operator:
            self._status("Detektor läuft …", error=False)
            self.update_idletasks()

            cx, cy, a, b, ang = cage_roi["ellipse_fit"]
            coarse_mask = create_ring_mask(
                gray.shape, cx, cy, a, b, ang,
                cage_roi["offset_outer"], cage_roi["offset_inner"])

            x0, y0, w_box, h_box = bounding_box(coarse_mask)
            crop        = gray[y0:y0 + h_box, x0:x0 + w_box]
            coarse_crop = coarse_mask[y0:y0 + h_box, x0:x0 + w_box]
            fine_mask, _ = compute_auto_mask(crop, coarse_crop)

            try:
                result = OuelletEllipseDetector().fit(crop, mask=fine_mask)
            except Exception as e:
                self._status(f"Detektor-Fehler: {e}", error=True)
                return

        # ── Visualisierungen sequenziell ausführen ────────────────────────
        self.withdraw()
        try:
            if self._v_outer_roi.get():
                show_roi_steps(img_bgr, outer_roi)

            if self._v_cage_roi.get():
                show_roi_steps(img_bgr, cage_roi)

            if self._v_gradient.get():
                show_gradient(crop, fine_mask, result)

            if self._v_tangenten.get():
                show_weighted_tangenten_linien(crop, result, fine_mask)

            if self._v_residuen.get():
                show_residuals(crop, result, fine_mask)

        except Exception as e:
            messagebox.showerror("Fehler", str(e))
        finally:
            self.deiconify()

        self._status("Fertig.", error=False)

    # ── Hilfsmethoden ─────────────────────────────────────────────────────────

    def _status(self, msg: str, error: bool):
        self._lbl_status.config(text=msg, fg="red" if error else "green")


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = VisuApp()
    app.mainloop()
