"""
mat_to_csv.py – Holland-Parameter aus .mat extrahieren → CSV speichern
=======================================================================
Masterarbeit – Danil Almahalli, TU Darmstadt PTW

Ablauf:
    1. evalParam.mat auswählen
    2. Struktur wird im Terminal ausgegeben (explore_mat)
    3. Holland-Parameter werden geladen (load_mat)
    4. Ergebnis-CSV auswählen (enthält Bildnamen)
    5. Zusammengeführte CSV wird gespeichert

Ausgabe-CSV Spalten:
    image_id   – Bildname aus der Ergebnis-CSV (Spalte 'filename')
    cx_inner   – xCenter von cageNewtonInner
    cy_inner   – yCenter von cageNewtonInner
    r_inner    – radius  von cageNewtonInner
    cx_outer   – xCenter von cageNewtonOuter
    cy_outer   – yCenter von cageNewtonOuter
    r_outer    – radius  von cageNewtonOuter

Verwendung:
    python mat_to_csv.py
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd

from mat_loader import explore_mat, load_mat, close_mat


# ===========================================================================
# AUSGABEPFAD ableiten
# ===========================================================================

#HARDCODE BITTE ANPASSEN!!
OUTPUT_DIR = "/Users/buayaguruun21/PycharmProjects/almahalli_thesis/" \
             "Yang_Algorithmus/Mask_Generator/Eingabebild"


def make_output_path(csv_path):
    """
    Leitet Ausgabepfad aus Eingabe-CSV ab.

    Beispiel:
        .../FAG_S_6k_1.3PL_Air_rattle_001_OK_ergebnisse.csv
        → .../FAG_S_6k_1.3PL_Air_rattle_001_OK_eingabe_bilddateien.csv
    """
    base     = os.path.basename(csv_path)
    stem     = os.path.splitext(base)[0]
    stem_new = stem.replace("_ergebnisse", "")
    out_name = stem_new + "_eingabe_bilddateien.csv"
    return os.path.join(OUTPUT_DIR, out_name)


# ===========================================================================
# HAUPTFUNKTION
# ===========================================================================

def run(mat_path, csv_path):
    # -- Schritt 1: Struktur ausgeben --
    print("\n" + "=" * 60)
    print("SCHRITT 1 – Struktur der .mat Datei:")
    explore_mat(mat_path)          # gibt Baum im Terminal aus

    # -- Schritt 2: Parameter laden --
    print("\nSCHRITT 2 – Lade Holland-Parameter...")
    mat = load_mat(mat_path)
    n_mat = len(mat["outer_xCenter"])
    print(f"  → {n_mat} Frames geladen")
    print(f"  Felder: outer_xCenter, outer_yCenter, outer_radius, "
          f"inner_xCenter, inner_yCenter, inner_radius")
    print(f"  xBearingCenter = {mat['xBearingCenter']}")
    print(f"  yBearingCenter = {mat['yBearingCenter']}")

    # -- Schritt 3: CSV laden und sortieren --
    print(f"\nSCHRITT 3 – Lade CSV: {os.path.basename(csv_path)}")
    csv_df = pd.read_csv(csv_path)

    if "filename" not in csv_df.columns:
        raise ValueError(
            f"Spalte 'filename' nicht in CSV gefunden.\n"
            f"Vorhandene Spalten: {list(csv_df.columns)}"
        )

    csv_df = csv_df.iloc[
        pd.MultiIndex.from_arrays(
            [
                csv_df["filename"].str.contains("-"),
                csv_df["filename"]
                    .str.extract(r"(\d+)", expand=False)
                    .astype(int),
            ]
        ).argsort()
    ]
    n_csv = len(csv_df)
    print(f"  → {n_csv} Zeilen")

    # -- Schritt 4: Zusammenführen und speichern --
    n = min(n_mat, n_csv)
    if n_mat != n_csv:
        print(f"  ⚠  Längen unterschiedlich: mat={n_mat}, csv={n_csv} → nehme min={n}")

    df_out = pd.DataFrame({
        "image_id": csv_df["filename"].values[:n],
        "cx_inner": mat["inner_xCenter"][:n],
        "cy_inner": mat["inner_yCenter"][:n],
        "r_inner":  mat["inner_radius"][:n],
        "cx_outer": mat["outer_xCenter"][:n],
        "cy_outer": mat["outer_yCenter"][:n],
        "r_outer":  mat["outer_radius"][:n],
    })

    out_path = make_output_path(csv_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_out.to_csv(out_path, index=False, float_format="%.6f")

    print(f"\n✓ Gespeichert: {out_path}")
    print(f"  {n} Zeilen, Spalten: {list(df_out.columns)}")
    print(f"\nErste 3 Zeilen:")
    print(df_out.head(3).to_string())

    close_mat(mat)  # h5py Datei schließen (edge masks nicht benötigt)
    return out_path


# ===========================================================================
# GUI – Dateiauswahl
# ===========================================================================

def main():
    root = tk.Tk()
    root.withdraw()

    messagebox.showinfo(
        "mat_to_csv",
        "Schritt 1: Holland .mat Datei auswählen\n"
        "Schritt 2: Ergebnis-CSV auswählen\n\n"
        "Die Ausgabe-CSV wird automatisch gespeichert.\n"
        "Die vollständige .mat Struktur erscheint im Terminal.",
    )

    mat_path = filedialog.askopenfilename(
        title="Holland .mat Datei auswählen",
        filetypes=[("MATLAB Dateien", "*.mat"), ("Alle Dateien", "*.*")],
    )
    if not mat_path:
        print("Abgebrochen.")
        return

    csv_path = filedialog.askopenfilename(
        title="Ergebnis-CSV auswählen (*_ergebnisse.csv)",
        filetypes=[("CSV Dateien", "*.csv"), ("Alle Dateien", "*.*")],
    )
    if not csv_path:
        print("Abgebrochen.")
        return

    try:
        out = run(mat_path, csv_path)
        messagebox.showinfo("Fertig", f"CSV gespeichert:\n{out}")
    except Exception as e:
        messagebox.showerror("Fehler", str(e))
        raise


if __name__ == "__main__":
    main()