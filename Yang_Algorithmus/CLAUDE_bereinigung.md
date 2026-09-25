# CLAUDE_BEREINIGUNG.md – Dokumentations-Bereinigung

## Ziel

Alle `.py`-Dateien im Projekt sauber dokumentieren für die Übergabe
an Christiane Melzer (Betreuerin). Jemand der den Code nicht geschrieben
hat, muss ihn anhand der Dokumentation verstehen können.

---

## Aktive Pipeline (Mixed-Ansatz)

Die folgenden 8 Schritte bilden die aktuelle Pipeline
von "Neue Aufnahme" bis "Ellipsenparameter-CSV":

| Step | Datei | Zweck |
|------|-------|-------|
| 1/8 | `build_registry.py` | Neue Aufnahme in `aufnahmen_registry.csv` aufnehmen |
| 2/8 | `validate_mat.py` | `.mat` validieren, Spalte `valide` füllen |
| 3/8 | `Yang_Algorithmus/tools/crop_selector.py` | Crop-Box festlegen → `crop_config.json` (nur bei Bedarf) |
| 4/8 | `run_mixed_apmt.py materialize` | 4-Wege-Split erzeugen → `split_dir/` + `split_manifest.csv` |
| 5/8 | `run_mixed_apmt.py train` | APMT-Training → Checkpoint `best_model.pt` |
| 6/8 | `run_mixed_apmt.py train-supervised` | Supervised-Training → Checkpoint `best_model.pt` |
| 7/8 | `run_apmt_eval.py --method apmt` | APMT-Checkpoint auswerten → `*_apmt_run{k}_perframe.csv` |
| 8/8 | `run_apmt_eval.py --method sup` | Supervised-Checkpoint auswerten → `*_sup_run{k}_perframe.csv` |

Endpunkt (Schritt 7+8): Ellipsenparameter + Mittelpunkt pro Frame als CSV.

---

## Allgemeine Regeln

### Was entfernt wird

- Alle Kommentare die auf `CLAUDE.md`, `claude_log.md` oder `DD#`-Nummern verweisen
- Alle auskommentierten Code-Blöcke die nicht mehr gebraucht werden

### Was NICHT angefasst wird

- **Keine Logik ändern** – keine Variablennamen, keine Imports, kein funktionaler Code
- **Keine Type Hints einfügen** in Funktionssignaturen
- **Inline-Kommentare die Logik erklären beibehalten** (z.B. `# bilateral strip per Cheng et al.`)
- **Keine neuen Funktionen, Imports oder Variablen einführen**

---

## Dokumentations-Schema

### 1. Module-Docstring (ganz oben, vor den Imports)

```python
"""Kurzbeschreibung in einem Satz.

Ausführlichere Beschreibung in 2–3 Sätzen: was das Skript tut,
welche Inputs es erwartet, welche Outputs es erzeugt.

Pipeline step X/8: [Einordnung in der Pipeline – nur bei den
8 Pipeline-Skripten aus der Tabelle oben. Bei Utilities und
Standalone-Skripten diese Zeile weglassen.]

[Bei Skripten mit `if __name__ == "__main__"` und Argumenten:]
Usage
-----
    python skriptname.py --arg1 wert1 --arg2 wert2

Author: Danil Almahalli
Date: September 2026
"""
```

### 2. Klassen-Docstring

```python
class MeinModel:
    """Kurzbeschreibung der Klasse.

    Ausführlichere Beschreibung was die Klasse repräsentiert.

    Attributes
    ----------
    encoder : torch.nn.Module
        SAM-basierter Feature-Encoder.
    threshold : float
        Konfidenz-Schwellwert für Pseudo-Labels.
    """
```

### 3. Funktions-/Methoden-Docstring (NumPy-Style)

```python
def compute_centroid_deviation(pred_mask, ref_params, px_to_mm):
    """Compute Euclidean centroid deviation between predicted and reference ellipse.

    Parameters
    ----------
    pred_mask : np.ndarray, shape (H, W)
        Binary segmentation mask from Yang pipeline.
    ref_params : np.ndarray, shape (5,)
        Holland reference ellipse parameters [cx, cy, a, b, theta].
    px_to_mm : float
        Pixel-to-millimeter conversion factor.

    Returns
    -------
    deviation : float
        Euclidean centroid deviation in mm.

    Raises
    ------
    ValueError
        If pred_mask contains no foreground pixels.
    """
```

**Regeln für Docstrings:**
- `Parameters`: Name, Typ, Shape (wo relevant), Beschreibung
- `Returns`: Name, Typ, Shape (wo relevant), Beschreibung
- `Raises`: Nur wenn explizite Exceptions geworfen werden
- Shape-Angaben bei allen NumPy-Arrays und Torch-Tensoren
- Datentyp immer angeben (auch bei `str`, `int`, `bool`, `Path`)

---

## Sonderbehandlung nach Kategorie

### Pipeline-Skripte (Schritt 1–8)

- Module-Docstring **mit** `Pipeline step X/8`-Einordnung
- Bei `run_mixed_apmt.py`: drei Subcommands (`materialize`, `train`,
  `train-supervised`) einzeln im Module-Docstring und Usage dokumentieren
- Bei `run_apmt_eval.py`: beide `--method`-Varianten dokumentieren

### Utility/Helper-Module

- Module-Docstring **ohne** Pipeline-Step, aber mit Hinweis
  welche Skripte dieses Modul importieren (z.B. "Imported by
  run_mixed_apmt.py, run_apmt_eval.py, and training loops.")
- Jede public Funktion/Klasse dokumentieren
- Private Funktionen (`_helper()`) nur wenn nicht selbsterklärend

### Standalone-Skripte (Diagnostik/Visualisierung)

- Module-Docstring **ohne** Pipeline-Step
- Usage-Beispiel mit konkretem Aufruf wenn `__main__`-Block existiert

### Legacy-Skripte (Transfer-Pfad, Abschnitt C)

Betrifft: `mask_generator.py`, `run.py` (Yang_Algorithmus/),
`build_target_test_manifests.py`, `mittelpunkt_csv.py`, `run_yang_eval.py`

- Sauber dokumentieren wie alle anderen Dateien
- Zusätzlich im Module-Docstring einen Deprecation-Hinweis:

```python
"""[Beschreibung].

.. deprecated::
    Legacy transfer pipeline (A–G). Replaced by the mixed-approach
    pipeline (run_mixed_apmt.py + run_apmt_eval.py). Retained for
    reference only.

Author: Danil Almahalli
Date: September 2026
"""
```

---

## Bekannte Bugs – beim Bereinigen mitfixen

1. **`Yang_Algorithmus/tools/visualisierung.py`**: referenziert `cfg.seed`,
   das in `TrainConfig` nicht existiert – heißt dort `split_seed`. Korrigieren.

2. **`Validierung/validierung_drei_methoden.py`**: interner Docstring-Name
   ist `"validierung.py"` – mit dem tatsächlichen Dateinamen
   `validierung_drei_methoden.py` ersetzen.

---

## Arbeitsweise

Datei für Datei bearbeiten, nicht alle auf einmal.
Empfohlene Reihenfolge:

1. **Pipeline-Skripte** (Schritt 1–8) – die wichtigsten zuerst
2. **Utility/Helper-Module** – `paths.py`, `datensplit.py`, `mat_loader/`, etc.
3. **Standalone-Skripte** – Diagnostik, Visualisierung, Verifikation
4. **Legacy-Skripte** – mit Deprecation-Hinweis

Nach jeder Datei: kurz prüfen ob Logik unverändert ist und
Docstrings vollständig sind.