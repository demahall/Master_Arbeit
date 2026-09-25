**TODO-Liste**

-  T-PLOT-10: Polarkoordinaten-Plot der Außenkontur in analyze_inference_ellipsefit.py (Supervised vs. APMT, TP/FP/FN, Holland-Referenz, 5-px-Bänder)
- T-PLOT-11: (ZURÜCKGESTELLT) Validierung cv2.ellipseDirect() auf Holland-Referenzmaske — euklidischer Mittelpunktabstand

### T-PLOT-10: Polarkoordinaten-Plot Außenkontur (Kap. 5.3)
**Status:** Pending
**Problem:** Kapitel 5.3 braucht eine visuelle Argumentation, warum APMT trotz
niedrigerem Boundary IoU bessere Centroid Deviation liefert. Die Konturregularität
und Ellipsenförmigkeit der Segmentierungsmaske muss direkt vergleichbar dargestellt werden.

**Task:** Erweiterung von `analyze_inference_ellipsefit.py`:
1. Fensterdialog: Nutzer wählt Recording, Modell (Supervised/APMT), Seed, Frame
2. Lade Segmentierungsmaske (Vorhersage) und Referenzmaske (aus Holland-Ellipsenparametern)
3. Bestimme Holland-Ellipsenmittelpunkt als Polarkoordinaten-Ursprung
4. Für θ = 0°..359° (1°-Schritte):
   - Ziehe Strahl vom Mittelpunkt
   - Bestimme Holland-Außenellipsen-Radius r_Holland(θ) analytisch
   - Erfasse Segmentierungspixel im Ausschnitt r_Holland(θ) ± 10 px
   - Klassifiziere Pixel als TP / FP / FN (Vergleich Vorhersage- vs. Referenzmaske)
5. Plot-Elemente:
   - Farbcodierte Fläche: TP (grün), FP (rot), FN (blau)
   - Analytische Holland-Außenellipse r_Holland(θ) als Referenzkurve
   - Vorhersage-Ellipsenfit r_fit(θ) als Kurve
   - Extrahierte Außenkontur der Vorhersagemaske als Kurve
   - 5-px-Bänder um Holland-Ellipse als gestrichelte Linien (r_Holland ± 5 px)
6. Layout: Zwei Subplots nebeneinander (Supervised | APMT), gleicher Frame
7. Achsen: x = Winkel θ [°], y = Radius [px], y-Bereich = r_Holland ± 10 px

**Affected files:**
- `analyze_inference_ellipsefit.py` (Erweiterung)
- `evalParam.mat` (Lesezugriff: Holland-Ellipsenparameter)

**Test:**
- Visuell: TP-Fläche soll geschlossene Region um Holland-Ellipse bilden
- Holland-Ellipsenkurve muss glatt und sinusförmig verlaufen (Ellipse in Polar)
- 5-px-Bänder symmetrisch um Holland-Kurve
- Beide Subplots zeigen gleichen Frame, unterschiedliche Modelle

### T-PLOT-11: Validierung cv2.ellipseDirect() auf Referenzmaske (Kap. 5.1)
**Status:** Zurückgestellt (keine Priorität)
**Problem:** Fehlerzerlegung Centroid Deviation = Segmentierungsfehler + Fitting-Fehler.
Muss gezeigt werden, dass Fitting-Fehler vernachlässigbar ist.

**Task:**
1. Nimm Holland-Ellipsenparameter aus evalParam.mat
2. Rendere analytische Ellipse als Binärmaske
3. Extrahiere Außenkontur der gerenderten Maske
4. Fitte mit cv2.ellipseDirect()
5. Berechne euklidischen Abstand: Mittelpunkt(Fit) vs. Mittelpunkt(Holland)
6. Über mehrere Frames/Recordings wiederholen → Mittelwert, Max, Std

**Affected files:**
- Neues Skript oder Funktion in bestehendem Analyse-Skript
- `evalParam.mat` (Lesezugriff)

**Erwartetes Ergebnis:** Mittelpunktabstand << 1 px → Fitting-Fehler vernachlässigbar.
Ergebnis als Zahl in 5.1-Text, kein separater Plot nötig.

