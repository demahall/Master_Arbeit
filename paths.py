######PATH#######

# paths.py – Zentrale Pfadverwaltung
from pathlib import Path


# Project Directory → .../almahalli_thesis/
PROJECT_DIR = Path(__file__).parent.resolve()

# Datenverzeichnis
BASE_DIR = Path("D:/Masterthesis")

#Aufnahme Directory
BASE_TIF_DIR = BASE_DIR/"Ausgewertete_Bilder"
TIF_DIR = Path("D:/Masterthesis/Ausgewertete_Bilder/FAG_M_6.5krpm_203NPL_stable_noAir_001_mitMat")

#Yang Algorithmus Data Directory
MASK_DIR = BASE_DIR/"Output_Data"/"Yang_Algorithmus"

# Directory to resume the model

CHECK_POINT_PATH = PROJECT_DIR /'Yang_Algorithmus'/'checkpoints'/'best_model.pt'

#Ouellet Algorthmus Data Directory
OUELLET_DIR = BASE_DIR/"Output_Data"/"Ouellet_Algorithmus"

# Pro Aufnahme: DATA_DIR / <aufnahme_name> /
# Darin:  masks/,  holland_centroids.csv,  quality_  report.csv