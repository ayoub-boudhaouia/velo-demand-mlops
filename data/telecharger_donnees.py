# ===== Télécharger le jeu de données UCI « Bike Sharing » et écrire data/hour.csv =====
# Source : Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository.
# https://doi.org/10.24432/C5W894  -  licence CC BY 4.0
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
CIBLE = Path(__file__).resolve().parent / "hour.csv"
COLONNES = {"dteday", "mnth", "hr", "weekday", "holiday", "weathersit",
            "temp", "hum", "windspeed", "cnt"}

try:
    with urllib.request.urlopen(URL, timeout=60) as reponse:
        contenu = reponse.read()
    with zipfile.ZipFile(io.BytesIO(contenu)) as archive:
        CIBLE.write_bytes(archive.read("hour.csv"))
except Exception as erreur:  # réseau, adresse changée, archive inattendue...
    print("Téléchargement automatique impossible :", erreur)
    print("Faites-le à la main : ouvrez https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset,")
    print("cliquez sur Download, dézippez, puis copiez hour.csv dans le dossier data/.")
    sys.exit(1)

# Contrôle : les colonnes attendues sont-elles là ?
df = pd.read_csv(CIBLE)
manquantes = COLONNES - set(df.columns)
if manquantes:
    sys.exit(f"Colonnes manquantes dans hour.csv : {sorted(manquantes)}")
print(f"data/hour.csv écrit : {df.shape[0]} lignes, {df.shape[1]} colonnes")
print("Période :", df['dteday'].min(), "->", df['dteday'].max())
