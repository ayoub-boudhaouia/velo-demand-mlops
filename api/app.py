# ===== API FastAPI : prévoir la demande de vélos pour une heure donnée =====
import os
from pathlib import Path
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="API Demande de vélos")

# Configuration par variables d'environnement (même code sur le poste, en conteneur, sous Kubernetes).
# Par défaut : le modèle exporté dans le dossier api/model, à côté de ce fichier.
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_URI = os.getenv("MODEL_URI", str(Path(__file__).resolve().parent / "model"))
mlflow.set_tracking_uri(TRACKING_URI)
model = mlflow.sklearn.load_model(MODEL_URI)  # chargé UNE SEULE FOIS, au démarrage
print(f"Modèle chargé depuis : {MODEL_URI}")


class Requete(BaseModel):
    """Une heure de la journée à prévoir. Les bornes sont vérifiées automatiquement (422 sinon)."""
    mois: int = Field(ge=1, le=12, description="1 = janvier ... 12 = décembre")
    heure: int = Field(ge=0, le=23)
    jour_semaine: int = Field(ge=0, le=6, description="0 = dimanche ... 6 = samedi")
    jour_ferie: bool
    meteo: Literal[1, 2, 3, 4] = Field(description="1 clair, 2 brume, 3 pluie/neige légère, 4 intempéries")
    temperature_c: float = Field(ge=-10, le=45, description="température en °C")
    humidite_pct: float = Field(ge=0, le=100, description="humidité en %")
    vent_kmh: float = Field(ge=0, le=70, description="vitesse du vent")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(r: Requete):
    # Mêmes variables, dans le même ordre et sur la même échelle qu'à l'entraînement :
    # le jeu UCI normalise temp = (t + 8) / 47, hum = h / 100 et windspeed = v / 67.
    ligne = pd.DataFrame([{
        "mnth": r.mois,
        "hr": r.heure,
        "weekday": r.jour_semaine,
        "holiday": int(r.jour_ferie),
        "workingday": int(1 <= r.jour_semaine <= 5 and not r.jour_ferie),
        "weathersit": r.meteo,
        "temp": (r.temperature_c + 8) / 47,
        "hum": r.humidite_pct / 100,
        "windspeed": r.vent_kmh / 67,
    }])
    ligne = ligne[list(model.feature_names_in_)]
    velos = max(0, round(float(model.predict(ligne)[0])))  # jamais de demande négative
    return {"velos_par_heure": velos}
