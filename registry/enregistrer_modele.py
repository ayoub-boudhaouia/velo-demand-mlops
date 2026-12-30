# ===== Enregistrer un modèle dans le serveur MLflow lancé par Docker Compose =====
# Prérequis : docker compose -f docker/docker-compose.yml up -d mlflow
import os
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from commun import CIBLE, FEATURES, charger, decouper, evaluer, fabriquer_modeles

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("velo-docker")

train, test = decouper(charger())
modele = fabriquer_modeles()["foret-aleatoire"]
modele.fit(train[FEATURES], train[CIBLE])

with mlflow.start_run():
    mlflow.log_metrics(evaluer(modele, test[FEATURES], test[CIBLE]))
    mlflow.sklearn.log_model(modele, name="model", registered_model_name="velo-demand",
                             serialization_format="cloudpickle")

client = MlflowClient()
version = client.search_model_versions("name='velo-demand'")[0].version
client.set_registered_model_alias("velo-demand", "champion", version)
print(f"Version {version} de velo-demand enregistrée avec l'alias champion")
