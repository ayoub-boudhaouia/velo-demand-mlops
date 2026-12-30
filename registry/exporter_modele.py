# ===== Exporter le champion du Registry vers api/model (dossier utilisé par l'API) =====
import shutil
from pathlib import Path

import mlflow
import mlflow.sklearn

SORTIE = Path(__file__).resolve().parents[1] / "api" / "model"
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/velo-demand@champion")

shutil.rmtree(SORTIE, ignore_errors=True)  # save_model refuse un dossier non vide
mlflow.sklearn.save_model(model, str(SORTIE), serialization_format="cloudpickle")
print("Champion exporté dans", SORTIE)
