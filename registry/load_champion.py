# ===== Charger le champion PAR SON ALIAS et faire une prédiction =====
import mlflow
import mlflow.sklearn
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/velo-demand@champion")
print("Modèle chargé :", type(model).__name__)
print("Variables attendues :", list(model.feature_names_in_))

# Un mardi de juin à 8 h, beau temps (valeurs déjà normalisées comme dans le jeu UCI)
exemple = pd.DataFrame([{"mnth": 6, "hr": 8, "weekday": 2, "holiday": 0, "workingday": 1,
                         "weathersit": 1, "temp": 0.6, "hum": 0.5, "windspeed": 0.15}])
exemple = exemple[list(model.feature_names_in_)]
print("Vélos prévus pour cette heure :", round(float(model.predict(exemple)[0])))
