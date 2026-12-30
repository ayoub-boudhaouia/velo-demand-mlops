# ===== Enregistrer le meilleur run dans le Registry et poser l'alias « champion » =====
import mlflow
from mlflow import MlflowClient

NOM = "velo-demand"
mlflow.set_tracking_uri("sqlite:///mlflow.db")

runs = mlflow.search_runs(experiment_names=["velo-demand"], order_by=["metrics.mae ASC"])
meilleur = runs.iloc[0]
print("Meilleur run :", meilleur["tags.mlflow.runName"], "| id :", meilleur["run_id"][:8], "...")

resultat = mlflow.register_model(f"runs:/{meilleur['run_id']}/model", NOM)
MlflowClient().set_registered_model_alias(NOM, "champion", resultat.version)
print(f"Modèle enregistré : {NOM} | version {resultat.version} | alias 'champion'")
