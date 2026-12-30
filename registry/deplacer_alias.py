# ===== Montrer qu'on change de champion en déplaçant l'alias, sans toucher au code =====
import mlflow
from mlflow import MlflowClient

NOM = "velo-demand"
mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

runs = mlflow.search_runs(experiment_names=["velo-demand"],
                          filter_string="tags.mlflow.runName = 'baseline-moyenne'")
v = mlflow.register_model(f"runs:/{runs.iloc[0]['run_id']}/model", NOM)
print("Nouvelle version créée :", v.version)

actuel = client.get_model_version_by_alias(NOM, "champion")
print("Champion actuel : version", actuel.version)

client.set_registered_model_alias(NOM, "champion", v.version)
print("Après déplacement : champion -> version",
      client.get_model_version_by_alias(NOM, "champion").version)

client.set_registered_model_alias(NOM, "champion", actuel.version)
print("Après retour : champion -> version",
      client.get_model_version_by_alias(NOM, "champion").version)
