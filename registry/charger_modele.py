# ===== Recharger le modèle d'un run précis (par son identifiant) =====
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["velo-demand"], order_by=["metrics.mae ASC"])
run_id = runs.iloc[0]["run_id"]
model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
print("Modèle rechargé :", type(model).__name__, "| variables :", list(model.feature_names_in_))
