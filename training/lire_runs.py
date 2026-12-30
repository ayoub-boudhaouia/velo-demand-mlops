# ===== Lire et comparer les runs : le meilleur est celui qui a la plus petite MAE =====
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["velo-demand"], order_by=["metrics.mae ASC"])
colonnes = ["tags.mlflow.runName", "metrics.mae", "metrics.rmse", "metrics.r2"]
print(runs[colonnes].to_string(index=False))
meilleur = runs.iloc[0]
print()
print("Meilleur run :", meilleur["tags.mlflow.runName"], "| id :", meilleur["run_id"][:8], "...")
