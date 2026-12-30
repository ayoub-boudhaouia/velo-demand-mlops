# ===== Entraîner les 4 essais et les enregistrer dans MLflow =====
# À lancer depuis la racine du dépôt :  python training/train_mlflow.py
import mlflow
import mlflow.sklearn

from commun import CIBLE, DATE_COUPURE, FEATURES, charger, decouper, evaluer, fabriquer_modeles

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("velo-demand")

df = charger()
train, test = decouper(df)
X_train, y_train = train[FEATURES], train[CIBLE]
X_test, y_test = test[FEATURES], test[CIBLE]
print(f"Apprentissage : {len(train)} lignes | Test : {len(test)} lignes (à partir de {DATE_COUPURE})")

for nom, modele in fabriquer_modeles().items():
    with mlflow.start_run(run_name=nom):
        modele.fit(X_train, y_train)
        metriques = evaluer(modele, X_test, y_test)

        # Paramètres : tout ce qui permet de refaire l'essai
        mlflow.log_param("modele", nom)
        mlflow.log_param("features", ",".join(FEATURES))
        mlflow.log_param("date_coupure", DATE_COUPURE)
        mlflow.log_param("n_train", len(train))
        mlflow.log_param("n_test", len(test))
        simples = {k: v for k, v in modele.get_params(deep=False).items()
                   if isinstance(v, (int, float, str, bool)) or v is None}
        mlflow.log_params(simples)

        mlflow.log_metrics(metriques)  # mae, rmse, r2 mesurés sur le TEST
        mlflow.sklearn.log_model(modele, name="model", serialization_format="cloudpickle")

        print(f"{nom:22s} MAE={metriques['mae']:7.1f}  RMSE={metriques['rmse']:7.1f}  R2={metriques['r2']:6.3f}")
