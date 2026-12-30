# ===== Code partagé : données, découpage temporel et modèles =====
# Utilisé par training/, registry/, ci/ et tests/ : une seule définition des
# variables et des modèles, pour éviter que l'entraînement et les tests divergent.
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RACINE = Path(__file__).resolve().parents[1]  # racine du dépôt
CSV = RACINE / "data" / "hour.csv"

CIBLE = "cnt"  # nombre de vélos loués dans l'heure
# Variables d'entrée. On n'utilise JAMAIS casual ni registered : leur somme est cnt
# (fuite de données). instant et dteday ne servent qu'au découpage.
FEATURES = ["mnth", "hr", "weekday", "holiday", "workingday",
            "weathersit", "temp", "hum", "windspeed"]
CATEGORIELLES = ["mnth", "hr", "weekday", "weathersit"]

# Découpage dans le TEMPS : on apprend sur le passé, on teste sur le futur.
DATE_COUPURE = "2012-07-01"


def charger(chemin=CSV):
    """Lit le CSV et recalcule workingday avec la même règle que l'API."""
    df = pd.read_csv(chemin, parse_dates=["dteday"])
    # weekday : 0 = dimanche ... 6 = samedi ; jour travaillé = lundi-vendredi non férié
    df["workingday"] = (df["weekday"].between(1, 5) & (df["holiday"] == 0)).astype(int)
    return df


def decouper(df):
    """Avant la date de coupure : apprentissage. Après : test."""
    return df[df["dteday"] < DATE_COUPURE], df[df["dteday"] >= DATE_COUPURE]


def evaluer(modele, X, y):
    """MAE (erreur moyenne en vélos), RMSE (pénalise les grosses erreurs), R²."""
    pred = modele.predict(X)
    return {"mae": mean_absolute_error(y, pred),
            "rmse": root_mean_squared_error(y, pred),
            "r2": r2_score(y, pred)}


def fabriquer_modeles():
    """Les essais comparés : une référence naïve et trois vrais modèles."""
    lineaire = Pipeline([
        ("prepa", ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORIELLES)],
            remainder="passthrough")),
        ("modele", LinearRegression()),
    ])
    return {
        "baseline-moyenne": DummyRegressor(strategy="mean"),
        "regression-lineaire": lineaire,
        "foret-aleatoire": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "gradient-boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.1, random_state=42),
    }
