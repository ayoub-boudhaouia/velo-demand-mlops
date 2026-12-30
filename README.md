# Demande de vélos en libre-service — chaîne MLOps complète

Projet du module MLOps (Polytech Sousse, 2026-2027). Prévoir le **nombre de vélos loués pendant une heure donnée**
à partir du calendrier et de la météo, puis déployer ce modèle comme un service testé et publié automatiquement.

**Équipe :** _Prénom Nom_ (parties …) · _Prénom Nom_ (parties …)  <!-- à compléter -->

## Données
Jeu UCI **Bike Sharing** (`hour.csv`, une ligne par heure, 2011-2012, système de vélos en libre-service de Washington DC).
Source : Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894 — licence CC BY 4.0.

- **Cible** : `cnt`, nombre de locations dans l'heure (régression).
- **Variables** : mois, heure, jour de la semaine, jour férié, jour travaillé, météo (1 à 4), température, humidité, vent.
- **Fuite évitée** : `cnt = casual + registered`, donc ces deux colonnes ne servent jamais d'entrée.
- **Découpage dans le temps** : apprentissage avant le 2012-07-01, test après (on prédit le futur, pas des heures tirées au hasard).
- **Métriques** : MAE (erreur moyenne en vélos, facile à interpréter), RMSE (pénalise les grosses erreurs), R².

## La chaîne

```mermaid
flowchart LR
  D[Données<br/>data/] --> M[Suivi MLflow<br/>training/]
  M --> R[Registry + alias champion<br/>registry/]
  R --> A[API FastAPI<br/>api/]
  A --> K[Docker<br/>docker/]
  K --> C[CI/CD<br/>GitHub Actions + Jenkins]
  C --> G[Image sur GHCR]
  G --> S[Kubernetes<br/>k8s/ bonus]
```

## Démarrage rapide

Toutes les commandes se lancent **depuis la racine du dépôt** (Windows PowerShell).

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt

python data/telecharger_donnees.py        # écrit data/hour.csv
python training/train_mlflow.py           # 4 essais suivis par MLflow
python training/lire_runs.py              # classement par MAE
python registry/register_model.py         # meilleur run -> Registry, alias champion
python registry/exporter_modele.py        # champion -> api/model
pytest -v                                 # tests de l'API et de la chaîne

uvicorn app:app --app-dir api --port 8000 # API sur http://localhost:8000/docs
mlflow ui                                 # interface MLflow sur http://localhost:5000
```

Exemple de requête :

```json
{"mois": 6, "heure": 8, "jour_semaine": 2, "jour_ferie": false, "meteo": 1,
 "temperature_c": 22, "humidite_pct": 50, "vent_kmh": 10}
```

## Docker (tout en une commande)

```powershell
docker compose -f docker/docker-compose.yml up -d --build
```

Lance le serveur MLflow (port 5000) et l'API (port 8000). Le modèle est entraîné pendant la construction de l'image.
Arrêt : `docker compose -f docker/docker-compose.yml down`.

## CI/CD
- **GitHub Actions** (`.github/workflows/ci.yml`) : installation, entraînement, `pytest`, construction de l'image ;
  publication sur GHCR (`ghcr.io/<compte>/velo-api`) seulement depuis `develop`.
- **Jenkins** (`Jenkinsfile`) : même pipeline, déclenché par webhook.
- Branches : une par partie (`projet-modele`, `projet-api`, `projet-docker`, `projet-cicd`, `projet-k8s`), fusionnées dans `develop`.

## Résultats
_À compléter avec vos chiffres (tableau MAE / RMSE / R² des 4 essais, modèle retenu, limites)._

## Arborescence

```
README.md · .gitignore · .dockerignore · requirements*.txt · pytest.ini · Jenkinsfile
.github/workflows/ci.yml
data/        telecharger_donnees.py, hour.csv
notebooks/   exploration.ipynb
training/    commun.py, train_mlflow.py, lire_runs.py
registry/    register_model.py, deplacer_alias.py, load_champion.py, charger_modele.py,
             exporter_modele.py, enregistrer_modele.py
api/         app.py (api/model/ est généré, jamais versionné)
tests/       test_api.py, test_ci.py
ci/          entrainer_ci.py
docker/      Dockerfile, docker-compose.yml
k8s/         configmap.yaml, deployment.yaml, service.yaml (bonus)
docs/        REFLEXION.md
```

Jamais dans Git : `venv/`, `mlruns/`, `mlflow.db`, `__pycache__/`, `api/model/` et tout secret (jeton, mot de passe).
