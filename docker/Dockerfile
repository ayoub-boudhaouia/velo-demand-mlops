# Image de l'API. À construire DEPUIS LA RACINE du dépôt :
#   docker build -f docker/Dockerfile -t velo-api:1.0 .
FROM python:3.11-slim
WORKDIR /app

# 1. Dépendances (couche mise en cache tant que requirements.txt ne change pas)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Données + code d'entraînement : le modèle est entraîné PENDANT la construction.
#    Pas de modèle à copier à la main : le build est reproductible.
COPY training/commun.py training/commun.py
COPY ci/entrainer_ci.py ci/entrainer_ci.py
COPY data/hour.csv data/hour.csv
RUN python ci/entrainer_ci.py

# 3. L'API (change plus souvent que le reste)
COPY api/app.py api/app.py

EXPOSE 8000
CMD ["uvicorn", "app:app", "--app-dir", "api", "--host", "0.0.0.0", "--port", "8000"]
