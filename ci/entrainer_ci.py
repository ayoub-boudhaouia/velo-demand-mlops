# ===== Entraîner le modèle pour la CI et l'image Docker, puis l'écrire dans api/model =====
import shutil
import sys
from pathlib import Path

import mlflow.sklearn

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "training"))
from commun import CIBLE, FEATURES, charger, decouper, evaluer, fabriquer_modeles

train, test = decouper(charger())
modele = fabriquer_modeles()["foret-aleatoire"]
modele.fit(train[FEATURES], train[CIBLE])
m = evaluer(modele, test[FEATURES], test[CIBLE])
print(f"Forêt aléatoire : MAE={m['mae']:.1f} vélos | RMSE={m['rmse']:.1f} | R2={m['r2']:.3f}")

sortie = RACINE / "api" / "model"
shutil.rmtree(sortie, ignore_errors=True)  # save_model refuse un dossier non vide
mlflow.sklearn.save_model(modele, str(sortie), serialization_format="cloudpickle")
print("Modèle écrit dans", sortie)
