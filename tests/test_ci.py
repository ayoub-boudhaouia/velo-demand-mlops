# ===== Tests de la chaîne CI : données saines, pas de fuite, modèle meilleur que la référence =====
from pathlib import Path

import mlflow.sklearn
from sklearn.dummy import DummyRegressor

from commun import CIBLE, CSV, FEATURES, charger, decouper, evaluer

RACINE = Path(__file__).resolve().parents[1]


def test_donnees_presentes():
    df = charger()
    assert CSV.exists()
    assert len(df) > 10000
    assert {"dteday", "cnt", *FEATURES} <= set(df.columns)


def test_pas_de_fuite_de_donnees():
    # cnt = casual + registered : ces colonnes ne doivent jamais servir d'entrée
    assert not {"casual", "registered", CIBLE} & set(FEATURES)


def test_decoupage_temporel():
    train, test = decouper(charger())
    assert train["dteday"].max() < test["dteday"].min()  # on teste sur le futur
    assert len(train) > len(test) > 0


def test_modele_meilleur_que_la_reference():
    train, test = decouper(charger())
    modele = mlflow.sklearn.load_model(str(RACINE / "api" / "model"))
    reference = DummyRegressor(strategy="mean").fit(train[FEATURES], train[CIBLE])
    mae_modele = evaluer(modele, test[FEATURES], test[CIBLE])["mae"]
    mae_reference = evaluer(reference, test[FEATURES], test[CIBLE])["mae"]
    # Porte de qualité : si le modèle n'améliore pas nettement la référence, le pipeline échoue
    assert mae_modele < 0.8 * mae_reference
