# ===== Tests de l'API (sans serveur : TestClient). Prérequis : python ci/entrainer_ci.py =====
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

# Un mardi de juin à 8 h, beau temps
BASE = {"mois": 6, "heure": 8, "jour_semaine": 2, "jour_ferie": False, "meteo": 1,
        "temperature_c": 22, "humidite_pct": 50, "vent_kmh": 10}


def predire(**changements):
    reponse = client.post("/predict", json={**BASE, **changements})
    assert reponse.status_code == 200
    return reponse.json()["velos_par_heure"]


def test_health():
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"status": "ok"}


def test_prediction_valide():
    velos = predire()
    assert isinstance(velos, int) and velos >= 0


def test_heure_de_pointe_plus_chargee_que_la_nuit():
    assert predire(heure=8) > predire(heure=3)


def test_beau_temps_plus_charge_que_pluie():
    assert predire(heure=17, meteo=1) > predire(heure=17, meteo=3)


def test_heure_invalide_refusee():
    assert client.post("/predict", json={**BASE, "heure": 25}).status_code == 422


def test_meteo_invalide_refusee():
    assert client.post("/predict", json={**BASE, "meteo": 9}).status_code == 422


def test_texte_a_la_place_d_un_nombre_refuse():
    assert client.post("/predict", json={**BASE, "temperature_c": "abc"}).status_code == 422


def test_champ_manquant_refuse():
    incomplet = {k: v for k, v in BASE.items() if k != "heure"}
    assert client.post("/predict", json=incomplet).status_code == 422
