from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_predict_valid():
    payload = {
        "age": 30,
        "taille": 175.0,
        "poids": 70.0,
        "sexe": "homme",
        "sport_licence": "oui",
        "niveau_etude": "bac+2",
        "region": "Ile-de-France",
        "smoker": "non",
        "nationalité_francaise": "oui",
        "revenu_estime_mois": 2500.0
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert "montant_pret" in data
    assert isinstance(data["montant_pret"], float)
