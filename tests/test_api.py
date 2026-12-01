from fastapi.testclient import TestClient

from src.app import app


valid_client = {
    "anciennete_mois": 1,
    "contrat": "Mensuel",
    "forfait": "Postpaye",
    "region": "Centre",
    "charges_mensuelles": 90.0,
    "data_go_mois": 5.0,
    "nb_appels_service_client": 5,
}


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "wrong"


def test_prediction_probability_is_valid():
    with TestClient(app) as client:
        response = client.post("/predict", json=valid_client)
    assert response.status_code == 200
    assert 0 <= response.json()["probability"] <= 1
    assert "model_version" in response.json()


def test_recent_monthly_client_is_at_risk():
    with TestClient(app) as client:
        response = client.post("/predict", json=valid_client)
    assert response.status_code == 200
    assert response.json()["prediction"] == 1


def test_unknown_contract_returns_422():
    data = {**valid_client, "contrat": "Hebdo"}
    with TestClient(app) as client:
        response = client.post("/predict", json=data)
    assert response.status_code == 422
