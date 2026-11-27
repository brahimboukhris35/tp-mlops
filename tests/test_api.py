
from fastapi.testclient import TestClient
from api.main import app

# Initialiser le client de test
client = TestClient(app)


# Tester la disponibilité de l'API
def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# Tester la prédiction avec 13 caractéristiques
def test_prediction():
    response = client.post(
        "/predict",
        json={"features": [0] * 13}
    )

    assert response.status_code == 200

    resultat = response.json()

    assert resultat["prediction"] in [0, 1, 2]
    assert 0 <= resultat["confiance"] <= 1
    assert resultat["version_modele"] == "1"


# Tester le rejet d'une entrée invalide
def test_prediction_invalid():
    response = client.post(
        "/predict",
        json={"features": [0, 0, 0]}
    )

    assert response.status_code == 422
