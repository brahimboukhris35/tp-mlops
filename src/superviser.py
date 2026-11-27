
import time
import requests

# Adresse de la route de supervision
URL = "http://localhost:8000/health"

print("Démarrage de la supervision de l'API...")

while True:
    try:
        # Envoyer une requête HTTP à l'API
        response = requests.get(URL, timeout=5)

        # Vérifier l'état de la réponse
        if response.status_code == 200:
            print("API opérationnelle :", response.json())
        else:
            print("ALERTE : API indisponible !")

    except requests.RequestException:
        print("ALERTE : Impossible de contacter l'API !")

    # Attendre 10 secondes avant le prochain contrôle
    time.sleep(10)
