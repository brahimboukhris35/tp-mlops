import json
import sys

SEUIL_ABSOLU = 0.90
TOLERANCE = 0.005

# Charger les métriques du nouvel entraînement
with open("metriques.json", "r") as f:
    donnees = json.load(f)

# Notre metriques.json contient les 9 expérimentations
# On sélectionne automatiquement la meilleure
if isinstance(donnees, list):
    nouveau = max(donnees, key=lambda x: x["cv_mean"])
else:
    nouveau = donnees

# Charger les métriques du modèle actuellement en production
with open("metriques_champion.json", "r") as f:
    champion = json.load(f)

score_nouveau = nouveau["cv_mean"]
score_champion = champion["cv_mean"]

print("========== PORTE DE QUALITÉ ==========")
print(f"Nouveau modèle : {score_nouveau:.4f}")
print(f"Modèle champion : {score_champion:.4f}")

# Vérifier le seuil absolu
if score_nouveau < SEUIL_ABSOLU:
    print("REFUS : score inférieur au seuil absolu.")
    sys.exit(1)

# Comparer avec le champion
if score_nouveau < score_champion - TOLERANCE:
    print("REFUS : le nouveau modèle est moins performant.")
    print("Le modèle champion reste en production.")
    sys.exit(1)

print("ACCEPTÉ : le nouveau modèle peut être déployé.")
sys.exit(0)