
import mlflow
from mlflow.tracking import MlflowClient

# Connexion à MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

# Nom du modèle dans le registre
nom_modele = "classifieur-vins"

# Récupérer le Run ID du meilleur modèle
with open("modeles/run_id.txt", "r", encoding="utf-8") as file:
    run_id = file.read().strip()

# Construire l'URI du modèle
model_uri = f"runs:/{run_id}/model"

print("Enregistrement du modèle dans MLflow...")

# Enregistrer le modèle
resultat = mlflow.register_model(
    model_uri=model_uri,
    name=nom_modele
)

# Créer l'alias champion
client.set_registered_model_alias(
    name=nom_modele,
    alias="champion",
    version=resultat.version
)

# Ajouter une description
client.update_model_version(
    name=nom_modele,
    version=resultat.version,
    description="Meilleur modèle Random Forest pour la classification des vins."
)

print("\n========== ENREGISTREMENT TERMINÉ ==========")
print("Nom du modèle :", nom_modele)
print("Version :", resultat.version)
print("Alias : champion")
print("Run ID :", run_id)
print("============================================")
