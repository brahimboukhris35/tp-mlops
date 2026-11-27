
# Utiliser une image Python légère basée sur Python 3.11
FROM python:3.11-slim

# Définir le répertoire de travail dans le conteneur
WORKDIR /app

# Copier le fichier contenant les dépendances de l'API
COPY api/requirements-api.txt .

# Installer les bibliothèques Python nécessaires
RUN pip install --no-cache-dir -r requirements-api.txt

# Copier le modèle Machine Learning entraîné dans le conteneur
COPY modeles/modele_final.pkl .

# Copier le fichier source de l'API FastAPI
COPY api/main.py .

# Créer un utilisateur dédié pour exécuter l'application
RUN useradd --create-home appuser

# Exécuter l'application avec cet utilisateur non privilégié
USER appuser

# Définir le chemin du modèle et sa version
ENV MODEL_PATH=modele_final.pkl
ENV MODEL_VERSION=1

# Exposer le port 8000 pour accéder à l'API
EXPOSE 8000

# Démarrer le serveur Uvicorn lors du lancement du conteneur
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
