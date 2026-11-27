
import os
import joblib

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List

# Chargement du modèle
MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "modeles/modele_final.pkl"
)

MODEL_VERSION = os.getenv("MODEL_VERSION", "1")

model = joblib.load(MODEL_PATH)

# Création de l'application
app = FastAPI(
    title="API de classification des vins",
    description="API REST permettant de prédire la classe d'un vin.",
    version="1.0"
)


# Structure des données reçues
class WineInput(BaseModel):
    features: List[float] = Field(
        ...,
        min_length=13,
        max_length=13,
        description="Les 13 caractéristiques du vin"
    )


# Route de prédiction
@app.post("/predict")
def predict(data: WineInput):

    prediction = model.predict([data.features])[0]

    probabilities = model.predict_proba([data.features])[0]
    confiance = float(max(probabilities))

    return {
        "prediction": int(prediction),
        "confiance": round(confiance, 4),
        "version_modele": MODEL_VERSION
    }


# Route de supervision
@app.get("/health")
def health():
    return {
        "status": "ok"
    }
