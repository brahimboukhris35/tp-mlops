import pandas as pd
import numpy as np

df = pd.read_csv("data/vins.csv")

X = df.drop(columns=["target"])

# Génération d'un lot normal
production = X.sample(n=120, random_state=42).copy()
production.to_csv("data/production_normale.csv", index=False)

# Génération d'un lot avec dérive
production_derive = production.copy()

production_derive["alcohol"] *= 1.5
production_derive["color_intensity"] *= 1.5

np.random.seed(42)
production_derive["proline"] += np.random.normal(
    loc=0,
    scale=30,
    size=len(production_derive)
)

production_derive.to_csv("data/production_derive.csv", index=False)

print("Simulation terminée.")
print("Lot normal :", production.shape)
print("Lot avec dérive :", production_derive.shape)
print("Fichiers créés dans le dossier data.")