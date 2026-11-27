
import hashlib
import json
import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score


# 1. Charger les paramètres
with open("params.yaml", "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

n_estimators_values = config["modele"]["n_estimators"]
max_depth_values = config["modele"]["max_depth"]

test_size = config["entrainement"]["test_size"]
random_state = config["entrainement"]["random_state"]
cv = config["entrainement"]["cv"]


# 2. Charger les données
data_path = "data/vins.csv"
df = pd.read_csv(data_path)

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=random_state,
    stratify=y
)

# 3. Calculer le MD5 du dataset
with open(data_path, "rb") as file:
    donnees_md5 = hashlib.md5(file.read()).hexdigest()


# 4. Configurer MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("vins-classification")

os.makedirs("modeles", exist_ok=True)

resultats = []


# 5. Lancer les neuf expérimentations
for n_estimators in n_estimators_values:
    for max_depth in max_depth_values:

        run_name = f"rf-{n_estimators}-{max_depth}"

        print(f"\nEntraînement : {run_name}")

        with mlflow.start_run(run_name=run_name) as run:

            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state
            )

            model.fit(X_train, y_train)

            # Évaluation
            acc_train = accuracy_score(
                y_train, model.predict(X_train)
            )

            acc_test = accuracy_score(
                y_test, model.predict(X_test)
            )

            scores_cv = cross_val_score(
                model, X_train, y_train, cv=cv
            )

            cv_mean = scores_cv.mean()

            # Enregistrement des paramètres
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("max_depth", max_depth)
            mlflow.log_param("cv", cv)
            mlflow.set_tag("donnees_md5", donnees_md5)

            # Enregistrement des métriques
            mlflow.log_metric("acc_train", acc_train)
            mlflow.log_metric("acc_test", acc_test)
            mlflow.log_metric("cv_mean", cv_mean)

            # Enregistrement du modèle dans MLflow
            mlflow.sklearn.log_model(
                model,
                artifact_path="model"
            )

            resultats.append({
                "run_id": run.info.run_id,
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "acc_train": acc_train,
                "acc_test": acc_test,
                "cv_mean": cv_mean,
                "model": model
            })

            print(f"Accuracy test : {acc_test:.4f}")
            print(f"CV moyenne : {cv_mean:.4f}")


# 6. Sélectionner le meilleur modèle
meilleur = sorted(
    resultats,
    key=lambda r: (-r["cv_mean"], r["n_estimators"])
)[0]

joblib.dump(meilleur["model"], "modeles/modele_final.pkl")

with open("modeles/run_id.txt", "w", encoding="utf-8") as file:
    file.write(meilleur["run_id"])

# 7. Enregistrer les résultats
resultats_json = [
    {k: v for k, v in r.items() if k != "model"}
    for r in resultats
]

with open("metriques.json", "w", encoding="utf-8") as file:
    json.dump(resultats_json, file, indent=4)

print("\n========== RÉSULTAT FINAL ==========")
print("Meilleur modèle :", f"rf-{meilleur['n_estimators']}-{meilleur['max_depth']}")
print("Nombre d'arbres :", meilleur["n_estimators"])
print("Profondeur maximale :", meilleur["max_depth"])
print(f"CV moyenne : {meilleur['cv_mean']:.4f}")
print(f"Accuracy test : {meilleur['acc_test']:.4f}")
print("Modèle sauvegardé dans modeles/modele_final.pkl")
print("====================================")
