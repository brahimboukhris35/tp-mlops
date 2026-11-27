import sys
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

SEUIL_PSI = 0.25
SEUIL_P = 0.001
REFERENCE = "data/vins.csv"


def calculer_psi(reference, production, nombre_bins=10):
    quantiles = np.linspace(0, 1, nombre_bins + 1)
    bornes = np.unique(np.quantile(reference, quantiles))

    if len(bornes) < 2:
        return 0.0

    bornes[0] = -np.inf
    bornes[-1] = np.inf

    freq_ref, _ = np.histogram(reference, bins=bornes)
    freq_prod, _ = np.histogram(production, bins=bornes)

    prop_ref = freq_ref / len(reference)
    prop_prod = freq_prod / len(production)

    epsilon = 0.0001
    prop_ref = np.clip(prop_ref, epsilon, None)
    prop_prod = np.clip(prop_prod, epsilon, None)

    psi = np.sum(
        (prop_prod - prop_ref) * np.log(prop_prod / prop_ref)
    )

    return float(psi)


def rapport(chemin_production):
    ref = pd.read_csv(REFERENCE).drop(columns=["target"])
    prod = pd.read_csv(chemin_production)

    lignes = []

    for col in ref.columns:
        stat, p = ks_2samp(ref[col], prod[col])
        valeur_psi = calculer_psi(ref[col].values, prod[col].values)

        lignes.append({
            "feature": col,
            "psi": round(valeur_psi, 3),
            "ks": round(stat, 3),
            "p_value": p
        })

    df = pd.DataFrame(lignes).sort_values(
        "psi", ascending=False
    )

    df["derive"] = (
        (df["psi"] > SEUIL_PSI) |
        (df["p_value"] < SEUIL_P)
    )

    return df


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(
            "Usage : python src/surveiller.py "
            "data/production_normale.csv"
        )
        sys.exit(1)

    chemin = sys.argv[1]
    resultat = rapport(chemin)

    print("\n========== RAPPORT DE DÉRIVE ==========")
    print("Fichier analysé :", chemin)

    print(
        resultat.to_string(
            index=False,
            formatters={"p_value": lambda x: f"{x:.2e}"}
        )
    )

    nom_rapport = (
        "rapport_derive.csv"
        if "derive" in chemin
        else "rapport_normal.csv"
    )

    resultat.to_csv(nom_rapport, index=False)

    derivees = resultat.loc[
        resultat["derive"], "feature"
    ].tolist()

    if derivees:
        print(
            "\nALERTE : dérive détectée sur",
            derivees,
            "-> déclencher le ré-entraînement"
        )
        sys.exit(2)

    print("\nAucune dérive significative.")
    sys.exit(0)