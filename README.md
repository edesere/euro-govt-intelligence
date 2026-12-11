# EURO GOVT INTELLIGENCE

Peut-on distinguer le risque souverain fondamental des dislocations de marché dans les spreads OAT / BTP / Bonos vs Bund ?

Spread = rendement 10 ans du pays - rendement 10 ans du Bund. Résidu = spread observé - spread « fair value » (fondamentaux relatifs à l'Allemagne).
Un résidu n'est pas automatiquement un arbitrage : mispricing, variable manquante ou erreur de modèle.

## Tester l'infrastructure de données (une seule commande)
    pip install -r requirements.txt
    python pipeline/run_checks.py

Le lanceur exécute, dans l'ordre : tests hors ligne, vérification des sources, étapes 1 à 3, et écrit tout
dans `logs/run_AAAAMMJJ_HHMM.log`. **Envoie-moi ce fichier .log.**
Un ECHEC est une information (filtre ou clé à corriger), pas une panne : chaque étape tourne indépendamment.

## Organisation
| Fichier | Rôle | Sortie |
|---|---|---|
| `pipeline/verify_all.py` | chaque source est-elle récupérable et à jour ? | `logs/verification_donnees.csv` |
| `pipeline/fetch_yields.py` | rendements 10 ans mensuels DE/FR/IT/ES (BCE, contrôle FRED), spreads en bp | `data/processed/yields_monthly.csv` |
| `pipeline/fetch_macro.py` | dette, déficit, PIB, chômage, HICP, production, ESI + **décalages de publication** (jointure as-of) + écarts avec l'Allemagne | `data/processed/macro_monthly.csv` |
| `pipeline/fetch_stress.py` | indice de stress BCE (prime AAA + CISS), versions `full` et `exsov`, agrégation simple et style CISS | `data/processed/stress_daily.csv`, `stress_monthly.csv` |
| `pipeline/common.py` | téléchargement avec reprises, lecture JSON-stat, dates | |
| `tests/` | tests hors ligne (aucun réseau) | |
| `notebooks/00_data_check.py` | cellules `# %%` pour Positron | |

## Choix méthodologiques (à reprendre dans le rapport)
- **Décalages de publication** (jours après la fin de période) : HICP 20, ESI 0, chômage 45, PIB 45, production 50, dette trimestrielle 100, dette/déficit annuels 120.
  Ce sont des estimations conservatrices, pas des millésimes en temps réel : les valeurs récentes sont ensuite révisées (limite à signaler).
- **Fondamentaux relatifs** : colonnes `d_<variable>_<pays>` = pays - Allemagne.
- **Indice de stress** : percentile sur fenêtre croissante (aucune donnée future). Version `exsov` (actions, intermédiaires financiers, marché monétaire)
  pour le modèle ; version `full` (avec la prime tous émetteurs - AAA, proche d'un spread moyen) seulement pour l'affichage et l'interprétation du résidu.
- Aucune donnée Bloomberg dans le dépôt (licence) : uniquement BCE, Eurostat, FRED.

## Étapes suivantes (une validation avant chaque suite)
1. Infrastructure de données (ici).
2. Exploration, puis Elastic Net vs XGBoost en walk-forward, SHAP, tests de robustesse (avant/après 2012, QE).
3. Signaux texte BCE (compteur de mots-clés), application Streamlit, actualisation automatique (GitHub Actions).
