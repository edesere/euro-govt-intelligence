"""SHAP (XGBoost) et coefficients (Elastic Net) sur le dernier modele entraine sur tout l'echantillon.
SHAP = contribution de chaque variable a la prediction, PAS une relation causale.
Sortie : results/shap_importance.csv, shap_by_period.csv, enet_coefs.csv, fair_value.csv
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

try:
    from common_models import RES, load_panel, feature_cols, design
    from walkforward import make_enet, make_xgb, PERIODS
except ImportError:
    from models.common_models import RES, load_panel, feature_cols, design
    from models.walkforward import make_enet, make_xgb, PERIODS

warnings.filterwarnings("ignore")


def main():
    import shap
    RES.mkdir(exist_ok=True)
    P = load_panel()
    feats = feature_cols(P)
    X = design(P, feats)
    y = P["spread"]

    xgb = make_xgb().fit(X, y)
    sv = shap.TreeExplainer(xgb).shap_values(X)
    S = pd.DataFrame(sv, columns=X.columns, index=P.index)
    S = S[[c for c in S.columns if not c.startswith("pays_")]]
    imp = S.abs().mean().sort_values(ascending=False).rename("mean_abs_shap_bp").reset_index().rename(columns={"index": "variable"})
    imp.to_csv(RES / "shap_importance.csv", index=False)

    # importance par pays et par sous-periode : les drivers changent-ils ?
    rows = []
    groups = {"full": np.ones(len(P), bool),
              "pre_2012": (P["month"] <= PERIODS["pre_2012"][1]).values,
              "post_2012": (P["month"] >= PERIODS["post_2012"][0]).values,
              "qe_2015_2022": ((P["month"] >= PERIODS["qe_2015_2022"][0]) & (P["month"] <= PERIODS["qe_2015_2022"][1])).values}
    for g, mask in groups.items():
        for c in ["tous", "FR", "IT", "ES"]:
            mm = mask & ((P["country"] == c).values if c != "tous" else True)
            if mm.sum() < 12:
                continue
            for v, val in S[mm].abs().mean().items():
                rows.append({"periode": g, "pays": c, "variable": v, "mean_abs_shap_bp": val})
    pd.DataFrame(rows).to_csv(RES / "shap_by_period.csv", index=False)
    S.assign(month=P["month"], country=P["country"]).to_csv(RES / "shap_values.csv", index=False)

    enet = make_enet().fit(X, y)
    coefs = pd.Series(enet[-1].coef_, index=X.columns, name="coef_standardisee").reset_index().rename(columns={"index": "variable"})
    coefs["abs"] = coefs["coef_standardisee"].abs()
    coefs.sort_values("abs", ascending=False).drop(columns="abs").to_csv(RES / "enet_coefs.csv", index=False)

    # fair value = predictions hors echantillon (deja calculees par walkforward.py)
    O = pd.read_csv(RES / "oos_predictions.csv", parse_dates=["month"])
    best = pd.read_json(RES / "best_model.json", typ="series")["meilleur_modele"]
    O["fair_value"] = O[f"pred_{best}"]
    O["residu"] = O["spread"] - O["fair_value"]
    O.to_csv(RES / "fair_value.csv", index=False)
    print("Importance SHAP (pb) :\n", imp.round(2).to_string(index=False))
    print("\nElastic Net (coefficients standardises) :\n", coefs.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
