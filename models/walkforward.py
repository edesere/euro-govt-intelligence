"""Validation walk-forward : Elastic Net (reference) vs XGBoost.

A chaque date t du test, le modele est entraine UNIQUEMENT sur les mois < t (fenetre croissante ou glissante),
reentraine chaque `refit` mois, puis predit le spread de t a partir des variables disponibles a t.
Sortie : results/oos_predictions.csv, metrics.csv, robustness.csv
La 'fair value' = prediction hors echantillon ; residu = spread observe - fair value.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from common_models import RES, COUNTRIES, load_panel, feature_cols, design
except ImportError:
    from models.common_models import RES, COUNTRIES, load_panel, feature_cols, design

warnings.filterwarnings("ignore")

PERIODS = {
    "full": ("1900-01-01", "2100-01-01"),
    "pre_2012": ("1900-01-01", "2012-06-30"),
    "post_2012": ("2012-09-01", "2100-01-01"),
    "qe_2015_2022": ("2015-03-01", "2022-06-30"),
    "hors_qe": None,   # complementaire de qe
}


def make_enet():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8, 1.0], cv=TimeSeriesSplit(4), max_iter=20000))


def make_xgb():
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        min_child_weight=5, reg_lambda=5.0, random_state=0, n_jobs=2, verbosity=0)


def walk_forward(P, feats, min_train=120, refit=3, window=None, models=("enet", "xgb")):
    """min_train / window en MOIS (un mois = 3 lignes : FR, IT, ES)."""
    months = np.array(sorted(P["month"].unique()))
    X_all = design(P, feats)
    out = []
    last_fit, fitted = None, {}
    for i in range(min_train, len(months)):
        t = months[i]
        if last_fit is None or (i - last_fit) >= refit:
            lo = months[max(0, i - window)] if window else months[0]
            tr = (P["month"] < t) & (P["month"] >= lo)
            fitted = {}
            for name in models:
                mdl = make_enet() if name == "enet" else make_xgb()
                mdl.fit(X_all[tr], P.loc[tr, "spread"])
                fitted[name] = mdl
            last_fit = i
        te = P["month"] == t
        rec = P.loc[te, ["month", "country", "spread", "stress_display"]].copy()
        for name, mdl in fitted.items():
            rec[f"pred_{name}"] = mdl.predict(X_all[te])
        out.append(rec)
    return pd.concat(out).reset_index(drop=True)


def add_naive(O, P):
    prev = P.copy()
    prev["month"] = (prev["month"].dt.to_period("M") + 1).dt.to_timestamp()
    prev = prev[["month", "country", "spread"]].rename(columns={"spread": "pred_naif"})
    # reference 2 : moyenne historique du spread du pays (info disponible a t-1) = "pas de fondamentaux"
    P2 = P.sort_values(["country", "month"]).copy()
    P2["pred_moy"] = P2.groupby("country")["spread"].transform(lambda x: x.expanding().mean().shift(1))
    O = O.merge(prev, on=["month", "country"], how="left")
    return O.merge(P2[["month", "country", "pred_moy"]], on=["month", "country"], how="left")


def subset(O, name):
    if name == "hors_qe":
        a, b = PERIODS["qe_2015_2022"]
        return O[(O["month"] < a) | (O["month"] > b)]
    a, b = PERIODS[name]
    return O[(O["month"] >= a) & (O["month"] <= b)]


def metrics(O, label=""):
    rows = []
    for c in ["tous"] + COUNTRIES:
        D = O if c == "tous" else O[O["country"] == c]
        D = D.dropna(subset=["pred_naif"])
        if len(D) < 6:
            continue
        r = {"groupe": label, "pays": c, "n": len(D)}
        for m in ("enet", "xgb", "naif", "moy"):
            col = f"pred_{m}"
            if col in D:
                e = D["spread"] - D[col]
                r[f"rmse_{m}"] = float(np.sqrt((e ** 2).mean()))
                r[f"mae_{m}"] = float(e.abs().mean())
        for m in ("enet", "xgb"):
            if f"rmse_{m}" in r:
                r[f"rmse_vs_naif_{m}"] = r[f"rmse_{m}"] / r["rmse_naif"]
                r[f"rmse_vs_moy_{m}"] = r[f"rmse_{m}"] / r["rmse_moy"]
        rows.append(r)
    return rows


def mean_reversion(O, col, horizon=6):
    """Le residu (spread - fair value) predit-il la variation FUTURE du spread ? corr(residu_t, s_{t+h} - s_t)."""
    res = []
    for c in COUNTRIES:
        D = O[O["country"] == c].sort_values("month").copy()
        D["resid"] = D["spread"] - D[col]
        D["fut"] = D["spread"].shift(-horizon) - D["spread"]
        D = D.dropna(subset=["resid", "fut"])
        if len(D) > 24:
            res.append(float(np.corrcoef(D["resid"], D["fut"])[0, 1]))
    return float(np.mean(res)) if res else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-train", type=int, default=120)
    ap.add_argument("--refit", type=int, default=3)
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    P = load_panel()
    feats = feature_cols(P)
    print(f"Panel : {len(P)} lignes, {P['month'].min():%Y-%m} -> {P['month'].max():%Y-%m}, variables : {feats}")
    print("Valeurs manquantes (%) :", (P[feats].isna().mean() * 100).round(1).to_dict())

    O = add_naive(walk_forward(P, feats, a.min_train, a.refit), P)
    O.to_csv(RES / "oos_predictions.csv", index=False)

    rows = []
    for name in PERIODS:
        rows += metrics(subset(O, name), name)
    M = pd.DataFrame(rows)
    M.to_csv(RES / "robustness.csv", index=False)
    full = M[(M.groupe == "full")]
    full.to_csv(RES / "metrics.csv", index=False)

    # fenetre glissante (10 ans) vs croissante
    Ow = add_naive(walk_forward(P, feats, a.min_train, a.refit, window=120), P)
    Mw = pd.DataFrame(metrics(Ow, "fenetre_glissante_120m") + metrics(O, "fenetre_croissante"))
    Mw.to_csv(RES / "robustness_window.csv", index=False)

    best = "enet" if (full[full.pays == "tous"]["rmse_enet"].iloc[0] <= full[full.pays == "tous"]["rmse_xgb"].iloc[0]) else "xgb"
    pd.Series({"meilleur_modele": best}).to_json(RES / "best_model.json")
    print("\n=== Metriques hors echantillon (tous pays) ===")
    pd.set_option("display.width", 200)
    print(M[M.pays == "tous"].round(3).to_string(index=False))
    print("\n=== Fenetre glissante vs croissante ===")
    print(Mw[Mw.pays == "tous"].round(3).to_string(index=False))
    print(f"\nMeilleur modele (RMSE hors echantillon) : {best}")
    for m in ("enet", "xgb"):
        print(f"Correlation moyenne residu_t / variation du spread a 6 mois ({m}) : {mean_reversion(O, f'pred_{m}'):.2f}")


if __name__ == "__main__":
    main()
