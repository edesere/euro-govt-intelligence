"""Effet de la communication de la BCE (indice hawkish/dovish des discours).

Test A : l'indice, ajoute comme variable du modele, reduit-il l'erreur hors echantillon ? (walk-forward identique, avec / sans)
Test B : l'indice explique-t-il le RESIDU (spread - fair value) ? correlation avec IC par blocs de 12 mois.
Prudence : indicateur exploratoire (lexique), petit echantillon, correlation != causalite.
Sortie : results/ecb_tests.csv, results/ecb_residual_corr.csv
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

try:
    from common_models import RES, PROC, COUNTRIES, load_panel, feature_cols
    import walkforward as wf
except ImportError:
    from models.common_models import RES, PROC, COUNTRIES, load_panel, feature_cols
    from models import walkforward as wf

warnings.filterwarnings("ignore")


def block_boot_corr(x, y, block=12, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    n_obs = len(x)
    starts = np.arange(0, n_obs - block + 1)
    k = int(np.ceil(n_obs / block))
    out = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, k)])[:n_obs]
        out.append(np.corrcoef(x[idx], y[idx])[0, 1])
    return np.nanpercentile(out, [2.5, 97.5])


def main():
    if not (PROC / "ecb_sentiment_monthly.csv").exists():
        print("Indice BCE indisponible : test ignore.")
        return
    P0 = load_panel()
    P1 = load_panel(with_ecb=True)
    P1 = P1[P1["hawk"].notna() | (P1["month"] < "2000-01-01")]
    f0, f1 = feature_cols(P0), feature_cols(P1)
    print(f"Variables sans BCE : {len(f0)} ; avec BCE : {len(f1)} (hawk = {P1['hawk'].notna().mean()*100:.0f} % renseigne)")

    # ---- Test A
    O0 = wf.add_naive(wf.walk_forward(P0, f0, 120, 3), P0)
    O1 = wf.add_naive(wf.walk_forward(P1, f1, 120, 3), P1)
    rows = []
    for name in ("full", "pre_2012", "post_2012", "qe_2015_2022"):
        a = pd.DataFrame(wf.metrics(wf.subset(O0, name), name)); b = pd.DataFrame(wf.metrics(wf.subset(O1, name), name))
        a, b = a[a.pays == "tous"].iloc[0], b[b.pays == "tous"].iloc[0]
        for m in ("enet", "xgb"):
            rows.append(dict(periode=name, modele=m, rmse_sans=a[f"rmse_{m}"], rmse_avec=b[f"rmse_{m}"],
                             gain_pct=(1 - b[f"rmse_{m}"] / a[f"rmse_{m}"]) * 100))
    A = pd.DataFrame(rows)
    # ---- Placebo : memes modeles avec l'indice DECALE de facon circulaire (meme autocorrelation, aucun lien reel)
    H0 = P1[["month", "hawk"]].drop_duplicates().sort_values("month").reset_index(drop=True)
    rng = np.random.default_rng(0)
    plac = {("full", "enet"): [], ("full", "xgb"): [], ("post_2012", "enet"): [], ("post_2012", "xgb"): []}
    for _ in range(8):
        shift = int(rng.integers(24, len(H0) - 24))
        Hs = H0.copy(); Hs["hawk"] = np.roll(H0["hawk"].values, shift)
        Pp = P1.drop(columns="hawk").merge(Hs, on="month", how="left")
        Op = wf.add_naive(wf.walk_forward(Pp, f1, 120, 3), Pp)
        for (per, m) in plac:
            b = pd.DataFrame(wf.metrics(wf.subset(Op, per), per)); b = b[b.pays == "tous"].iloc[0]
            a = A[(A.periode == per) & (A.modele == m)].iloc[0]
            plac[(per, m)].append((1 - b[f"rmse_{m}"] / a.rmse_sans) * 100)
    A["placebo_moyen_pct"] = [np.mean(plac[(p, m)]) if (p, m) in plac else np.nan for p, m in zip(A.periode, A.modele)]
    A["placebo_max_pct"] = [np.max(plac[(p, m)]) if (p, m) in plac else np.nan for p, m in zip(A.periode, A.modele)]
    A["distinct_du_hasard"] = np.where(A["placebo_max_pct"].isna(), np.nan, (A["gain_pct"] > A["placebo_max_pct"]).astype(float))
    A.to_csv(RES / "ecb_tests.csv", index=False)
    print("\n=== Test A : l'indice BCE comme variable du modele (gain d'erreur ; placebo = indice decale au hasard) ===")
    print(A.round(2).to_string(index=False))

    # ---- Test B : residu (fair value SANS l'indice) vs indice
    best = pd.read_json(RES / "best_model.json", typ="series")["meilleur_modele"]
    O0["resid"] = O0["spread"] - O0[f"pred_{best}"]
    H = P1[["month", "hawk"]].drop_duplicates()
    B = O0.merge(H, on="month")
    rows = []
    for c in COUNTRIES + ["tous"]:
        D = (B if c == "tous" else B[B.country == c]).dropna(subset=["hawk", "resid"]).sort_values("month")
        if len(D) < 36:
            continue
        r = float(np.corrcoef(D["hawk"], D["resid"])[0, 1])
        lo, hi = block_boot_corr(D["hawk"].values, D["resid"].values)
        # ton passe -> residu futur : le ton d'aujourd'hui explique-t-il l'evolution du residu a 3 mois ?
        D["d_resid_3m"] = D.groupby("country")["resid"].shift(-3) - D["resid"]
        E = D.dropna(subset=["d_resid_3m"])
        r3 = float(np.corrcoef(E["hawk"], E["d_resid_3m"])[0, 1])
        rows.append(dict(pays=c, n=len(D), corr_residu=r, ic95_bas=lo, ic95_haut=hi, corr_variation_residu_3m=r3))
    C = pd.DataFrame(rows)
    C.to_csv(RES / "ecb_residual_corr.csv", index=False)
    print("\n=== Test B : correlation indice BCE / residu (IC 95 % par blocs de 12 mois) ===")
    print(C.round(3).to_string(index=False))
    print("\nLecture : un IC qui contient 0 = pas de relation distinguable du hasard.")


if __name__ == "__main__":
    main()
