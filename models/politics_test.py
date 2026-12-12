"""Facteurs politiques propres a chaque pays.

Test A : l'incertitude de politique economique (EPU, pays moins Allemagne) ajoutee au modele reduit-elle l'erreur hors echantillon ?
         (comparaison avec des placebos : meme serie decalee au hasard)
Test B : l'EPU explique-t-elle le residu (spread - fair value) ? correlation + IC par blocs de 12 mois.
Etude d'evenements : le residu moyen autour des elections nationales (6 mois avant / apres) differe-t-il de dates tirees au hasard ?
Sorties : results/politics_tests.csv, politics_corr.csv, election_event_path.csv, election_events.csv, election_summary.csv
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

try:
    from common_models import RES, PROC, ROOT, COUNTRIES, load_panel, feature_cols
    import walkforward as wf
    from ecb_test import block_boot_corr
except ImportError:
    from models.common_models import RES, PROC, ROOT, COUNTRIES, load_panel, feature_cols
    from models import walkforward as wf
    from models.ecb_test import block_boot_corr

warnings.filterwarnings("ignore")
KMIN, KMAX = -6, 6


def event_table(R, elections, col="resid"):
    """R : DataFrame (month, country, resid, ...). Retourne le chemin moyen en temps d'evenement et la table des evenements."""
    rows = []
    for _, e in elections.iterrows():
        D = R[R.country == e.country].set_index("month")[col]
        m0 = pd.Timestamp(e.date).to_period("M").to_timestamp()
        path = {k: D.get(m0 + pd.DateOffset(months=k), np.nan) for k in range(KMIN, KMAX + 1)}
        rows.append(dict(country=e.country, date=e.date, kind=e.kind, snap=int(e.snap), **{f"k{k}": v for k, v in path.items()}))
    return pd.DataFrame(rows)


def window_stats(T):
    pre = T[[f"k{k}" for k in (-3, -2, -1)]].mean(axis=1)
    post = T[[f"k{k}" for k in (0, 1, 2, 3)]].mean(axis=1)
    return pre, post


def permutation_test(R, elections, n=2000, seed=0, col="resid"):
    """Compare le residu moyen avant / apres les vraies elections a celui de dates tirees au hasard (meme nombre par pays)."""
    rng = np.random.default_rng(seed)
    T = event_table(R, elections, col)
    T = T.dropna(subset=[f"k{k}" for k in range(-3, 4)])
    if len(T) < 5:
        return None
    pre, post = window_stats(T)
    obs = dict(n_events=len(T), pre=float(pre.mean()), post=float(post.mean()))
    months = {c: sorted(R[R.country == c]["month"].unique()) for c in COUNTRIES}
    sim_pre, sim_post = [], []
    counts = T.groupby("country").size().to_dict()
    for _ in range(n):
        fake = []
        for c, k in counts.items():
            ms = months[c][6:-6]
            for m in rng.choice(len(ms), k):
                fake.append(dict(country=c, date=ms[m], kind="fake", snap=0))
        Tf = event_table(R, pd.DataFrame(fake), col)
        a, b = window_stats(Tf)
        sim_pre.append(a.mean()); sim_post.append(b.mean())
    sim_pre, sim_post = np.array(sim_pre), np.array(sim_post)
    obs["p_pre"] = float((np.abs(sim_pre) >= abs(obs["pre"])).mean())
    obs["p_post"] = float((np.abs(sim_post) >= abs(obs["post"])).mean())
    return obs


def main():
    if not (PROC / "epu_monthly.csv").exists():
        print("EPU indisponible : test ignore.")
        return
    P0 = load_panel()
    P1 = load_panel(with_epu=True)
    f0, f1 = feature_cols(P0), feature_cols(P1)
    print(f"Variables sans EPU : {len(f0)} ; avec EPU : {len(f1)} (d_epu renseigne a {P1['d_epu'].notna().mean()*100:.0f} %)")

    # ---- Test A
    O0 = wf.add_naive(wf.walk_forward(P0, f0, 120, 3), P0)
    O1 = wf.add_naive(wf.walk_forward(P1, f1, 120, 3), P1)
    rows = []
    for name in ("full", "post_2012"):
        a = pd.DataFrame(wf.metrics(wf.subset(O0, name), name)); b = pd.DataFrame(wf.metrics(wf.subset(O1, name), name))
        a, b = a[a.pays == "tous"].iloc[0], b[b.pays == "tous"].iloc[0]
        for m in ("enet", "xgb"):
            rows.append(dict(periode=name, modele=m, rmse_sans=a[f"rmse_{m}"], rmse_avec=b[f"rmse_{m}"],
                             gain_pct=(1 - b[f"rmse_{m}"] / a[f"rmse_{m}"]) * 100))
    A = pd.DataFrame(rows)
    rng = np.random.default_rng(0)
    months = np.array(sorted(P1["month"].unique()))
    plac = {(p, m): [] for p in ("full", "post_2012") for m in ("enet", "xgb")}
    for _ in range(8):
        shift = int(rng.integers(24, len(months) - 24))
        Pp = P1.copy()
        for c in COUNTRIES:                      # meme decalage circulaire pour les trois pays : meme structure, aucun lien reel
            mask = Pp.country == c
            ser = Pp.loc[mask, "d_epu"].values
            Pp.loc[mask, "d_epu"] = np.roll(ser, shift)
        Op = wf.add_naive(wf.walk_forward(Pp, f1, 120, 3), Pp)
        for (per, m) in plac:
            b = pd.DataFrame(wf.metrics(wf.subset(Op, per), per)); b = b[b.pays == "tous"].iloc[0]
            a = A[(A.periode == per) & (A.modele == m)].iloc[0]
            plac[(per, m)].append((1 - b[f"rmse_{m}"] / a.rmse_sans) * 100)
    A["placebo_moyen_pct"] = [np.mean(plac[(p, m)]) for p, m in zip(A.periode, A.modele)]
    A["placebo_max_pct"] = [np.max(plac[(p, m)]) for p, m in zip(A.periode, A.modele)]
    A["distinct_du_hasard"] = (A["gain_pct"] > A["placebo_max_pct"]).astype(float)
    A.to_csv(RES / "politics_tests.csv", index=False)
    print("\n=== Test A : incertitude politique (EPU) comme variable du modele ===")
    print(A.round(2).to_string(index=False))

    # ---- Test B + etudes d'evenements : residus du modele SANS variable politique
    best = pd.read_json(RES / "best_model.json", typ="series")["meilleur_modele"]
    O0["resid"] = O0["spread"] - O0[f"pred_{best}"]
    U = P1[["month", "country", "d_epu"]]
    B = O0.merge(U, on=["month", "country"])
    rows = []
    for c in COUNTRIES + ["tous"]:
        D = (B if c == "tous" else B[B.country == c]).dropna(subset=["d_epu", "resid"]).sort_values("month")
        if len(D) < 36:
            continue
        r = float(np.corrcoef(D["d_epu"], D["resid"])[0, 1])
        lo, hi = block_boot_corr(D["d_epu"].values, D["resid"].values)
        rows.append(dict(pays=c, n=len(D), corr_residu=r, ic95_bas=lo, ic95_haut=hi))
    pd.DataFrame(rows).to_csv(RES / "politics_corr.csv", index=False)
    print("\n=== Test B : EPU (pays - Allemagne) vs residu ===")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    el = pd.read_csv(ROOT / "data" / "elections.csv", parse_dates=["date"])
    R = B.copy()
    R["resid"] = R["resid"] - R.groupby("country")["resid"].transform("mean")      # ecart au residu moyen du pays
    T = event_table(R, el)
    T.to_csv(RES / "election_events.csv", index=False)
    long = T.melt(id_vars=["country", "date", "kind", "snap"], var_name="k", value_name="resid").dropna(subset=["resid"])
    long["k"] = long["k"].str[1:].astype(int)
    path = long.groupby(["country", "k"])["resid"].agg(["mean", "count"]).reset_index()
    allp = long.groupby("k")["resid"].agg(["mean", "count"]).reset_index().assign(country="tous")
    pd.concat([path, allp]).to_csv(RES / "election_event_path.csv", index=False)
    summ = []
    for lab, sub in (("toutes", el), ("anticipees", el[el.snap == 1]), ("prevues", el[el.snap == 0])):
        res = permutation_test(R, sub)
        if res:
            res["groupe"] = lab
            summ.append(res)
    S = pd.DataFrame(summ)
    S.to_csv(RES / "election_summary.csv", index=False)
    print("\n=== Etude d'evenements : residu moyen (pb) 3 mois avant / apres le mois de l'election, p-valeur vs dates aleatoires ===")
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
