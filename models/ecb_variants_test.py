"""Compare les variantes de l'indice hawkish / dovish de la BCE avec les MEMES criteres.

Pour chaque variante (pipeline/ecb_variants.py) :
  1. controle des 4 episodes connus (2011 hausses, 2012 Draghi, 2015-16 QE, 2022-23 resserrement)
  2. correlation avec le residu (spread - fair value, walk-forward sans l'indice), IC 95 % par blocs de 12 mois
  3. correlation avec la VARIATION future du residu a 3 mois (le ton predit-il quelque chose ?)
  4. correlation avec la variation FUTURE du taux de depot de la BCE a 6 mois (reference externe : l'indice annonce-t-il
     ce que la BCE fait vraiment ?)
  5. test A : variante ajoutee comme variable du modele (walk-forward), gain d'erreur vs 3 placebos (indice decale)
Puis une experience a part : un lexique APPRIS sur les textes (regression Ridge sur tf-idf, entrainee avant 2014-06,
evaluee apres 2015-01 sur la variation du taux de depot a 6 mois), compare au lexique manuel.

Prudence (inscrite dans la sortie) : on compare ~9 variantes -> risque de tomber sur un gain par hasard. Une variante n'est
retenue que si elle bat le MAX des placebos ET que l'IC de sa correlation avec le residu exclut 0 ET qu'elle passe les 4 episodes.
Sorties : results/ecb_variants.csv, results/ecb_learned_terms.csv, results/ecb_learned_summary.json,
          data/processed/ecb_policy_rate.csv (cache du taux de depot)
Option --quick : saute le test A (rapide, pour verifier le code).
"""
from __future__ import annotations

import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from common_models import RES, PROC, load_panel, feature_cols
    import walkforward as wf
    from ecb_test import block_boot_corr
except ImportError:
    from models.common_models import RES, PROC, load_panel, feature_cols
    from models import walkforward as wf
    from models.ecb_test import block_boot_corr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "pipeline"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
RAW = ROOT / "data" / "raw"
VARIANTS = ["hawk_base_3m", "hawk_spk_3m", "hawk_centred_3m", "hawk_z_3m", "hawk_spk_z_3m", "hawk_surprise_3m",
            "pol_3m", "risk_3m", "frag_3m"]
EPISODES = [("2011-03-01", "2011-07-31", +1), ("2012-07-01", "2012-10-31", -1),
            ("2015-01-01", "2016-06-30", -1), ("2022-06-01", "2023-09-30", +1)]
VARIANTS_R2 = ["hawk_base_3m", "hawk_z_3m", "hawk_dir_3m", "hawk_topic_3m", "hawk_spkadj_3m", "hawk_all_3m"]
N_PLACEBO = 3
YIELD2Y_URL = "https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y"
RATE_URL = "https://data-api.ecb.europa.eu/service/data/FM/B.U2.EUR.4F.KR.DFR.LEV"


# ------------------------------------------------------------------ donnees
def load_policy_rate() -> pd.Series | None:
    """Taux de la facilite de depot BCE, mensuel (derniere valeur du mois). Cache dans data/processed."""
    cache = PROC / "ecb_policy_rate.csv"
    try:
        try:
            from common import http_get
        except ImportError:
            from pipeline.common import http_get
        txt = http_get(RATE_URL, {"format": "csvdata", "startPeriod": "1999-01"}, timeout=120)
        d = pd.read_csv(io.StringIO(txt))
        s = pd.Series(d["OBS_VALUE"].values, index=pd.to_datetime(d["TIME_PERIOD"])).sort_index().astype(float)
        m = s.resample("MS").last().ffill()
        m.rename("dfr").to_csv(cache, index_label="month")
        return m
    except Exception as e:  # noqa: BLE001
        print(f"Taux directeur : telechargement impossible ({str(e)[:80]}) ; essai du cache.")
    if cache.exists():
        c = pd.read_csv(cache, index_col=0, parse_dates=True)["dfr"]
        return c
    return None


def load_speech_texts() -> pd.DataFrame | None:
    """Texte des discours : fichier brut telecharge par l'etape fetch_speeches (meme execution)."""
    files = sorted(RAW.glob("ecb_speeches_*.csv"))
    if not files:
        return None
    try:
        from ecb_variants import fix_mojibake
    except ImportError:
        from pipeline.ecb_variants import fix_mojibake
    df = pd.read_csv(files[-1], sep="|", engine="python", on_bad_lines="skip")
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "contents"])
    return df[df["date"] >= "1999-01-01"].sort_values("date").reset_index(drop=True)


# ------------------------------------------------------------------ criteres
def episodes_ok(x: pd.Series) -> float:
    mu = x.mean()
    ok = [((x.loc[a:b].mean() - mu) * sg > 0) for a, b, sg in EPISODES]
    return float(sum(ok))


def corr_with_ci(a, b):
    D = pd.concat([a, b], axis=1).dropna()
    if len(D) < 36:
        return np.nan, np.nan, np.nan, len(D)
    r = float(np.corrcoef(D.iloc[:, 0], D.iloc[:, 1])[0, 1])
    lo, hi = block_boot_corr(D.iloc[:, 0].values, D.iloc[:, 1].values)
    return r, lo, hi, len(D)


def residual_panel() -> pd.DataFrame:
    O = pd.read_csv(RES / "oos_predictions.csv", parse_dates=["month"])
    best = pd.read_json(RES / "best_model.json", typ="series")["meilleur_modele"]
    O["resid"] = O["spread"] - O[f"pred_{best}"]
    O = O.sort_values(["country", "month"])
    O["d_resid_3m"] = O.groupby("country")["resid"].shift(-3) - O["resid"]
    return O


def test_a(var: str, rows_base: dict):
    """Gain d'erreur hors echantillon en ajoutant la variante au modele, et placebos (variante decalee circulairement)."""
    P0 = load_panel()
    f0 = feature_cols(P0)
    P1 = load_panel(with_ecb=True, ecb_col=var)
    P1 = P1[P1["hawk"].notna() | (P1["month"] < "2000-01-01")]
    f1 = feature_cols(P1)
    if "O0" not in rows_base:
        rows_base["O0"] = wf.add_naive(wf.walk_forward(P0, f0, 120, 3), P0)
    O0 = rows_base["O0"]
    O1 = wf.add_naive(wf.walk_forward(P1, f1, 120, 3), P1)

    def rm(O, per, m):
        b = pd.DataFrame(wf.metrics(wf.subset(O, per), per))
        return b[b.pays == "tous"].iloc[0][f"rmse_{m}"]

    out = {}
    H0 = P1[["month", "hawk"]].drop_duplicates().sort_values("month").reset_index(drop=True)
    rng = np.random.default_rng(0)
    plac = {(per, m): [] for per in ("full", "post_2012") for m in ("enet", "xgb")}
    for _ in range(N_PLACEBO):
        shift = int(rng.integers(24, len(H0) - 24))
        Hs = H0.copy()
        Hs["hawk"] = np.roll(H0["hawk"].values, shift)
        Pp = P1.drop(columns="hawk").merge(Hs, on="month", how="left")
        Op = wf.add_naive(wf.walk_forward(Pp, f1, 120, 3), Pp)
        for (per, m) in plac:
            plac[(per, m)].append((1 - rm(Op, per, m) / rm(O0, per, m)) * 100)
    for per in ("full", "post_2012"):
        for m in ("enet", "xgb"):
            g = (1 - rm(O1, per, m) / rm(O0, per, m)) * 100
            out[f"gain_{m}_{per}_pct"] = g
            out[f"placebo_max_{m}_{per}_pct"] = float(np.max(plac[(per, m)]))
    return out



# ------------------------------------------------------------------ arbitre : rendement a 2 ans quotidien
def load_yield_2y() -> pd.Series | None:
    """Rendement a 2 ans AAA de la zone euro, quotidien (courbe des taux de la BCE). Cache dans data/processed."""
    cache = PROC / "ecb_yield2y_daily.csv"
    try:
        try:
            from common import http_get
        except ImportError:
            from pipeline.common import http_get
        txt = http_get(YIELD2Y_URL, {"format": "csvdata", "startPeriod": "1999-01-01"}, timeout=180)
        d = pd.read_csv(io.StringIO(txt))
        y = pd.Series(d["OBS_VALUE"].values, index=pd.to_datetime(d["TIME_PERIOD"])).sort_index().astype(float)
        y.rename("y2").to_csv(cache, index_label="date")
        return y
    except Exception as e:  # noqa: BLE001
        print(f"Rendement 2 ans : telechargement impossible ({str(e)[:80]}) ; essai du cache.")
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)["y2"]
    return None


def _cluster_t(x, y, groups):
    """Pente de y sur x et t robuste (erreurs groupees par mois)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    xc = x - x.mean(); yc = y - y.mean()
    b = (xc * yc).sum() / (xc ** 2).sum()
    e = yc - b * xc
    df = pd.DataFrame({"s": xc * e, "g": groups}).groupby("g")["s"].sum()
    se = np.sqrt((df ** 2).sum()) / (xc ** 2).sum()
    return float(b), float(b / se) if se > 0 else np.nan


def event_study(S: pd.DataFrame, y2: pd.Series, n_perm: int = 500):
    """Le ton d'un discours annonce-t-il le mouvement du rendement a 2 ans (anticipations de taux) dans les 2 jours suivants ?
    Variation = rendement a J+2 - rendement a J-1 (en pb). Pente et t groupes par mois ; p-value par permutation du ton
    au sein de chaque annee (meme saison, meme volatilite, aucun lien reel)."""
    days = y2.dropna().index
    pos = days.searchsorted(S["date"].values, side="left")        # premier jour de cotation >= date du discours
    ok = (pos >= 1) & (pos + 2 < len(days))
    S = S.loc[ok].copy()
    pos = pos[ok]
    vals = y2.dropna().values
    S["dy"] = (vals[pos + 2] - vals[pos - 1]) * 100
    S["month"] = S["date"].dt.to_period("M").astype(str)
    S["year"] = S["date"].dt.year
    rng = np.random.default_rng(0)
    rows = []
    subsets = {"tous": S.index == S.index, "directoire": S["spk_w"] > 1, "sujet_dense (haut)": S["mp_dens"] >= S["mp_dens"].median(),
               "sujet_dense (bas)": S["mp_dens"] < S["mp_dens"].median(), "depuis 2009": S["date"] >= "2009-01-01"}
    for tone in ("net", "net_dir", "net_dir_adj"):
        for name, mask in subsets.items():
            D = S[np.asarray(mask)].dropna(subset=[tone, "dy"])
            if len(D) < 80:
                continue
            b, t = _cluster_t(D[tone], D["dy"], D["month"])
            r = float(np.corrcoef(D[tone], D["dy"])[0, 1])
            cnt = 0
            for _ in range(n_perm):
                sh = D.groupby("year")[tone].transform(lambda z: rng.permutation(z.values))
                if abs(np.corrcoef(sh, D["dy"])[0, 1]) >= abs(r):
                    cnt += 1
            rows.append(dict(ton=tone, sous_echantillon=name, n=len(D), corr=r, pente_pb_par_unite=b, t_groupe_mois=t,
                             p_permutation=(cnt + 1) / (n_perm + 1)))
    R = pd.DataFrame(rows)
    R.to_csv(RES / "ecb_event_study.csv", index=False)
    return R

# ------------------------------------------------------------------ lexique appris
def learned_lexicon(texts: pd.DataFrame, rate: pd.Series | None, S: pd.DataFrame):
    if texts is None or rate is None:
        return None
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import RidgeCV

    T = texts.copy()
    T["month"] = T["date"].dt.to_period("M").dt.to_timestamp()
    fut = rate.shift(-6) - rate
    T["y"] = T["month"].map(fut)
    T = T.dropna(subset=["y"])
    tr = T[T["date"] <= "2014-06-30"]
    te = T[T["date"] >= "2015-01-01"]
    if len(tr) < 200 or len(te) < 100:
        return None
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_df=0.5, stop_words="english", sublinear_tf=True,
                          max_features=60000)
    Xtr = vec.fit_transform(tr["contents"].astype(str))
    mdl = RidgeCV(alphas=[0.3, 1, 3, 10, 30]).fit(Xtr, tr["y"].values)
    p = mdl.predict(vec.transform(te["contents"].astype(str)))
    te = te.assign(pred=p)
    # meme jeu de discours : score du lexique manuel
    lex_net = S.set_index(["date", "title"])["net"]
    te["lex"] = [lex_net.get((d, t_), np.nan) for d, t_ in zip(te["date"], te["title"].astype(str).str[:140])]
    r_learn = float(np.corrcoef(te["pred"], te["y"])[0, 1])
    ok = te.dropna(subset=["lex"])
    r_lex = float(np.corrcoef(ok["lex"], ok["y"])[0, 1]) if len(ok) > 30 else np.nan
    r_learn_same = float(np.corrcoef(ok["pred"], ok["y"])[0, 1]) if len(ok) > 30 else np.nan
    # excluant 2022-2023 (un seul episode domine) : 2015-2021
    sub = te[te["date"] <= "2021-12-31"]
    r_learn_ex22 = float(np.corrcoef(sub["pred"], sub["y"])[0, 1]) if sub["y"].std() > 0 else np.nan
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(mdl.coef_)
    terms = pd.DataFrame({"terme": np.r_[names[order[-25:]][::-1], names[order[:25]]],
                          "coef": np.r_[mdl.coef_[order[-25:]][::-1], mdl.coef_[order[:25]]],
                          "sens": ["hausse de taux a venir"] * 25 + ["baisse de taux a venir"] * 25})
    terms.to_csv(RES / "ecb_learned_terms.csv", index=False)
    summ = dict(n_train=int(len(tr)), n_test=int(len(te)), alpha=float(mdl.alpha_), corr_test_learned=r_learn,
                corr_test_lexicon_same_speeches=r_lex, corr_test_learned_same_speeches=r_learn_same,
                corr_test_learned_2015_2021=r_learn_ex22,
                note="Test 2015+ : essentiellement deux episodes (assouplissement 2015-16, resserrement 2022-23).")
    json.dump(summ, open(RES / "ecb_learned_summary.json", "w"), indent=1)
    return summ


# ------------------------------------------------------------------ principal
def main(quick: bool = False, round_: int = 1):
    VARS = VARIANTS_R2 if round_ == 2 else VARIANTS
    M = pd.read_csv(PROC / "ecb_sentiment_monthly.csv", index_col=0, parse_dates=True)
    miss = [v for v in VARS if v not in M.columns]
    if miss:
        print("Variantes absentes (relancer fetch_speeches) :", miss)
        return
    R = residual_panel()
    rate = load_policy_rate()
    fut_rate = (rate.shift(-6) - rate) if rate is not None else None
    base_cache = {}
    rows = []
    for v in VARS:
        x = M[v]
        row = dict(variante=v, n_mois=int(x.notna().sum()),
                   episodes_ok_sur_4=episodes_ok(x) if v not in ("risk_3m", "frag_3m") else np.nan,
                   couverture_lexique=float(M["pct_scored_lex"].mean()) if "pct_scored_lex" in M else np.nan,
                   couverture_variante=float(M["pct_scored_dir"].mean()) if ("pct_scored_dir" in M and v.startswith("hawk_") and v not in ("hawk_base_3m", "hawk_z_3m")) else (float(M["pct_scored_lex"].mean()) if "pct_scored_lex" in M else np.nan),
                   corr_avec_base=float(x.corr(M["hawk_base_3m"])))
        B = R.merge(x.rename("x"), left_on="month", right_index=True).dropna(subset=["x", "resid"]).sort_values("month")
        r, lo, hi, n = corr_with_ci(B["x"], B["resid"])
        row.update(corr_residu=r, ic95_bas=lo, ic95_haut=hi)
        E = B.dropna(subset=["d_resid_3m"])
        row["corr_var_residu_3m"] = float(np.corrcoef(E["x"], E["d_resid_3m"])[0, 1]) if len(E) > 36 else np.nan
        if fut_rate is not None:
            D = pd.concat([x.rename("x"), fut_rate.rename("f")], axis=1).dropna()
            row["corr_taux_futur_6m"] = float(D["x"].corr(D["f"])) if len(D) > 36 else np.nan
            D2 = D[D.index >= "2015-01-01"]
            row["corr_taux_futur_6m_2015plus"] = float(D2["x"].corr(D2["f"])) if len(D2) > 36 else np.nan
        if not quick:
            try:
                row.update(test_a(v, base_cache))
            except Exception as e:  # noqa: BLE001
                print(f"test A impossible pour {v} : {str(e)[:100]}")
        rows.append(row)
        print(f"  {v:18s} fait")
    T = pd.DataFrame(rows)
    # regle de retenue (fixee a l'avance, cf. docstring)
    keep = []
    for _, r in T.iterrows():
        c1 = r.get("episodes_ok_sur_4") == 4
        c2 = (r["ic95_bas"] > 0) or (r["ic95_haut"] < 0)
        c3 = (r.get("gain_xgb_full_pct", np.nan) > r.get("placebo_max_xgb_full_pct", np.inf)) or \
             (r.get("gain_enet_full_pct", np.nan) > r.get("placebo_max_enet_full_pct", np.inf))
        keep.append(bool(c1 and c2 and c3))
    T["retenue_regle"] = keep
    T.to_csv(RES / ("ecb_variants_r2.csv" if round_ == 2 else "ecb_variants.csv"), index=False)
    print("\n=== Variantes de l'indice BCE (memes criteres pour toutes) ===")
    print(T.round(3).T.to_string())
    print("\nRegle de retenue : 4/4 episodes ET IC de la correlation avec le residu excluant 0 ET gain > max des placebos.")
    print("Attention : ~9 variantes comparees -> un 'succes' isole peut etre du hasard.")
    S = pd.read_csv(PROC / "ecb_speeches_scored.csv", parse_dates=["date"])
    if round_ == 2:
        y2 = load_yield_2y()
        if y2 is None or "net_dir" not in S:
            print("Arbitre (rendement 2 ans) indisponible.")
        else:
            R = event_study(S, y2)
            print("\n=== Etude d'evenements : ton du discours vs variation du rendement 2 ans (J-1 -> J+2, pb) ===")
            print(R.round(3).to_string(index=False))
            print("Lecture : p_permutation < 0.05 et pente > 0 = le ton annonce une hausse des anticipations de taux.")
        return
    # lexique appris
    texts = load_speech_texts()
    summ = learned_lexicon(texts, rate, S)
    print("\n=== Lexique appris (Ridge/tf-idf, entraine avant 2014-06, teste apres 2015-01) ===")
    print(json.dumps(summ, indent=1) if summ else "indisponible (textes ou taux manquants)")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv, round_=2 if "--round2" in sys.argv else 1)
