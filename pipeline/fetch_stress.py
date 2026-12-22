"""
Étape 3 du pipeline : indice de stress de marché (données BCE, quotidiennes), agrégé au mois pour le modèle.

Composantes
  - prime = rendement 10 ans (courbe BCE, tous émetteurs de la zone euro) - rendement 10 ans (courbe AAA), en bp
  - sous-indices du CISS de la BCE (zone euro) : actions, intermédiaires financiers, marché monétaire, obligataire

Construction
  1) chaque composante -> rang percentile sur fenêtre CROISSANTE (à la date t, seulement le passé connu)
  2) agrégation : moyenne simple ("simple") et pondération par corrélation style CISS ("corr")
  3) DEUX versions :
       full   = prime + actions + intermédiaires + monétaire + obligataire   (affichage, interprétation du résidu)
       exsov  = actions + intermédiaires + monétaire                          (pour le modèle : sans la prime
                                                                               souveraine ni le segment obligataire,
                                                                               afin d'éviter la circularité)
  4) moyenne mensuelle pour le modèle (indice = 1er jour du mois, comme les rendements)

Usage :  python pipeline/fetch_stress.py
Sorties : data/processed/stress_daily.csv, stress_monthly.csv, ciss_series_map.csv, stress_meta.json
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from common import PROC_DIR, ecb_csv

MIN_OBS = 250          # jours minimum avant de publier un percentile (environ un an)
LAMBDA = 0.93          # lissage exponentiel des corrélations (valeur du CISS de la BCE)


# ---------- Calculs (testables hors ligne) ----------
def expanding_pct(s, min_obs=MIN_OBS):
    """Rang percentile de chaque valeur parmi toutes les valeurs passées (elle incluse). Aucune donnée future."""
    s = s.dropna()
    a = s.to_numpy(dtype=float)
    out = np.full(len(a), np.nan)
    for i in range(min_obs - 1, len(a)):
        out[i] = (a[: i + 1] <= a[i]).mean()
    return pd.Series(out, index=s.index, name=s.name)


def ciss_style(S, lam=LAMBDA, warmup=60):
    """Agrégation style CISS : (w*s)' C_t (w*s), poids égaux, C_t = corrélations à lissage exponentiel.
    S : DataFrame de percentiles dans [0, 1]. Résultat dans [0, 1] : élevé quand les composantes montent ENSEMBLE."""
    X = S.dropna().to_numpy(dtype=float)
    n, k = X.shape
    out = np.full(n, np.nan)
    if n <= warmup:
        return pd.Series(out, index=S.dropna().index)
    w = np.full(k, 1.0 / k)
    sig = (X[:warmup].T @ X[:warmup]) / warmup           # second moment initial (non centré, comme le CISS)
    for t in range(n):
        x = X[t]
        sig = lam * sig + (1 - lam) * np.outer(x, x)
        d = np.sqrt(np.diag(sig))
        d[d == 0] = 1.0
        C = sig / np.outer(d, d)
        v = w * x
        out[t] = float(v @ C @ v)
    res = pd.Series(out, index=S.dropna().index)
    res.iloc[:warmup] = np.nan
    return res


# Cles reelles BCE (verifiees le 11/12/2026) : SS_xxN = nouveau CISS (historique long, a jour),
# SS_xx = ancienne version (arretee en 2025). Les sous-indices sont en unite CON (contributions).
KEY_MAP = {"SS_EMN": "equity", "SS_FIN": "fi", "SS_MMN": "mm", "SS_BMN": "bond",
           "SS_FXN": "fx", "SS_CIN": "composite",
           "SS_EM": "equity_old", "SS_FI": "fi_old", "SS_MM": "mm_old", "SS_BM": "bond_old",
           "SS_FX": "fx_old", "SS_CI": "composite_old"}


def classify(key, title):
    part = str(key).split(".")[-2] if str(key).count(".") >= 2 else ""
    if part in KEY_MAP:
        return KEY_MAP[part]
    t = f"{key} {title}".lower()
    if "financial intermediar" in t:
        return "fi"
    if "money market" in t:
        return "mm"
    if "equity" in t:
        return "equity"
    if "bond" in t or "government" in t:
        return "bond"
    if "foreign exchange" in t:
        return "fx"
    if "composite" in t or "systemic stress" in t:
        return "composite"
    return "other"


# ---------- Téléchargement ----------
def fetch_premium():
    ser = {}
    for tag, name in (("G_N_A", "aaa"), ("G_N_C", "all")):
        d = ecb_csv(f"YC/B.U2.EUR.4F.{tag}.SV_C_YM.SR_10Y", raw_name=f"ecb_yc_{name}_10y")
        ser[name] = pd.Series(d["OBS_VALUE"].values, index=pd.to_datetime(d["TIME_PERIOD"])).sort_index()
    return ((ser["all"] - ser["aaa"]) * 100).dropna().rename("premium_bp")


def fetch_ciss():
    d = ecb_csv("CISS/D.U2.Z0Z.4F.EC..", raw_name="ecb_ciss_u2_daily")
    d["TIME_PERIOD"] = pd.to_datetime(d["TIME_PERIOD"])
    tcol = next((c for c in ("TITLE_COMPL", "TITLE") if c in d.columns), None)
    rows, series = [], {}
    for key, g in d.groupby("KEY"):
        title = str(g[tcol].iloc[0]) if tcol else ""
        label = classify(key, title)
        rows.append(dict(key=key, titre=title, role=label, debut=g["TIME_PERIOD"].min().date(),
                         fin=g["TIME_PERIOD"].max().date(), n=len(g)))
        s = pd.Series(g["OBS_VALUE"].values, index=g["TIME_PERIOD"]).sort_index()
        if label not in series:
            series[label] = s
    mp = pd.DataFrame(rows)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    mp.to_csv(PROC_DIR / "ciss_series_map.csv", index=False)
    return series, mp


# ---------- Construction ----------
def build_indices(premium, ciss):
    comp = {}
    if premium is not None and len(premium):
        comp["premium"] = premium
    for k in ("equity", "fi", "mm", "bond"):
        if k in ciss:
            comp[k] = ciss[k].rename(k)
    pct = pd.DataFrame({k: expanding_pct(v) for k, v in comp.items()})
    out = pd.DataFrame(index=pct.index)
    sets = {"full": [c for c in ("premium", "equity", "fi", "mm", "bond") if c in pct],
            "exsov": [c for c in ("equity", "fi", "mm") if c in pct]}
    used = {}
    for name, cols in sets.items():
        if len(cols) < 2:
            continue
        sub = pct[cols].dropna()
        out[f"stress_{name}_simple"] = sub.mean(axis=1)
        out[f"stress_{name}_corr"] = ciss_style(sub)
        used[name] = cols
    if premium is not None:
        out["premium_bp"] = premium
    if "composite" in ciss:
        out["ciss_composite"] = ciss["composite"]
    return pct, out, used


def sanity(monthly):
    print("\n=== Controle de coherence (le pic doit tomber sur les crises connues) ===")
    windows = {"crise 2011-2012": ("2011-06-01", "2012-12-01"), "covid mars 2020": ("2020-02-01", "2020-05-01"),
               "choc 2022": ("2022-01-01", "2022-12-01"), "calme 2017-2018": ("2017-01-01", "2018-12-01")}
    for col in [c for c in monthly.columns if c.startswith("stress_")]:
        parts = []
        for lab, (a, b) in windows.items():
            w = monthly.loc[a:b, col].dropna()
            parts.append(f"{lab}: " + (f"max {w.max():.2f} ({w.idxmax():%Y-%m})" if lab != "calme 2017-2018" and len(w)
                                       else (f"moyenne {w.mean():.2f}" if len(w) else "n/a")))
        print(f"{col:24s} " + " | ".join(parts))


def main():
    alerts = []
    try:
        premium = fetch_premium()
        print(f"OK    prime AAA : {premium.index.min().date()} -> {premium.index.max().date()} (n={len(premium)}), "
              f"dernier {premium.iloc[-1]:.1f} bp")
    except Exception as e:  # noqa: BLE001
        premium = None
        alerts.append(f"ECHEC prime AAA : {str(e)[:150]}")
        print(alerts[-1])
        # Repli : la BCE time-out parfois. On reutilise la derniere prime connue (cache = stress_daily.csv precedent)
        # plutot que de recalculer l'indice "full" sans cette composante (ce qui le fausserait en silence).
        try:
            old = pd.read_csv(PROC_DIR / "stress_daily.csv", index_col="date", parse_dates=["date"])
            if "premium_bp" in old and old["premium_bp"].notna().any():
                premium = old["premium_bp"].dropna().rename("premium")
                alerts.append(f"Prime AAA : repli sur la derniere valeur connue ({premium.index.max().date()}), donnees non rafraichies")
                print("REPLI", alerts[-1])
        except Exception as e2:  # noqa: BLE001
            print(f"Pas de cache de prime utilisable : {str(e2)[:100]}")
    try:
        ciss, mp = fetch_ciss()
        print("OK    CISS zone euro : series trouvees")
        print(mp.to_string(index=False))
    except Exception as e:  # noqa: BLE001
        ciss, mp = {}, pd.DataFrame()
        alerts.append(f"ECHEC CISS : {str(e)[:150]}")
        print(alerts[-1])
    missing = [k for k in ("equity", "fi", "mm", "bond") if k not in ciss]
    if ciss and missing:
        alerts.append(f"Sous-indices CISS non reconnus : {missing} -> regarde data/processed/ciss_series_map.csv "
                      f"et colle-moi ce fichier pour corriger la reconnaissance par mots-cles")
        print("ATTENTION", alerts[-1])
    if premium is None and not ciss:
        print("Rien de recupere : arret.")
        sys.exit(1)

    pct, daily, used = build_indices(premium, ciss)
    if daily.empty:
        print("Aucun indice construit (moins de 2 composantes).")
        sys.exit(1)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(PROC_DIR / "stress_daily.csv", index_label="date")
    pct.to_csv(PROC_DIR / "stress_components_daily.csv", index_label="date")     # rang percentile (0-1) de chaque composante
    monthly = daily.resample("MS").mean()
    monthly.to_csv(PROC_DIR / "stress_monthly.csv", index_label="date")

    last = daily.dropna(how="all").index.max()
    age = (pd.Timestamp.today().normalize() - last).days
    if age > 10:
        alerts.append(f"PERIME : derniere date quotidienne {last.date()} (age {age} j)")
    print(f"\nComposantes utilisees : {used}")
    print(f"Derniere date quotidienne : {last.date()}")
    print(daily.tail(3).round(3).to_string())
    sanity(monthly)
    (PROC_DIR / "stress_meta.json").write_text(json.dumps(dict(
        telecharge_le=datetime.now(timezone.utc).isoformat(timespec="seconds"), composantes=used,
        derniere_date=str(last.date()), alertes=alerts), indent=2), encoding="utf-8")
    print("\nAlertes :", "aucune" if not alerts else "")
    for a in alerts:
        print("  -", a)
    print("Ecrit : data/processed/stress_daily.csv, stress_monthly.csv, ciss_series_map.csv, stress_meta.json")


if __name__ == "__main__":
    main()
