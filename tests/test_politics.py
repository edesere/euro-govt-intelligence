"""Tests hors ligne : EPU sans look-ahead, calendrier des elections, etude d'evenements."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "models"))
import fetch_politics as fp
import politics_test as pt

ok = True
def check(c, msg):
    global ok
    print(("ok  - " if c else "ECHEC - ") + msg); ok &= bool(c)

rng = np.random.default_rng(0)
idx = pd.date_range("1999-01-01", "2026-10-01", freq="MS")
raw = {c: pd.Series(100 * np.exp(rng.normal(0, .2, len(idx))), index=idx) for c in ["DE", "FR", "IT", "ES"]}
o = fp.build(raw)
raw2 = {c: s.copy() for c, s in raw.items()}; raw2["FR"].iloc[-30:] *= 5
o2 = fp.build(raw2)
check(np.allclose(o["d_epu_FR"].iloc[:-30].dropna(), o2["d_epu_FR"].iloc[:-30].dropna()), "EPU : aucun look-ahead (le futur ne change pas le passe)")
check(o["d_epu_FR"].iloc[:36].isna().all(), "EPU : pas de valeur avant 36 mois d'historique + 1 mois de delai")

el = pd.read_csv(ROOT / "data" / "elections.csv", parse_dates=["date"])
check(set(el.country) == {"FR", "IT", "ES"} and len(el) > 20, f"calendrier : {len(el)} elections")
check(el.date.min() >= pd.Timestamp("1999-01-01") and el.date.max() <= pd.Timestamp("2026-12-31"), "calendrier : dates plausibles")

# etude d'evenements : un choc place APRES les vraies elections doit etre detecte
months = pd.date_range("2009-01-01", "2026-10-01", freq="MS")
R = pd.concat([pd.DataFrame({"month": months, "country": c, "resid": rng.normal(0, 5, len(months))}) for c in ["FR", "IT", "ES"]])
ev = pd.DataFrame({"country": ["FR", "IT", "ES"] * 4, "date": list(pd.date_range("2011-06-01", periods=12, freq="365D")),
                   "kind": "x", "snap": 0})
for _, e in ev.iterrows():
    m0 = e.date.to_period("M").to_timestamp()
    mask = (R.country == e.country) & (R.month >= m0) & (R.month <= m0 + pd.DateOffset(months=3))
    R.loc[mask, "resid"] += 40
res = pt.permutation_test(R, ev, n=300)
check(res is not None and res["post"] > 20 and res["p_post"] < 0.05, f"choc injecte detecte (post={res['post']:.0f}, p={res['p_post']:.3f})")
R2 = R.copy(); R2["resid"] = rng.normal(0, 5, len(R2))
res2 = pt.permutation_test(R2, ev, n=300)
check(res2["p_post"] > 0.05, f"bruit pur : pas de faux positif (p={res2['p_post']:.2f})")
print("\nTous les tests passent." if ok else "\nDES TESTS ECHOUENT.")
sys.exit(0 if ok else 1)
