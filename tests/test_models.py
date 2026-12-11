"""Tests hors ligne du walk-forward sur donnees synthetiques (pas de reseau)."""
import sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
import common_models as cm
import walkforward as wf

ok = True
def check(c, msg):
    global ok
    print(("ok  - " if c else "ECHEC - ") + msg)
    ok &= bool(c)

rng = np.random.default_rng(0)
idx = pd.date_range("1999-01-01", "2020-12-01", freq="MS")
n = len(idx)
tmp = Path(tempfile.mkdtemp())
y = pd.DataFrame({"month": idx})
m = pd.DataFrame({"month": idx})
s = pd.DataFrame({"month": idx, "stress_exsov_corr": rng.uniform(0, 1, n), "stress_full_corr": rng.uniform(0, 1, n)})
for c in ["FR", "IT", "ES"]:
    d1, d2 = rng.normal(0, 1, n).cumsum() * 0.1, rng.normal(0, 1, n)
    m[f"d_unemp_{c}"] = d1
    m[f"d_hicp_yoy_{c}"] = d2
    y[f"s_{c}"] = 50 + 20 * d1 + 10 * s["stress_exsov_corr"] + rng.normal(0, 3, n)
for name, df in (("yields_monthly.csv", y), ("macro_monthly.csv", m), ("stress_monthly.csv", s)):
    df.to_csv(tmp / name, index=False)
cm.PROC = tmp

P = cm.load_panel()
feats = cm.feature_cols(P)
check(set(feats) == {"d_unemp", "d_hicp_yoy", "stress"}, f"variables detectees : {feats}")
check(len(P) == 3 * n, "3 pays x mois")

O = wf.add_naive(wf.walk_forward(P, feats, min_train=120, refit=24), P)
check(O["month"].min() == idx[120], "premiere prediction apres 120 mois d'apprentissage")
met = pd.DataFrame(wf.metrics(O, "full"))
r = met[met.pays == "tous"].iloc[0]
check(r["rmse_enet"] < r["rmse_naif"] * 1.5 and r["rmse_enet"] < 15, f"Elastic Net raisonnable (rmse {r['rmse_enet']:.1f})")

# pas de look-ahead : modifier les spreads FUTURS ne change pas les predictions passees
t_cut = idx[200]
P2 = P.copy()
P2.loc[P2["month"] >= t_cut, "spread"] += 1000.0
O2 = wf.walk_forward(P2, feats, min_train=120, refit=24)
a = O[O["month"] < t_cut].sort_values(["month", "country"])["pred_enet"].values
b = O2[O2["month"] < t_cut].sort_values(["month", "country"])["pred_enet"].values
check(np.allclose(a, b), "aucun look-ahead : predictions passees inchangees si le futur change")
print("\nTous les tests passent." if ok else "\nDES TESTS ECHOUENT.")
sys.exit(0 if ok else 1)
