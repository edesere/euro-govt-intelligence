"""
Tests hors ligne (aucun réseau) : décalages de publication, glissement annuel, percentile sans anticipation,
agrégation style CISS.   Usage : python tests/test_macro_stress.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import fetch_macro as fm      # noqa: E402
import fetch_stress as fs     # noqa: E402
from common import period_end  # noqa: E402

ok = 0


def check(cond, msg):
    global ok
    assert cond, "ECHEC : " + msg
    ok += 1
    print("ok  -", msg)


# 1) période -> fin de période
check(period_end("2026-10") == pd.Timestamp("2026-10-31"), "mois -> dernier jour du mois")
check(period_end("2026-Q3") == pd.Timestamp("2026-09-30"), "trimestre -> dernier jour du trimestre")
check(period_end("2025") == pd.Timestamp("2025-12-31"), "année -> 31 décembre")

# 2) as-of : donnée mensuelle, décalage 20 jours
months = pd.date_range("2026-07-01", "2026-11-01", freq="MS")
s = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2026-07-31", "2026-08-31", "2026-09-30"]))
p = fm.build_panel({("v", "FR"): s, ("v", "DE"): s * 0}, {"v": 20}, months)
# septembre (période se terminant le 30/09) n'est publié que le 20/10 : visible à fin octobre, pas à fin septembre
check(p.loc["2026-09-01", "v_FR"] == 2.0, "fin septembre : on voit août, pas septembre")
check(p.loc["2026-10-01", "v_FR"] == 3.0, "fin octobre : septembre est publié")
check(np.isnan(p.loc["2026-07-01", "v_FR"]), "fin juillet : juillet n'est pas encore connu")

# 3) as-of : trimestriel, décalage 45 jours
q = pd.Series([5.0], index=pd.to_datetime(["2026-06-30"]))
p = fm.build_panel({("g", "FR"): q, ("g", "DE"): q}, {"g": 45}, months)
check(np.isnan(p.loc["2026-07-01", "g_FR"]), "T2 pas publié fin juillet (30/06 + 45 j = 14/08)")
check(p.loc["2026-08-01", "g_FR"] == 5.0, "T2 publié fin août")

# 4) écart avec l'Allemagne
a = pd.Series([3.0, 4.0], index=pd.to_datetime(["2026-07-31", "2026-08-31"]))
b = pd.Series([1.0, 1.5], index=a.index)
p = fm.build_panel({("d", "IT"): a, ("d", "DE"): b}, {"d": 0}, months)
check(abs(p.loc["2026-08-01", "d_d_IT"] - 2.5) < 1e-12, "écart IT - DE correct")

# 5) glissement annuel
try:
    idx = pd.date_range("2024-01-31", periods=14, freq="ME")
except ValueError:  # pandas < 2.2
    idx = pd.date_range("2024-01-31", periods=14, freq="M")
lvl = pd.Series(np.arange(100.0, 114.0), index=idx)
y = fm.yoy(lvl)
check(abs(y.iloc[0] - (112 / 100 - 1) * 100) < 1e-9, "glissement annuel = niveau / niveau 12 mois avant - 1")

# 6) percentile sans anticipation
rng = np.random.default_rng(0)
x = pd.Series(rng.normal(size=600).cumsum(), index=pd.bdate_range("2020-01-01", periods=600), name="x")
full = fs.expanding_pct(x, min_obs=50)
part = fs.expanding_pct(x.iloc[:400], min_obs=50)
check(np.allclose(full.iloc[:400].dropna().to_numpy(), part.dropna().to_numpy()),
      "le percentile à t ne change pas quand on ajoute du futur (pas d'anticipation)")
check(full.dropna().between(0, 1).all(), "percentiles dans [0, 1]")
check(abs(fs.expanding_pct(pd.Series(np.arange(300.0)), min_obs=10).iloc[-1] - 1.0) < 1e-12,
      "une série qui monte toujours est au percentile 100 %")

# 7) agrégation style CISS
S = pd.DataFrame(rng.uniform(size=(500, 3)), index=pd.bdate_range("2020-01-01", periods=500), columns=list("abc"))
c = fs.ciss_style(S).dropna()
check(c.between(-1e-12, 1 + 1e-12).all(), "indice style CISS dans [0, 1]")
S1 = pd.DataFrame(np.ones((300, 3)), index=pd.bdate_range("2020-01-01", periods=300), columns=list("abc"))
check(abs(fs.ciss_style(S1).dropna().iloc[-1] - 1.0) < 1e-9, "tout au maximum -> indice = 1")
common = rng.uniform(size=400)
Sc = pd.DataFrame({k: 0.5 * common + 0.5 * rng.uniform(size=400) for k in "abc"}, index=pd.bdate_range("2020-01-01", periods=400))
Si = pd.DataFrame(rng.uniform(size=(400, 3)), index=Sc.index, columns=list("abc"))
check(fs.ciss_style(Sc).dropna().mean() > fs.ciss_style(Si).dropna().mean(),
      "composantes qui bougent ensemble -> indice plus élevé qu'indépendantes (même niveau moyen)")

# 8) reconnaissance des sous-indices CISS
check(fs.classify("CISS.D.U2.Z0Z.4F.EC.SS_EQ.IDX", "Equity market sub-index") == "equity", "classe actions")
check(fs.classify("k", "Financial intermediaries sub-index") == "fi", "classe intermédiaires financiers")
check(fs.classify("k", "Composite Indicator of Systemic Stress") == "composite", "classe indice composite")
check(fs.classify("CISS.D.U2.Z0Z.4F.EC.SS_MMN.CON", "x") == "mm" and fs.classify("CISS.D.U2.Z0Z.4F.EC.SS_BMN.CON", "x") == "bond", "cles BCE reelles (nouveau CISS)")

print(f"\n{ok} tests OK")
