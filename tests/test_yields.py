"""
Tests hors ligne du pipeline. Utilise le fichier rendements_mensuels_apercu.csv déjà téléchargé.
Usage :  python tests/test_yields.py chemin/vers/rendements_mensuels_apercu.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import fetch_yields as fy  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent / "data" / "rendements_mensuels_apercu.csv")
raw = pd.read_csv(path, index_col=0, parse_dates=True)
ecb = pd.DataFrame({c: raw[f"BCE IRS|{c}"] for c in fy.COUNTRIES})
fred = pd.DataFrame({c: raw[f"FRED OECD|{c}"] for c in fy.COUNTRIES})

# 1) Construction nominale
df, info = fy.build_monthly_yields(ecb, fred)
errors, warns = fy.validate(df, ecb, fred)
assert info["start"] == "1991-11-01", info["start"]
assert info["end"] == "2026-10-01", info["end"]
assert len(df) == 420, len(df)
assert not errors, errors
assert abs(df.loc["2026-10-01", "s_IT"] - 126) < 2, df.loc["2026-10-01", "s_IT"]
assert abs(df.loc["2026-10-01", "s_FR"] - 147) < 2, df.loc["2026-10-01", "s_FR"]
assert (df["s_FR"].abs() < 400).all()
print(f"OK 1 : construction nominale, {len(df)} mois, {len(warns)} alerte(s) de saut")

# 2) Un mois manquant dans la BCE doit être comblé par FRED, et compté
ecb_hole = ecb.copy()
ecb_hole.loc["2010-05-01", "IT"] = float("nan")
df2, info2 = fy.build_monthly_yields(ecb_hole, fred)
assert info2["cells_filled_from_fred"] == 1, info2
assert not fy.validate(df2)[0]
print("OK 2 : un trou BCE est comblé par FRED (1 cellule signalée)")

# 3) Un trou impossible à combler doit déclencher une ERREUR
ecb_hole2, fred_hole2 = ecb.copy(), fred.copy()
ecb_hole2.loc["2010-05-01", "IT"] = float("nan")
fred_hole2.loc["2010-05-01", "IT"] = float("nan")
df3, _ = fy.build_monthly_yields(ecb_hole2, fred_hole2)
errs3, _ = fy.validate(df3)
assert any("manquant" in e for e in errs3), errs3
print("OK 3 : un trou irréparable est détecté :", errs3[0])

# 4) Un rendement aberrant doit déclencher une ERREUR
ecb_bad = ecb.copy()
ecb_bad.loc["2015-06-01", "FR"] = 99.0
df4, _ = fy.build_monthly_yields(ecb_bad, fred)
errs4, _ = fy.validate(df4, ecb_bad, fred)
assert any("hors" in e for e in errs4), errs4
print("OK 4 : un rendement aberrant est détecté :", errs4[0])

# 5) Deux sources qui divergent doivent déclencher une ERREUR
fred_shift = fred.copy()
fred_shift["IT"] = fred_shift["IT"] + 0.5
errs5, _ = fy.validate(df, ecb, fred_shift)
assert any("divergent" in e for e in errs5), errs5
print("OK 5 : une divergence entre sources est détectée :", errs5[0])

print("\nTous les tests passent.")
