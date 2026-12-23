"""Tests des variantes de l'indice BCE : pas de regard vers le futur, ponderation par orateur, axes, encodage."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import ecb_variants as v  # noqa: E402

ok = 0


def check(name, cond):
    global ok
    print(("ok  - " if cond else "ECHEC - ") + name)
    assert cond, name
    ok += 1


def fake(n_months=120, seed=0):
    rng = np.random.default_rng(seed)
    H = ["raise interest rates", "tighten policy", "upside risks to inflation", "price pressures"]
    D = ["asset purchases", "downside risks", "fragmentation", "accommodative", "weak growth"]
    rows = []
    for d in pd.date_range("2010-01-15", periods=n_months, freq="MS") + pd.Timedelta(days=14):
        for k in range(3):
            ph = list(rng.choice(H + D, 10)) + ["the", "of", "and", "to", "in", "a", "is", "that"] * 10
            rows.append(dict(date=d + pd.Timedelta(days=k), speakers=rng.choice(["Christine Lagarde", "Klaas Knot"]),
                             title=f"t{d:%Y%m}{k}", contents=" ".join(ph)))
    return pd.DataFrame(rows)


check("encodage : 'Vujčić' reparé", v.fix_mojibake("Boris Vujčić".encode("utf-8").decode("latin-1")) == "Boris Vujčić")
check("texte deja correct inchange", v.fix_mojibake("Christine Lagarde") == "Christine Lagarde")
check("poids orateur : Lagarde x3", v.speaker_weight("Christine Lagarde") == 3.0)
check("poids orateur : accents et co-orateurs", v.speaker_weight("Klaas Knot, Isabel Schnabel") == 3.0)
check("poids orateur : gouverneur national x1", v.speaker_weight("Klaas Knot") == 1.0)
check("pas de faux positif sur 'Plane'", v.speaker_weight("John Plane") == 1.0)

S = v.score_speeches(fake())
check("colonnes de notation presentes", {"hp", "dp", "hr", "dr", "frag", "spk_w", "net"} <= set(S.columns))
r = v.score_speech("we will not raise interest rates but see downside risks and fragmentation and weak growth")
check("axe risques separe de l'axe politique", r["hr"] + r["dr"] >= 2 and r["dp"] + r["hp"] >= 1)
check("fragmentation comptee", v.score_speech("fragmentation and spreads and TPI")["frag"] == 3)

M = v.monthly_variants(S)
for c in ["hawk_net_3m", "hawk_base_3m", "hawk_spk_3m", "hawk_centred_3m", "hawk_z_3m", "hawk_spk_z_3m", "hawk_surprise_3m",
          "pol_3m", "risk_3m", "frag_3m"]:
    check(f"variante {c} presente", c in M.columns)
check("colonne historique = base", M["hawk_net_3m"].equals(M["hawk_base_3m"]))

# Pas de look-ahead : modifier les discours futurs ne change pas le passe
cut = pd.Timestamp("2016-01-01")
S2 = S.copy()
fut = S2["date"] >= cut
S2.loc[fut, ["hawk", "dove"]] = S2.loc[fut, ["dove", "hawk"]].values
S2.loc[fut, "net"] = -S2.loc[fut, "net"]
M2 = v.monthly_variants(S2)
past = M.index < cut - pd.DateOffset(months=1)
for c in ["hawk_centred_3m", "hawk_z_3m", "hawk_spk_z_3m", "hawk_surprise_3m"]:
    a, b = M.loc[past, c], M2.loc[past, c]
    check(f"{c} : le futur ne change pas le passe", np.allclose(a.fillna(-9), b.fillna(-9)))
check("centrage : moyenne proche de 0", abs(M["hawk_centred_3m"].dropna().mean()) < 0.15)
# ---- tour 2 : regles de direction, sujet, orateur
import ecb_direction as dd  # noqa: E402

check("direction : inflation en hausse = faucon", dd.score_direction("inflation has risen sharply") == (1, 0))
check("direction : croissance en baisse = colombe", dd.score_direction("growth is slowing") == (0, 1))
check("direction : negation inverse", dd.score_direction("inflation is not rising") == (0, 1))
check("direction : pas de ponctuation franchie", dd.score_direction("inflation. rising") == (0, 0))
check("direction : pas de double compte avec le lexique", dd.score_direction("high inflation") == (0, 0))
check("langue : anglais detecte", dd.is_english("the council decided that the rates are in line with the outlook for this year"))
check("langue : allemand ecarte", not dd.is_english("Der Rat hat beschlossen, dass die Zinsen unveraendert bleiben und wir sehen"))
check("densite : hors sujet < sujet", dd.mp_density("payments and cards and wallets") < dd.mp_density("monetary policy and inflation and interest rates"))
for c in ["hawk_dir_3m", "hawk_topic_3m", "hawk_spkadj_3m", "hawk_all_3m", "pct_scored_dir"]:
    check(f"variante {c} presente", c in M.columns)
check("couverture : regles de direction >= lexique seul", M["pct_scored_dir"].mean() >= M["pct_scored_lex"].mean() - 0.05)
# correction par orateur : le futur ne change pas le passe
S3 = S.copy()
late = S3["date"] >= cut
S3.loc[late, "net_dir"] = 1.0
a = v._speaker_adjust(S.assign(net_dir=S["net_dir"]))
b = v._speaker_adjust(S3)
past_idx = S["date"] < cut
check("correction orateur : aucun regard vers le futur", np.allclose(a[past_idx].fillna(-9), b[past_idx].fillna(-9)))
print(f"\n{ok} tests OK")
