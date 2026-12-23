"""Variantes de l'indice hawkish / dovish de la BCE (fonctions pures, sans reseau).

Variantes construites a partir des memes discours et du meme lexique (pipeline/ecb_lexicon.py) :
  hawk_base_3m      indice actuel (reference)
  hawk_spk_3m       pondere par l'orateur : x3 pour le Directoire (president, vice-president, membres), x1 sinon
  hawk_centred_3m   ton moins sa moyenne des 60 mois PRECEDENTS (0 = ton habituel de la BCE a cette epoque)
  hawk_z_3m         idem, divise par l'ecart-type des 60 mois precedents
  hawk_spk_z_3m     pondere par l'orateur puis standardise
  hawk_surprise_3m  ton moins sa moyenne des 12 mois precedents (le changement de ton)
  pol_3m            axe "politique monetaire" : expressions de taux / bilan / inflation
  risk_3m           axe "risques et transmission" : intensite (pour 1000 mots) du discours sur la croissance, la stabilite
                    financiere, la fragmentation, la transmission (toutes ces expressions sont colombes dans le lexique)
  frag_3m           intensite du vocabulaire de fragmentation (occurrences pour 1000 mots)
Toutes les moyennes de reference n'utilisent que le PASSE (decalage d'un mois) : aucune information du futur.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

try:
    import ecb_lexicon as lex
except ImportError:
    from pipeline import ecb_lexicon as lex

# Membres du Directoire de la BCE (noms de famille, sans accents) : leur parole engage l'institution
BOARD = ["duisenberg", "trichet", "draghi", "lagarde", "noyer", "papademos", "constancio", "de guindos", "guindos",
         "gonzalez-paramo", "issing", "stark", "solans", "hamalainen", "tumpel-gugerell", "padoa-schioppa",
         "bini smaghi", "gaspar", "mersch", "praet", "coeure", "asmussen", "lautenschlager", "lane", "schnabel",
         "panetta", "cipollone", "elderson"]
BOARD_WEIGHT = 3.0
_BOARD_RE = re.compile(r"\b(?:" + "|".join(re.escape(b) for b in BOARD) + r")\b")

# Expressions du lexique qui relevent des risques de croissance / stabilite financiere / transmission
RISK_KEYS = ("downside risk", "financial stability", "fragment", "transmission", "recession", "slowdown", "weak growth",
             "weak demand", "weak economic", "weak recovery", "fragile", "sluggish", "headwind", "slack")
FRAG_RE = re.compile(r"\b(?:fragmentation|transmission protection instrument|tpi|omt|outright monetary transactions|"
                     r"sovereign spreads?|spreads?|impaired transmission|unwarranted|disorderly|redenomination|"
                     r"market dysfunction)\b")


def fix_mojibake(s: str) -> str:
    """Le CSV de la BCE est en UTF-8 mais lu en latin-1 par requests : 'VujciÄ' -> 'Vujcic'."""
    s = str(s)
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def _plain(name: str) -> str:
    return unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()


def speaker_weight(speakers) -> float:
    """3 si l'un des orateurs est membre du Directoire, 1 sinon (gouverneurs nationaux, invites...)."""
    return BOARD_WEIGHT if _BOARD_RE.search(_plain(speakers)) else 1.0


def is_risk_phrase(phrase: str) -> bool:
    return any(k in phrase for k in RISK_KEYS)


def score_speech(text: str) -> dict:
    h, d, net, found = lex.score_text(text)
    hp = dp = hr = dr = 0
    for phrase, eff, _neg in found:
        if is_risk_phrase(phrase):
            hr += eff > 0
            dr += eff < 0
        else:
            hp += eff > 0
            dp += eff < 0
    n_words = max(len(str(text).split()), 1)
    frag = len(FRAG_RE.findall(str(text).lower()))
    top = pd.Series([f"{'+' if e > 0 else '-'}{t}" for t, e, _ in found]).value_counts().head(5)
    return dict(hawk=h, dove=d, net=net, hp=int(hp), dp=int(dp), hr=int(hr), dr=int(dr), frag=frag, n_words=n_words,
                frag_per_1k=frag / n_words * 1000, top_terms="; ".join(f"{k} x{v}" for k, v in top.items()))


def score_speeches(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        sc = score_speech(r["contents"])
        spk = fix_mojibake(r.get("speakers", ""))
        rows.append(dict(date=r["date"], speakers=spk, title=fix_mojibake(str(r.get("title", ""))[:140]),
                         spk_w=speaker_weight(spk), **sc))
    return pd.DataFrame(rows)


def _smooth(m: pd.Series) -> pd.Series:
    """Moyenne mobile 3 mois des mois renseignes, reportee jusqu'a 3 mois sans discours (comme l'indice d'origine)."""
    return m.rolling(3, min_periods=1).mean().ffill(limit=3)


def _net_pooled(g, hcol, dcol, minimum=3):
    H, D = g[hcol].sum(), g[dcol].sum()
    return (H - D) / (H + D) if (H + D) >= minimum else np.nan


def monthly_variants(S: pd.DataFrame) -> pd.DataFrame:
    S = S.copy()
    S["month"] = S["date"].dt.to_period("M").dt.to_timestamp()
    full = pd.date_range(S["month"].min(), pd.Timestamp.today().to_period("M").to_timestamp(), freq="MS")
    out = pd.DataFrame(index=full)
    out.index.name = "month"
    sc = S.dropna(subset=["net"]).copy()
    sc["w"] = sc["hawk"] + sc["dove"]
    sc["w_spk"] = sc["w"] * sc["spk_w"]
    g = sc.groupby("month")
    out["n_speeches"] = S.groupby("month").size().reindex(full).fillna(0).astype(int)
    out["n_terms"] = g["w"].sum().reindex(full)
    out["hawk_net"] = (g.apply(lambda x: (x["net"] * x["w"]).sum() / x["w"].sum())).reindex(full)
    out["hawk_net_spk"] = (g.apply(lambda x: (x["net"] * x["w_spk"]).sum() / x["w_spk"].sum())).reindex(full)
    out["hawk_net_3m"] = _smooth(out["hawk_net"])                     # colonne historique, utilisee par le modele
    out["hawk_base_3m"] = out["hawk_net_3m"]
    out["hawk_spk_3m"] = _smooth(out["hawk_net_spk"])

    def centred(x, win=60, minp=24):
        past = x.shift(1)
        mu = past.rolling(win, min_periods=minp).mean()
        sd = past.rolling(win, min_periods=minp).std()
        return x - mu, (x - mu) / sd

    out["hawk_centred_3m"], out["hawk_z_3m"] = centred(out["hawk_base_3m"])
    _, out["hawk_spk_z_3m"] = centred(out["hawk_spk_3m"])
    out["hawk_surprise_3m"] = out["hawk_base_3m"] - out["hawk_base_3m"].shift(1).rolling(12, min_periods=6).mean()
    # deux axes (comptages agreges des discours notes)
    out["pol_3m"] = _smooth(S.groupby("month").apply(lambda x: _net_pooled(x, "hp", "dp")).reindex(full))
    # axe risques : tous les termes de risque du lexique sont colombes -> on mesure l'INTENSITE (pour 1000 mots), pas le signe
    rk = S.groupby("month").apply(lambda x: (x["dr"] - x["hr"]).sum() / x["n_words"].sum() * 1000).reindex(full)
    out["risk_3m"] = _smooth(rk)
    fw = S.groupby("month").apply(lambda x: x["frag"].sum() / x["n_words"].sum() * 1000).reindex(full)
    out["frag_3m"] = _smooth(fw)
    return out
