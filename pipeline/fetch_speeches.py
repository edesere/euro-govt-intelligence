"""Indice hawkish / dovish des discours de la BCE.

Telecharge le CSV public de la BCE (date | speakers | title | subtitle | contents), note chaque discours avec le lexique
(pipeline/ecb_lexicon.py), puis agrege par mois.
Sorties : data/processed/ecb_speeches_scored.csv (sans le texte), ecb_sentiment_monthly.csv, ecb_sentiment_meta.json
"""
from __future__ import annotations

import io
import json
import sys

import numpy as np
import pandas as pd

try:
    import tls_fix  # noqa: F401
except ImportError:
    pass
try:
    from common import PROC_DIR, http_get, save_raw
    import ecb_lexicon as lex
except ImportError:
    from pipeline.common import PROC_DIR, http_get, save_raw
    from pipeline import ecb_lexicon as lex

URL = "https://www.ecb.europa.eu/press/key/shared/data/all_ECB_speeches.csv"
EPISODES = [  # (libelle, debut, fin, signe attendu par rapport a la moyenne de la periode 1999-2026)
    ("2011 : hausses de taux (Trichet)", "2011-03-01", "2011-07-31", +1),
    ("2012 : 'whatever it takes' (Draghi)", "2012-07-01", "2012-10-31", -1),
    ("2015-16 : assouplissement quantitatif", "2015-01-01", "2016-06-30", -1),
    ("2022-23 : resserrement (Lagarde)", "2022-06-01", "2023-09-30", +1),
]


def score_speeches(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        h, d, net, found = lex.score_text(r["contents"])
        top = pd.Series([f"{'+' if e > 0 else '-'}{t}" for t, e, _ in found]).value_counts().head(5)
        rows.append(dict(date=r["date"], speakers=r.get("speakers", ""), title=str(r.get("title", ""))[:140],
                         hawk=h, dove=d, net=net, n_words=len(str(r["contents"]).split()),
                         top_terms="; ".join(f"{k} x{v}" for k, v in top.items())))
    return pd.DataFrame(rows)


def monthly(S: pd.DataFrame) -> pd.DataFrame:
    S = S.dropna(subset=["net"]).copy()
    S["month"] = S["date"].dt.to_period("M").dt.to_timestamp()
    S["w"] = S["hawk"] + S["dove"]
    S["nw"] = S["net"] * S["w"]
    g = S.groupby("month")
    M = pd.DataFrame({"n_speeches": g.size(), "n_terms": g["w"].sum(), "hawk_net": g["nw"].sum() / g["w"].sum()})
    full = pd.date_range(M.index.min(), pd.Timestamp.today().to_period("M").to_timestamp(), freq="MS")
    M = M.reindex(full)
    M.index.name = "month"
    # ton le plus recent connu : moyenne mobile 3 mois des mois renseignes, reportee jusqu'a 3 mois sans discours
    M["hawk_net_3m"] = M["hawk_net"].rolling(3, min_periods=1).mean().ffill(limit=3)
    M["n_speeches"] = M["n_speeches"].fillna(0).astype(int)
    return M


def sanity(M: pd.DataFrame):
    mu = M["hawk_net"].mean()
    print(f"\nMoyenne 1999-2026 de l'indice : {mu:+.3f}  (0 = neutre, +1 = tres faucon, -1 = tres colombe)")
    alerts = []
    for name, a, b, sign in EPISODES:
        x = M.loc[a:b, "hawk_net"].mean()
        verdict = "OK" if (x - mu) * sign > 0 else "A REVOIR"
        print(f"  {verdict:9s} {name:42s} moyenne {x:+.3f}  (attendu {'plus faucon' if sign > 0 else 'plus colombe'} que la moyenne)")
        if verdict != "OK":
            alerts.append(name)
    return alerts


def main():
    text = http_get(URL, timeout=180)
    save_raw("ecb_speeches", text)
    df = pd.read_csv(io.StringIO(text), sep="|", engine="python", on_bad_lines="skip")
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "contents"])
    df = df[df["date"] >= "1999-01-01"].sort_values("date")
    print(f"{len(df)} discours charges ({df['date'].min():%Y-%m-%d} -> {df['date'].max():%Y-%m-%d})")
    S = score_speeches(df)
    M = monthly(S)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    S.sort_values("date", ascending=False).to_csv(PROC_DIR / "ecb_speeches_scored.csv", index=False)
    M.to_csv(PROC_DIR / "ecb_sentiment_monthly.csv")
    print(f"Discours notes (>=3 expressions) : {S['net'].notna().sum()} / {len(S)}")
    print(M.tail(6).round(3).to_string())
    alerts = sanity(M)
    json.dump({"n_speeches": int(len(S)), "n_scored": int(S["net"].notna().sum()), "alerts": alerts,
               "last_speech": str(S["date"].max().date())}, open(PROC_DIR / "ecb_sentiment_meta.json", "w"))
    print("\nAlertes :", alerts or "aucune")


if __name__ == "__main__":
    sys.exit(main() or 0)
