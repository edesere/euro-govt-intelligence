"""Chargement du panel et utilitaires communs aux modeles (aucun appel reseau)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
COUNTRIES = ["FR", "IT", "ES"]
STRESS_COL = "stress_exsov_corr"       # version SANS prime souveraine : evite la circularite avec le spread
STRESS_DISPLAY = "stress_full_corr"    # version complete, pour interpreter les residus (pas dans le modele)


def _read(name):
    df = pd.read_csv(PROC / name)
    c0 = df.columns[0]
    df[c0] = pd.to_datetime(df[c0])
    return df.set_index(c0).sort_index()


def month_start(idx):
    return pd.DatetimeIndex(idx).to_period("M").to_timestamp()


def load_panel(stress_col: str = STRESS_COL, start: str = "1999-01-01", with_ecb: bool = False,
               with_epu: bool = False, ecb_col: str = "hawk_net_3m") -> pd.DataFrame:
    """Panel long : une ligne par (mois, pays). Cible = spread (pb) ; variables = ecarts pays - Allemagne
    (deja decales selon les dates de publication) + indice de stress (hors prime souveraine)."""
    y = _read("yields_monthly.csv")
    m = _read("macro_monthly.csv")
    s = _read("stress_monthly.csv")
    for d in (y, m, s):
        d.index = month_start(d.index)
    rows = []
    for c in COUNTRIES:
        dcols = [col for col in m.columns if col.startswith("d_") and col.endswith(f"_{c}")]
        X = m[dcols].copy()
        X.columns = [re.sub(rf"_{c}$", "", col) for col in dcols]      # d_hicp_yoy, d_unemp, ...
        X["stress"] = s[stress_col] if stress_col in s else np.nan
        X["stress_display"] = s[STRESS_DISPLAY] if STRESS_DISPLAY in s else np.nan
        if with_ecb:
            e = _read("ecb_sentiment_monthly.csv")
            e.index = month_start(e.index)
            X["hawk"] = e[ecb_col]          # meme valeur pour les trois pays
        if with_epu:
            u = _read("epu_monthly.csv")
            u.index = month_start(u.index)
            X["d_epu"] = u[f"d_epu_{c}"]           # incertitude politique du pays moins celle de l'Allemagne
        X["spread"] = y[f"s_{c}"]
        X["country"] = c
        rows.append(X)
    P = pd.concat(rows).reset_index().rename(columns={"index": "month"})
    P = P.rename(columns={P.columns[0]: "month"})
    P = P[(P["month"] >= start) & P["spread"].notna()].sort_values(["month", "country"]).reset_index(drop=True)
    return P


def feature_cols(P: pd.DataFrame):
    return [c for c in P.columns if c.startswith("d_") or c in ("stress", "hawk")]


def design(P: pd.DataFrame, feats):
    """Matrice X : variables + indicatrices pays (le niveau moyen du spread differe par pays)."""
    X = P[feats].copy()
    for c in COUNTRIES:
        X[f"pays_{c}"] = (P["country"] == c).astype(float)
    return X
