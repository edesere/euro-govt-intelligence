"""Incertitude de politique economique par pays (Baker-Bloom-Davis, via FRED) + calendrier des elections.

Les indices nationaux ont des echelles differentes (Allemagne ~800, Italie ~100) : on ne compare donc JAMAIS les niveaux.
Pour chaque pays : log de l'indice, standardise avec une moyenne et un ecart-type calcules sur le PASSE seul (fenetre croissante,
minimum 36 mois, pas de look-ahead) ; puis ecart avec l'Allemagne : d_epu_X = z_X - z_DE.
Delai de publication : 1 mois (la valeur du mois m n'est utilisee qu'a partir de m+1).
Sorties : data/processed/epu_monthly.csv, epu_meta.json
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
except ImportError:
    from pipeline.common import PROC_DIR, http_get, save_raw

SERIES = {"DE": "DEEPUINDXM", "FR": "FREUINDXM", "IT": "ITEPUINDXM", "ES": "SPEPUINDXM"}
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
LAG_MONTHS = 1


def expanding_z(s: pd.Series, min_periods: int = 36) -> pd.Series:
    """z-score avec moyenne et ecart-type calcules sur le passe (y compris le mois courant), sans look-ahead."""
    m = s.expanding(min_periods).mean()
    sd = s.expanding(min_periods).std()
    return (s - m) / sd


def build(raw: dict) -> pd.DataFrame:
    df = pd.DataFrame(raw)
    df.index = pd.DatetimeIndex(df.index).to_period("M").to_timestamp()
    z = np.log(df.where(df > 0)).apply(expanding_z)
    out = df.add_prefix("epu_")
    for c in ("FR", "IT", "ES"):
        out[f"d_epu_{c}"] = (z[c] - z["DE"]).shift(LAG_MONTHS)
    out.index.name = "month"
    return out


def _from_fred(c, sid):
    text = http_get(URL.format(sid), tries=2, timeout=30)
    save_raw(f"fred_epu_{c}", text)
    d = pd.read_csv(io.StringIO(text), na_values=["."]).dropna()
    return pd.Series(d.iloc[:, 1].values, index=pd.to_datetime(d.iloc[:, 0])).sort_index()


def _from_dbnomics(c, sid):
    import requests
    r = requests.get(f"https://api.db.nomics.world/v22/series/FRED/{sid}", params={"observations": 1, "format": "json"}, timeout=30,
                     headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    doc = r.json()["series"]["docs"][0]
    s = pd.Series(pd.to_numeric(doc["value"], errors="coerce"), index=pd.to_datetime(doc["period"]))
    return s.dropna().sort_index()


_XLSX = None


def _from_policyuncertainty(c, sid):
    """Fichier officiel (Baker-Bloom-Davis) : colonnes Year, Month, <Pays>_News_Index ..."""
    global _XLSX
    import requests
    if _XLSX is None:
        r = requests.get("https://www.policyuncertainty.com/media/Europe_Policy_Uncertainty_Data.xlsx", timeout=60,
                         headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        d = pd.read_excel(io.BytesIO(r.content))
        d.columns = [str(x).strip() for x in d.columns]
        d = d[pd.to_numeric(d["Year"], errors="coerce").notna()].copy()
        d["date"] = pd.to_datetime(dict(year=d["Year"].astype(int), month=pd.to_numeric(d["Month"]).astype(int), day=1))
        _XLSX = d.set_index("date")
    name = {"DE": "Germany", "FR": "France", "IT": "Italy", "ES": "Spain"}[c]
    col = next(x for x in _XLSX.columns if x.lower().startswith(name.lower()) and "news" in x.lower())
    return pd.to_numeric(_XLSX[col], errors="coerce").dropna().sort_index()


SOURCES = [("FRED", _from_fred), ("policyuncertainty.com", _from_policyuncertainty), ("DBnomics (miroir FRED)", _from_dbnomics)]


def main():
    raw, used = {}, {}
    for c, sid in SERIES.items():
        last_err = []
        for name, fn in SOURCES:
            try:
                s = fn(c, sid)
                if len(s) > 100:
                    raw[c], used[c] = s, name
                    break
                last_err.append(f"{name}: serie trop courte ({len(s)})")
            except Exception as e:  # noqa: BLE001
                last_err.append(f"{name}: {str(e)[:90]}")
        if c not in raw:
            raise RuntimeError(f"EPU {c} introuvable : " + " | ".join(last_err))
        print(f"{c} ({sid}) via {used[c]} : {raw[c].index.min():%Y-%m} -> {raw[c].index.max():%Y-%m} ({len(raw[c])} mois), dernier = {raw[c].iloc[-1]:.0f}")
    out = build(raw)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROC_DIR / "epu_monthly.csv")
    print(out.tail(4).round(2).to_string())
    last = {c: str(raw[c].index.max().date()) for c in raw}
    json.dump({"last_obs": last, "source": used}, open(PROC_DIR / "epu_meta.json", "w"))
    sub = out.loc["2010-01-01":, [f"d_epu_{c}" for c in ("FR", "IT", "ES")]]
    print("\nValeurs manquantes depuis 2010 (%) :", (sub.isna().mean() * 100).round(1).to_dict())


if __name__ == "__main__":
    sys.exit(main() or 0)
