"""
Utilitaires communs du pipeline : téléchargement avec reprises, lecture JSON-stat (Eurostat),
CSV de la BCE, et conversion d'un libellé de période en date de fin de période.
"""
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import tls_fix  # noqa: F401
except ImportError:
    from pipeline import tls_fix  # noqa: F401

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
LOG_DIR = ROOT / "logs"

HEADERS = {"User-Agent": "Mozilla/5.0 (projet etudiant ML finance)"}
GEOS = ["DE", "FR", "IT", "ES"]
ECB_BASE = "https://data-api.ecb.europa.eu/service/data"
ESTAT_BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"


# ---------- Téléchargement ----------
def http_get(url, params=None, tries=3, timeout=90):
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r.text
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"echec apres {tries} essais : {last}")


def save_raw(name, text, ext="csv"):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    (RAW_DIR / f"{name}_{stamp}.{ext}").write_text(text, encoding="utf-8")


def ecb_csv(path, raw_name=None, **params):
    """Télécharge une série ou une liste de séries BCE au format csvdata."""
    text = http_get(f"{ECB_BASE}/{path}", {"format": "csvdata", **params})
    if raw_name:
        save_raw(raw_name, text)
    return pd.read_csv(io.StringIO(text))


# ---------- Eurostat (JSON-stat) ----------
def jsonstat(j):
    """Réponse JSON-stat -> DataFrame long (une colonne par dimension + 'value')."""
    ids, sizes, dims = j["id"], j["size"], j["dimension"]

    def labels(d):
        idx = dims[d]["category"]["index"]
        return list(idx) if isinstance(idx, list) else [k for k, _ in sorted(idx.items(), key=lambda kv: kv[1])]

    lab = {d: labels(d) for d in ids}
    vals = j.get("value", {})
    items = vals.items() if isinstance(vals, dict) else enumerate(vals)
    out = []
    for k, v in items:
        if v is None:
            continue
        pos = np.unravel_index(int(k), sizes)
        rec = {d: lab[d][pos[i]] for i, d in enumerate(ids)}
        rec["value"] = v
        out.append(rec)
    return pd.DataFrame(out)


def eurostat(ds, filters, since=None, geos=GEOS, raw_name=None):
    params = [("format", "JSON"), ("lang", "EN")] + [("geo", g) for g in geos] + list(filters)
    if since:
        params.append(("sinceTimePeriod", since))
    text = http_get(f"{ESTAT_BASE}/{ds}", params)
    if raw_name:
        save_raw(raw_name, text, "json")
    return jsonstat(json.loads(text))


# ---------- Dates ----------
def period_end(label):
    """'2026-10' -> 2026-10-31 ; '2026-Q3' -> 2026-09-30 ; '2025' -> 2025-12-31."""
    s = str(label)
    if "Q" in s:
        y, q = s.split("-Q")
        return pd.Period(f"{y}Q{q}", freq="Q").end_time.normalize()
    if len(s) == 4:
        return pd.Timestamp(f"{s}-12-31")
    return pd.Period(s, freq="M").end_time.normalize()
