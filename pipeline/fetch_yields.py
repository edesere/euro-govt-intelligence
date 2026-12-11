"""
Étape 1 du pipeline : rendements 10 ans mensuels (DE, FR, IT, ES) et spreads contre le Bund.

Source principale : BCE, flux IRS (taux long terme de convergence, moyenne mensuelle).
Source de secours : OECD via FRED (sert UNIQUEMENT à combler des mois manquants après le premier mois
BCE d'un pays ; elle n'étend jamais l'historique vers le passé).

Usage :  python pipeline/fetch_yields.py
Sorties :
  data/raw/<source>_<pays>_<date>.csv   réponse brute téléchargée (reproductibilité)
  data/processed/yields_monthly.csv     rendements (y_XX, en %) et spreads (s_XX, en points de base)
  data/processed/yields_meta.json       date de téléchargement, dernière observation par pays, alertes

Choix méthodologiques (à documenter dans le rapport) :
  - La valeur d'un mois est une MOYENNE MENSUELLE : elle n'est connue qu'à la fin du mois.
    Un modèle qui prédit le mois m ne doit donc utiliser que de l'information datée de la fin du mois m-1.
  - L'échantillon commence au premier mois où les 4 pays sont disponibles (novembre 1991).
  - Le dernier mois est conservé seulement s'il est disponible pour les 4 pays.
"""
from __future__ import annotations  # annotations "X | None" sous Python 3.9

import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import tls_fix  # noqa: F401
except ImportError:
    from pipeline import tls_fix  # noqa: F401

import pandas as pd
import requests

COUNTRIES = ["DE", "FR", "IT", "ES"]
SPREAD_COUNTRIES = ["FR", "IT", "ES"]
ECB_URL = "https://data-api.ecb.europa.eu/service/data/IRS/M.{c}.L.L40.CI.0000.EUR.N.Z"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=IRLTLT01{c}M156N"

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"

# Seuils de validation
Y_MIN, Y_MAX = -1.5, 25.0      # rendement plausible, en %
JUMP_WARN = 1.5                # variation mensuelle jugée suspecte, en points
CROSS_TOL = 0.10               # écart moyen toléré entre sources depuis 1999, en points
CROSS_START = "1999-01-01"


# ---------- Téléchargement ----------
def _get(url, params=None, tries=3):
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60,
                             headers={"User-Agent": "Mozilla/5.0 (projet etudiant ML finance)"})
            r.raise_for_status()
            return r.text
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"échec après {tries} essais : {last}")


def _save_raw(name, text):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    (RAW_DIR / f"{name}_{stamp}.csv").write_text(text, encoding="utf-8")


def fetch_ecb(country):
    text = _get(ECB_URL.format(c=country), params={"format": "csvdata"})
    _save_raw(f"ecb_irs_{country}", text)
    d = pd.read_csv(io.StringIO(text))
    return pd.Series(d["OBS_VALUE"].values, index=pd.to_datetime(d["TIME_PERIOD"]), name=country).sort_index()


def fetch_fred(country):
    text = _get(FRED_URL.format(c=country))
    _save_raw(f"fred_oecd_{country}", text)
    d = pd.read_csv(io.StringIO(text), na_values=["."]).dropna()
    return pd.Series(d.iloc[:, 1].values, index=pd.to_datetime(d.iloc[:, 0]), name=country).sort_index()


# ---------- Construction ----------
def build_monthly_yields(ecb: pd.DataFrame, fred: pd.DataFrame | None = None):
    """
    ecb, fred : DataFrames indexés par date (début de mois), une colonne par pays.
    Retourne (df, info) où df contient y_XX (%) et s_XX (points de base).
    """
    ecb = ecb[COUNTRIES].copy()
    ecb.index = ecb.index.to_period("M").to_timestamp()
    combined = ecb.copy()
    n_filled = 0
    if fred is not None:
        fred = fred[COUNTRIES].copy()
        fred.index = fred.index.to_period("M").to_timestamp()
        # FRED ne comble que des trous à l'intérieur de la période couverte par la BCE pour ce pays
        # (jamais avant sa première observation : on n'étend pas l'historique avec une autre source).
        for c in COUNTRIES:
            first = ecb[c].first_valid_index()
            if first is not None:
                fred.loc[fred.index < first, c] = float("nan")
        before = combined.notna().sum().sum()
        combined = combined.combine_first(fred)
        n_filled = int(combined.notna().sum().sum() - before)

    complete = combined.dropna()
    if complete.empty:
        raise ValueError("aucun mois commun aux 4 pays")
    start, end = complete.index.min(), complete.index.max()
    df = combined.loc[start:end].copy()

    out = pd.DataFrame(index=df.index)
    for c in COUNTRIES:
        out[f"y_{c}"] = df[c]
    for c in SPREAD_COUNTRIES:
        out[f"s_{c}"] = (df[c] - df["DE"]) * 100.0
    out.index.name = "month"

    info = {
        "start": str(start.date()), "end": str(end.date()), "n_months": int(len(out)),
        "cells_filled_from_fred": n_filled,
        "last_obs_by_country_ecb": {c: str(ecb[c].dropna().index.max().date()) for c in COUNTRIES},
    }
    return out, info


# ---------- Validation ----------
def validate(df: pd.DataFrame, ecb: pd.DataFrame | None = None, fred: pd.DataFrame | None = None):
    """Retourne (erreurs, alertes). Une erreur doit bloquer le pipeline ; une alerte est à examiner."""
    errors, warns = [], []

    full = pd.date_range(df.index.min(), df.index.max(), freq="MS")
    missing = full.difference(df.index)
    if len(missing):
        errors.append(f"{len(missing)} mois manquants, par exemple {missing[0].date()}")
    if df.isna().any().any():
        errors.append("valeurs manquantes dans le tableau final")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        errors.append("index non croissant ou dupliqué")

    for c in COUNTRIES:
        y = df[f"y_{c}"]
        bad = y[(y < Y_MIN) | (y > Y_MAX)]
        if len(bad):
            errors.append(f"{c}: {len(bad)} rendements hors [{Y_MIN}, {Y_MAX}] %, par exemple {bad.index[0].date()}")
        jumps = y.diff().abs()
        big = jumps[jumps > JUMP_WARN]
        for d, v in big.items():
            warns.append(f"{c}: saut de {v:.2f} pt en {d.date()} (à examiner)")

    if ecb is not None and fred is not None:
        e = ecb.copy(); e.index = e.index.to_period("M").to_timestamp()
        f = fred.copy(); f.index = f.index.to_period("M").to_timestamp()
        for c in COUNTRIES:
            j = pd.concat([e[c], f[c]], axis=1, join="inner").dropna()
            j = j[j.index >= CROSS_START]
            if len(j) > 12:
                gap = (j.iloc[:, 0] - j.iloc[:, 1]).abs().mean()
                if gap > CROSS_TOL:
                    errors.append(f"{c}: BCE et FRED divergent depuis 1999 (écart moyen {gap:.3f} pt)")
    return errors, warns


# ---------- Programme principal ----------
def main():
    print("Téléchargement BCE IRS ...")
    ecb = pd.DataFrame({c: fetch_ecb(c) for c in COUNTRIES})
    fred = None
    try:
        print("Téléchargement FRED (contrôle et secours) ...")
        fred = pd.DataFrame({c: fetch_fred(c) for c in COUNTRIES})
    except Exception as e:  # noqa: BLE001
        print(f"  FRED indisponible ({e}) : on continue avec la BCE seule.")

    df, info = build_monthly_yields(ecb, fred)
    errors, warns = validate(df, ecb, fred)

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **info, "errors": errors, "warnings": warns}
    (PROC_DIR / "yields_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nÉchantillon : {info['start']} -> {info['end']} ({info['n_months']} mois)")
    print("Dernière observation BCE par pays :", info["last_obs_by_country_ecb"])
    for w in warns:
        print("  ALERTE :", w)
    if errors:
        for e in errors:
            print("  ERREUR :", e)
        print("\nValidation ÉCHOUÉE : yields_monthly.csv n'est pas écrit.")
        sys.exit(1)

    df.round(4).to_csv(PROC_DIR / "yields_monthly.csv")
    print("\nValidation OK. Fichier écrit : data/processed/yields_monthly.csv")
    print(df.tail(3).round(2).to_string())


if __name__ == "__main__":
    main()
