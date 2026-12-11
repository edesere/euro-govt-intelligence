"""
Étape 2 du pipeline : variables macro mensuelles (Eurostat) avec DÉCALAGE DE PUBLICATION par variable.

Principe (jointure "as-of") : pour le mois m (indice = 1er jour du mois), on retient, pour chaque variable,
la dernière observation dont la date de fin de période + décalage de publication <= fin du mois m.
Le modèle qui prédit le spread du mois m n'utilise donc que des informations déjà publiées à la fin de m.

Limite à écrire dans le rapport : ce sont des décalages CONSERVATEURS ESTIMÉS, pas des millésimes en temps réel.
Les valeurs récentes sont ensuite révisées (PIB, dette, déficit) ; on utilise ici la dernière version publiée.

Usage :  python pipeline/fetch_macro.py
Sorties :
  data/processed/macro_monthly.csv   variables par pays (var_PAYS) et écarts avec l'Allemagne (d_var_PAYS)
  data/processed/macro_meta.json     dernière période observée par variable et pays, alertes
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from common import GEOS, PROC_DIR, eurostat, period_end

SPREAD_GEOS = ["FR", "IT", "ES"]

# name, dataset, filtres, décalage (jours après la fin de période), début, âge maximal toléré (jours)
SPECS = [
    dict(name="debt_a", ds="gov_10dd_edpt1", since="1995", lag=120, max_age=800,
         filters=[("unit", "PC_GDP"), ("sector", "S13"), ("na_item", "GD")],
         desc="Dette publique, % du PIB (annuel)"),
    dict(name="deficit_a", ds="gov_10dd_edpt1", since="1995", lag=120, max_age=800,
         filters=[("unit", "PC_GDP"), ("sector", "S13"), ("na_item", "B9")],
         desc="Solde public, % du PIB (annuel, négatif = déficit)"),
    dict(name="debt_q", ds="gov_10q_ggdebt", since="1999-Q1", lag=100, max_age=240,
         filters=[("unit", "PC_GDP"), ("sector", "S13"), ("na_item", "GD")],
         desc="Dette publique, % du PIB (trimestriel)"),
    dict(name="gdp_qoq", ds="namq_10_gdp", since="1995-Q1", lag=45, max_age=150,
         filters=[("unit", "CLV_PCH_PRE"), ("s_adj", "SCA"), ("na_item", "B1GQ")],
         desc="PIB, variation trimestrielle en volume (%)"),
    dict(name="unemp", ds="une_rt_m", since="1995-01", lag=45, max_age=100,
         filters=[("s_adj", "SA"), ("age", "TOTAL"), ("unit", "PC_ACT"), ("sex", "T")],
         desc="Chômage, % de la population active"),
    dict(name="hicp_yoy", ds="prc_hicp_minr", since="1995-01", lag=20, max_age=70, transform="yoy",
         filters=[("freq", "M"), ("unit", "I25"), ("coicop18", "TOTAL")],
         desc="Inflation HICP, glissement annuel (%) calculé depuis l'indice 2025=100"),
    dict(name="ip_yoy", ds="sts_inpr_m", since="1995-01", lag=50, max_age=110, transform="yoy_if_index",
         unit_pref=["PCH_SM", "I21", "I15", "I10"],
         filters=[("nace_r2", "B-D"), ("s_adj", "SCA")],
         desc="Production industrielle, glissement annuel (%)"),
    dict(name="esi", ds="ei_bssi_m_r2", since="1995-01", lag=0, max_age=60,
         filters=[("indic", "BS-ESI-I"), ("s_adj", "SA")],
         desc="Indicateur de sentiment économique (Commission européenne, 100 = moyenne)"),
]


def yoy(s):
    """Glissement annuel en % d'une série indexée par fin de mois."""
    try:
        idx = pd.date_range(s.index.min(), s.index.max(), freq="ME")
    except ValueError:  # pandas < 2.2
        idx = pd.date_range(s.index.min(), s.index.max(), freq="M")
    full = s.reindex(idx)
    return (full.pct_change(12, fill_method=None) * 100).dropna()


def fetch_spec(spec):
    d = eurostat(spec["ds"], spec["filters"], since=spec["since"], raw_name=f"eurostat_{spec['name']}")
    if d.empty:
        raise RuntimeError("reponse vide (filtres a corriger ?)")
    note = ""
    if spec.get("unit_pref") and "unit" in d.columns:
        units = sorted(d["unit"].unique())
        pick = next((u for u in spec["unit_pref"] if u in units), units[0])
        d = d[d["unit"] == pick]
        note = f"unite retenue {pick} (disponibles: {units})"
    dup = int(d.duplicated(["geo", "time"]).sum())
    if dup:
        d = d.drop_duplicates(["geo", "time"])
        note += f" doublons ignores: {dup}"
    d = d.copy()
    d["end"] = d["time"].map(period_end)
    out = {}
    for g in GEOS:
        s = d[d["geo"] == g].set_index("end")["value"].sort_index().astype(float)
        if s.empty:
            continue
        t = spec.get("transform")
        if t == "yoy" or (t == "yoy_if_index" and note and "unite retenue I" in note):
            s = yoy(s)
        out[g] = s
    return out, note


def build_panel(series, lags, months):
    """series: {(var, geo): Series indexée par fin de période} ; lags: {var: jours} ; months: débuts de mois."""
    left = pd.DataFrame({"month": months, "asof": months + pd.offsets.MonthEnd(0)})
    cols = {}
    for (var, geo), s in series.items():
        r = pd.DataFrame({"avail": s.index + pd.Timedelta(days=int(lags[var])), "v": s.values})
        r = r.dropna().sort_values("avail")
        m = pd.merge_asof(left, r, left_on="asof", right_on="avail", direction="backward")
        cols[f"{var}_{geo}"] = pd.Series(m["v"].values, index=months)
    panel = pd.DataFrame(cols)
    for var in sorted({v for v, _ in series}):
        for g in SPREAD_GEOS:
            if f"{var}_{g}" in panel and f"{var}_DE" in panel:
                panel[f"d_{var}_{g}"] = panel[f"{var}_{g}"] - panel[f"{var}_DE"]
    return panel


def main():
    today = pd.Timestamp.today().normalize()
    series, lags, report, alerts = {}, {}, [], []
    for spec in SPECS:
        name = spec["name"]
        lags[name] = spec["lag"]
        try:
            out, note = fetch_spec(spec)
        except Exception as e:  # noqa: BLE001
            alerts.append(f"ECHEC {name} [{spec['ds']}] : {str(e)[:150]}")
            print(f"ECHEC {name:10s} [{spec['ds']}] {str(e)[:120]}")
            continue
        missing = [g for g in GEOS if g not in out]
        for g, s in out.items():
            series[(name, g)] = s
            age = (today - s.index.max()).days
            ok = age <= spec["max_age"]
            report.append(dict(var=name, geo=g, derniere_periode=str(s.index.max().date()), n=len(s),
                               avail=str((s.index.max() + pd.Timedelta(days=spec["lag"])).date()),
                               age_jours=age, statut="OK" if ok else "PERIME"))
            if not ok:
                alerts.append(f"PERIME {name} {g}: derniere periode {s.index.max().date()} (age {age} j, seuil {spec['max_age']})")
        if missing:
            alerts.append(f"PAYS ABSENTS {name}: {missing}")
        print(f"OK    {name:10s} [{spec['ds']}] pays: {sorted(out)} {note}")

    if not series:
        print("Aucune variable recuperee : arret.")
        sys.exit(1)

    months = pd.date_range("1995-01-01", today.replace(day=1), freq="MS")
    panel = build_panel(series, lags, months)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PROC_DIR / "macro_monthly.csv", index_label="date")

    rep = pd.DataFrame(report)
    print("\n=== Derniere observation par variable et pays ===")
    print(rep.to_string(index=False))
    print("\n=== Valeurs manquantes depuis 1999 (colonnes de niveau) ===")
    base_cols = [c for c in panel.columns if not c.startswith("d_")]
    nn = panel.loc["1999-01-01":, base_cols].isna().sum()
    print(nn[nn > 0].to_string() if (nn > 0).any() else "aucune")
    print("\n=== Derniere ligne du panel (dernier mois) ===")
    print(panel.tail(1).T.round(2).to_string())

    meta = dict(telecharge_le=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                dernier_mois_panel=str(panel.index.max().date()), decalages_jours=lags,
                rapport=report, alertes=alerts)
    (PROC_DIR / "macro_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print("\nAlertes :", "aucune" if not alerts else "")
    for a in alerts:
        print("  -", a)
    print("Ecrit : data/processed/macro_monthly.csv et macro_meta.json")
    failed = [s["name"] for s in SPECS if not any(k[0] == s["name"] for k in series)]
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
