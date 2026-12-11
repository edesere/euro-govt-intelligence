"""
verify_all.py : verifie en une fois que CHAQUE donnee du projet est recuperable par API gratuite.

Sources testees (toutes sans cle) :
  Rendements 10 ans DE/FR/IT/ES : BCE (IRS) + FRED/OCDE (controle croise)
  Eurostat : dette/PIB, deficit, dette trimestrielle, PIB, chomage, production industrielle,
             HICP (nouveau jeu prc_hicp_minr), ESI
  BCE : prime courbe des taux (tous emetteurs - AAA), indicateurs de stress CISS
  BCE : discours (CSV)

Sortie : tableau a l'ecran + verification_donnees.csv.
  OK       = recupere, assez frais, pas de valeur manquante recente
  PERIME   = recupere mais derniere date plus ancienne que prevu
  ECHEC    = erreur ou aucune donnee

Usage :  pip install requests pandas numpy
         python verify_all.py
Colle-moi l'affichage COMPLET (surtout les lignes ECHEC / PERIME).
"""
import io
try:
    import tls_fix  # noqa: F401
except ImportError:
    from pipeline import tls_fix  # noqa: F401

import numpy as np
import pandas as pd
import requests

H = {"User-Agent": "Mozilla/5.0 (projet etudiant ML finance)"}
TODAY = pd.Timestamp.today().normalize()
GEOS = ["DE", "FR", "IT", "ES"]
ECB = "https://data-api.ecb.europa.eu/service/data"
ESTAT = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=IRLTLT01{c}M156N"
rows = []


def add(source, item, status, last="", n=0, note=""):
    rows.append(dict(source=source, item=item, status=status, derniere_date=str(last)[:10], n_obs=n, note=note))


def to_ts(label):
    """'2026-10', '2026-Q3', '2025', '2026-10-05' -> Timestamp (fin de periode approx)."""
    s = str(label)
    try:
        if "Q" in s:
            y, q = s.split("-Q")
            return pd.Period(f"{y}Q{q}").end_time.normalize()
        if len(s) == 4:
            return pd.Timestamp(f"{s}-12-31")
        return pd.Timestamp(s)
    except Exception:  # noqa: BLE001
        return pd.NaT


def judge(source, item, dates, max_age_days, note="", extra_ok=True):
    """dates : Series de Timestamps ayant une valeur non manquante."""
    if len(dates) == 0:
        add(source, item, "ECHEC", note="aucune valeur"); return
    last = dates.max()
    age = (TODAY - last).days
    st = "OK" if (age <= max_age_days and extra_ok) else "PERIME"
    add(source, item, st, last, len(dates), f"age {age} j (seuil {max_age_days}) {note}".strip())


# ---------- Eurostat JSON-stat ----------
def jsonstat(j):
    ids, sizes, dims = j["id"], j["size"], j["dimension"]

    def labs(d):
        idx = dims[d]["category"]["index"]
        return list(idx) if isinstance(idx, list) else [k for k, _ in sorted(idx.items(), key=lambda kv: kv[1])]

    L = {d: labs(d) for d in ids}
    vals = j.get("value", {})
    items = vals.items() if isinstance(vals, dict) else enumerate(vals)
    out = []
    for k, v in items:
        if v is None:
            continue
        pos = np.unravel_index(int(k), sizes)
        rec = {d: L[d][pos[i]] for i, d in enumerate(ids)}
        rec["value"] = v
        out.append(rec)
    return pd.DataFrame(out)


def eurostat(ds, filters, since=None, last_n=None):
    p = [("format", "JSON"), ("lang", "EN")] + [("geo", g) for g in GEOS] + filters
    if since:
        p.append(("sinceTimePeriod", since))
    if last_n:
        p.append(("lastTimePeriod", last_n))
    r = requests.get(f"{ESTAT}/{ds}", params=p, headers=H, timeout=90)
    r.raise_for_status()
    return jsonstat(r.json())


def check_eurostat(label, ds, filters, max_age, since="2022-01", min_geo_last=None):
    try:
        d = eurostat(ds, filters, since=since)
        if d.empty:
            add("Eurostat", f"{label} [{ds}]", "ECHEC", note="reponse vide (filtres a corriger ?)"); return
        d["t"] = d["time"].map(to_ts)
        per_geo = d.groupby("geo")["t"].max()
        missing = [g for g in GEOS if g not in per_geo.index]
        dates = d["t"].dropna()
        # on juge le PAYS LE MOINS A JOUR : c'est lui qui limite le modele
        worst = per_geo.min()
        age = (TODAY - worst).days
        st = "OK" if (not missing and age <= max_age) else "PERIME"
        if missing:
            st = "ECHEC"
        note = "dernier par pays: " + ", ".join(f"{g}={str(per_geo[g])[:7]}" for g in per_geo.index)
        if missing:
            note += f" | pays absents: {missing}"
        add("Eurostat", f"{label} [{ds}]", st, worst, len(d), f"pays le moins a jour: age {age} j (seuil {max_age}). {note}")
    except Exception as e:  # noqa: BLE001
        add("Eurostat", f"{label} [{ds}]", "ECHEC", note=str(e)[:130])


# ---------- 1) Rendements ----------
ecb_yield = {}
for c in GEOS:
    try:
        r = requests.get(f"{ECB}/IRS/M.{c}.L.L40.CI.0000.EUR.N.Z", params={"format": "csvdata"}, headers=H, timeout=90)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text))
        s = pd.Series(d["OBS_VALUE"].values, index=pd.to_datetime(d["TIME_PERIOD"].astype(str))).dropna()
        ecb_yield[c] = s
        bad = int(((s < -1.5) | (s > 25)).sum())
        judge("BCE", f"Rendement 10 ans {c} (IRS mensuel)", s.index.to_series(), 70,
              note=f"debut {s.index.min():%Y-%m}, valeurs hors plage: {bad}", extra_ok=(bad == 0))
    except Exception as e:  # noqa: BLE001
        add("BCE", f"Rendement 10 ans {c} (IRS mensuel)", "ECHEC", note=str(e)[:130])

for c in GEOS:
    try:
        r = requests.get(FRED.format(c=c), headers=H, timeout=90)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text))
        d.columns = ["date", "v"]
        d["v"] = pd.to_numeric(d["v"], errors="coerce")
        s = pd.Series(d["v"].values, index=pd.to_datetime(d["date"])).dropna()
        gap = ""
        if c in ecb_yield:
            j = pd.concat([ecb_yield[c], s], axis=1, join="inner").dropna()
            j = j[j.index >= "1999-01-01"]
            if len(j):
                g = (j.iloc[:, 0] - j.iloc[:, 1]).abs().mean()
                gap = f" ecart moyen BCE vs FRED depuis 1999: {g:.3f} pt"
        judge("FRED/OCDE", f"Rendement 10 ans {c} (controle croise)", s.index.to_series(), 120, note=gap)
    except Exception as e:  # noqa: BLE001
        add("FRED/OCDE", f"Rendement 10 ans {c} (controle croise)", "ECHEC", note=str(e)[:130])

# ---------- 2) Eurostat macro ----------
check_eurostat("Dette publique % PIB (annuel)", "gov_10dd_edpt1",
               [("unit", "PC_GDP"), ("sector", "S13"), ("na_item", "GD")], max_age=800, since="2020")
check_eurostat("Deficit % PIB (annuel)", "gov_10dd_edpt1",
               [("unit", "PC_GDP"), ("sector", "S13"), ("na_item", "B9")], max_age=800, since="2020")
check_eurostat("Dette publique % PIB (trimestriel)", "gov_10q_ggdebt",
               [("unit", "PC_GDP"), ("sector", "S13"), ("na_item", "GD")], max_age=240, since="2022-Q1")
check_eurostat("PIB croissance trimestrielle", "namq_10_gdp",
               [("unit", "CLV_PCH_PRE"), ("s_adj", "SCA"), ("na_item", "B1GQ")], max_age=150, since="2022-Q1")
check_eurostat("Chomage mensuel", "une_rt_m",
               [("s_adj", "SA"), ("age", "TOTAL"), ("unit", "PC_ACT"), ("sex", "T")], max_age=90)
check_eurostat("Production industrielle", "sts_inpr_m",
               [("nace_r2", "B-D"), ("s_adj", "SCA")], max_age=100)
check_eurostat("HICP indice (ECOICOP 2, base 2025=100)", "prc_hicp_minr",
               [("freq", "M"), ("unit", "I25"), ("coicop18", "TOTAL")], max_age=70)
check_eurostat("ESI sentiment economique", "ei_bssi_m_r2",
               [("indic", "BS-ESI-I"), ("s_adj", "SA")], max_age=60)

# ---------- 3) BCE : stress ----------
yc = {}
for tag, label in (("G_N_A", "AAA"), ("G_N_C", "tous emetteurs")):
    try:
        r = requests.get(f"{ECB}/YC/B.U2.EUR.4F.{tag}.SV_C_YM.SR_10Y",
                         params={"format": "csvdata", "startPeriod": (TODAY - pd.Timedelta(days=400)).strftime("%Y-%m-%d")},
                         headers=H, timeout=90)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text))
        s = pd.Series(d["OBS_VALUE"].values, index=pd.to_datetime(d["TIME_PERIOD"])).dropna()
        yc[tag] = s
        judge("BCE", f"Courbe des taux zone euro 10 ans, {label} (quotidien)", s.index.to_series(), 7)
    except Exception as e:  # noqa: BLE001
        add("BCE", f"Courbe des taux zone euro 10 ans, {label} (quotidien)", "ECHEC", note=str(e)[:130])
if len(yc) == 2:
    prem = ((yc["G_N_C"] - yc["G_N_A"]) * 100).dropna()
    if len(prem):
        add("BCE", "Prime tous emetteurs - AAA (bp, calculee)", "OK", prem.index.max(), len(prem),
            f"dernier: {prem.iloc[-1]:.1f} bp ; min/max sur la periode: {prem.min():.1f}/{prem.max():.1f}")
    else:
        add("BCE", "Prime tous emetteurs - AAA (bp, calculee)", "ECHEC", note="aucune date commune")

try:
    start = (TODAY - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    r = requests.get(f"{ECB}/CISS/D.DE+FR+IT+ES+U2.Z0Z.4F.EC..IDX",
                     params={"format": "csvdata", "startPeriod": start}, headers=H, timeout=90)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text))
    d["TIME_PERIOD"] = pd.to_datetime(d["TIME_PERIOD"])
    found = d["KEY"].nunique()
    for key, g in d.groupby("KEY"):
        judge("BCE", f"CISS {key}", g["TIME_PERIOD"], 10)
    if not found:
        add("BCE", "CISS", "ECHEC", note="aucune serie")
except Exception as e:  # noqa: BLE001
    add("BCE", "CISS (stress systemique)", "ECHEC", note=str(e)[:130])

# ---------- 4) Discours BCE ----------
try:
    r = requests.get("https://www.ecb.europa.eu/press/key/shared/data/all_ECB_speeches.csv", headers=H, timeout=120)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), sep="|", engine="python", on_bad_lines="skip")
    dcol = next((c for c in d.columns if "date" in c.lower()), None)
    tcol = next((c for c in d.columns if c.lower() in ("contents", "content", "text")), None)
    if dcol:
        dt = pd.to_datetime(d[dcol], errors="coerce").dropna()
        judge("BCE", "Discours (CSV)", dt, 60,
              note=f"colonnes: {list(d.columns)[:8]} ; texte integral: {'oui' if tcol else 'non repere'}")
    else:
        add("BCE", "Discours (CSV)", "PERIME", n=len(d), note=f"telecharge mais colonne date introuvable: {list(d.columns)[:8]}")
except Exception as e:  # noqa: BLE001
    add("BCE", "Discours (CSV)", "ECHEC", note=str(e)[:130])

# ---------- Rapport ----------
df = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.max_colwidth", 120)
print(f"\nVerification du {TODAY:%d/%m/%Y}\n")
for _, r in df.iterrows():
    print(f"[{r.status:6s}] {r.source:10s} {r['item']}\n           derniere date: {r.derniere_date or '-'} | n={r.n_obs} | {r.note}")
print("\nResume :", df["status"].value_counts().to_dict())
from pathlib import Path
out = Path(__file__).resolve().parents[1] / "logs"
out.mkdir(exist_ok=True)
df.to_csv(out / "verification_donnees.csv", index=False, encoding="utf-8")
print("Ecrit : logs/verification_donnees.csv")
