"""EURO GOVT INTELLIGENCE - app Streamlit.
Les spreads OAT/BTP/Bonos - Bund sont-ils justifies par les fondamentaux, ou pousses par le marche ?
Lit les fichiers produits par le pipeline (data/processed) et les modeles (results)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
NAMES = {"FR": "France (OAT)", "IT": "Italie (BTP)", "ES": "Espagne (Bonos)"}
LABELS = {"d_debt_a": "Dette/PIB annuelle (écart vs DE)", "d_debt_q": "Dette/PIB trimestrielle (écart)",
          "d_deficit_a": "Déficit/PIB (écart)", "d_gdp_qoq": "Croissance du PIB t/t (écart)",
          "d_unemp": "Chômage (écart)", "d_hicp_yoy": "Inflation HICP (écart)",
          "d_ip_yoy": "Production industrielle a/a (écart)", "d_esi": "Sentiment économique ESI (écart)",
          "stress": "Stress de marché (hors prime souveraine)"}

st.set_page_config(page_title="Euro Govt Intelligence", layout="wide")


@st.cache_data(ttl=3600)
def read(path, **kw):
    p = Path(path)
    return pd.read_csv(p, **kw) if p.exists() else None


fv = read(RES / "fair_value.csv", parse_dates=["month"])
met = read(RES / "robustness.csv")
shp = read(RES / "shap_by_period.csv")
win = read(RES / "robustness_window.csv")
enet = read(RES / "enet_coefs.csv")
stress = read(PROC / "stress_monthly.csv")

st.title("Euro Govt Intelligence")
st.caption("Spreads 10 ans vs Bund : part justifiée par les fondamentaux, part de marché. "
           "Données gratuites : BCE, Eurostat. Projet étudiant, pas un conseil en investissement.")

if fv is None:
    st.warning("Les résultats des modèles ne sont pas encore disponibles. Ils apparaissent après la prochaine exécution du pipeline.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Fair value", "Qualité du modèle", "Moteurs (SHAP)", "Robustesse", "Méthode et limites"])

with tab1:
    c = st.selectbox("Pays", list(NAMES), format_func=NAMES.get)
    D = fv[fv.country == c].set_index("month")
    last = D.iloc[-1]
    a, b, d = st.columns(3)
    a.metric("Spread observé (pb)", f"{last.spread:.0f}")
    b.metric("Fair value hors échantillon (pb)", f"{last.fair_value:.0f}")
    d.metric("Résidu (pb)", f"{last.residu:+.0f}", help="Observé moins fair value. Ce n'est pas automatiquement un arbitrage : "
             "peut refléter un mispricing, une variable manquante ou l'erreur du modèle.")
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].plot(D.index, D.spread, label="Spread observé", lw=1.6)
    ax[0].plot(D.index, D.fair_value, label="Fair value (modèle)", lw=1.6, ls="--")
    ax[0].set_ylabel("pb vs Bund"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].bar(D.index, D.residu, width=25, color=np.where(D.residu >= 0, "#c0504d", "#4f81bd"))
    ax[1].set_ylabel("Résidu (pb)"); ax[1].grid(alpha=.3)
    if "stress_display" in D:
        ax2 = ax[1].twinx(); ax2.plot(D.index, D.stress_display, color="k", lw=.8, alpha=.6); ax2.set_ylabel("Stress (0-1)")
    st.pyplot(fig)
    st.caption(f"Modèle de référence : {'XGBoost' if 'pred_xgb' in D and D['fair_value'].equals(D['pred_xgb']) else 'Elastic Net'}. "
               "Chaque point est une prédiction faite avec les seules données connues à la date (walk-forward).")
    st.subheader("Fair value des trois pays")
    piv = fv.pivot(index="month", columns="country", values="fair_value")
    st.line_chart(piv)

with tab2:
    if met is not None:
        M = met[(met.groupe == "full")]
        st.dataframe(M.round(3), width="stretch")
        t = M[M.pays == "tous"].iloc[0]
        st.write(f"Erreur (RMSE) hors échantillon : Elastic Net {t.rmse_enet:.1f} pb, XGBoost {t.rmse_xgb:.1f} pb, "
                 f"moyenne historique du pays {t.rmse_moy:.1f} pb, naïf (spread du mois précédent) {t.rmse_naif:.1f} pb.")
        st.info("Deux références. La moyenne historique = « sans fondamentaux » : un ratio < 1 signifie que les fondamentaux apportent "
                "de l'information. Le naïf (spread d'hier) utilise le marché lui-même : il est presque imbattable pour un niveau, "
                "et n'est pas une fair value. Le comparer est une borne, pas un objectif.")

with tab3:
    if shp is not None:
        g = st.selectbox("Période", sorted(shp.periode.unique()))
        S = shp[(shp.periode == g)].pivot(index="variable", columns="pays", values="mean_abs_shap_bp")
        S.index = [LABELS.get(i, i) for i in S.index]
        st.bar_chart(S.sort_values("tous", ascending=False))
        st.caption("Contribution moyenne absolue (pb) de chaque variable à la prédiction. Ce sont des contributions, pas des causes.")
    if enet is not None:
        st.subheader("Elastic Net : coefficients (variables standardisées)")
        st.dataframe(enet.round(3), width="stretch")

with tab4:
    if met is not None:
        st.write("Les résultats tiennent-ils selon la période ? (RMSE, tous pays)")
        R = met[met.pays == "tous"][["groupe", "n", "rmse_enet", "rmse_xgb", "rmse_moy", "rmse_naif", "rmse_vs_moy_enet", "rmse_vs_moy_xgb", "rmse_vs_naif_xgb"]]
        st.dataframe(R.round(3), width="stretch")
    if win is not None:
        st.write("Fenêtre glissante (10 ans) contre fenêtre croissante")
        st.dataframe(win[win.pays == "tous"].round(3), width="stretch")

with tab5:
    st.markdown("""
**Question.** Les spreads OAT / BTP / Bonos contre le Bund sont-ils justifiés par les fondamentaux, ou dus au marché ?

**Données.** Rendements 10 ans mensuels (BCE), fondamentaux Eurostat mesurés **relativement à l'Allemagne**
(dette, déficit, PIB, chômage, inflation, production industrielle, ESI), indice de stress de marché (CISS de la BCE,
sans la prime souveraine pour ne pas expliquer le spread par lui-même). Chaque variable est décalée selon sa date réelle de
publication.

**Fair value.** Spread prédit par le modèle à partir des fondamentaux. Résidu = observé − fair value.

**Validation.** Walk-forward : à chaque date, le modèle n'utilise que le passé (aucun look-ahead).

**Limites.** Petit échantillon effectif (~400 mois autocorrélés) ; fondamentaux lents face à des rendements mensuels ;
changements de régime (euro, 2012, QE) ; pas de vintages « temps réel » (les chiffres révisés sont utilisés avec des délais
de publication estimés) ; le résidu n'est pas un signal de trading.
""")
