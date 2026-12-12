"""EURO GOVT INTELLIGENCE - app Streamlit (v2, interactive et commentee).

Question : le spread OAT / BTP / Bonos - Bund est-il justifie par les fondamentaux, ou pousse par le marche ?
Lit les fichiers produits par le pipeline (data/processed) et par les modeles (results)."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
PROC, RES = ROOT / "data" / "processed", ROOT / "results"
COUNTRIES_APP = ["FR", "IT", "ES"]
NAMES = {"FR": "France (OAT)", "IT": "Italie (BTP)", "ES": "Espagne (Bonos)"}
COLORS = {"FR": "#257de0", "IT": "#f47230", "ES": "#00b894"}       # une couleur par pays, partout
RED, BLUE = "#ec4647", "#257de0"
LABELS = {
    "d_esi": "Confiance économique (ESI)", "d_unemp": "Chômage", "d_debt_q": "Dette publique (trimestrielle)",
    "d_debt_a": "Dette publique (annuelle)", "d_deficit_a": "Déficit public", "d_gdp_qoq": "Croissance du PIB",
    "d_ip_yoy": "Production industrielle", "d_hicp_yoy": "Inflation", "stress": "Stress de marché",
}
# phrase simple expliquant le sens economique d'une contribution
MEANING = {
    "d_esi": "la confiance des entreprises et des ménages, comparée à l'Allemagne",
    "d_unemp": "le taux de chômage, comparé à l'Allemagne",
    "d_debt_q": "le niveau de dette publique, comparé à l'Allemagne",
    "d_debt_a": "le niveau de dette publique (donnée annuelle), comparé à l'Allemagne",
    "d_deficit_a": "le déficit public, comparé à l'Allemagne",
    "d_gdp_qoq": "la croissance du PIB, comparée à l'Allemagne",
    "d_ip_yoy": "la production industrielle, comparée à l'Allemagne",
    "d_hicp_yoy": "l'inflation, comparée à l'Allemagne",
    "stress": "le stress général des marchés financiers européens",
}
CRISES = [("2011-07-01", "2012-09-01", "Crise de la dette"), ("2020-02-15", "2020-06-30", "Covid"),
          ("2022-02-24", "2022-12-31", "Choc énergie / inflation")]

MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]


def fr(ts, short=False):
    m = MOIS[ts.month - 1]
    ab = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."][ts.month - 1]
    return f"{ab} {ts.year}" if short else f"{m} {ts.year}"


st.set_page_config(page_title="Euro Govt Intelligence", page_icon="📈", layout="wide")


def theme_font():
    try:
        return "#efefef" if st.context.theme.type == "dark" else "#191919"
    except Exception:
        return "#444444"


FONT = theme_font()


@st.cache_data(ttl=1800)
def read(path, **kw):
    p = Path(path)
    return pd.read_csv(p, **kw) if p.exists() else None


fv = read(RES / "fair_value.csv", parse_dates=["month"])
met = read(RES / "robustness.csv")
shp = read(RES / "shap_by_period.csv")
shv = read(RES / "shap_values.csv", parse_dates=["month"])
win = read(RES / "robustness_window.csv")
enet = read(RES / "enet_coefs.csv")
best = "xgb"
if (RES / "best_model.json").exists():
    best = json.loads((RES / "best_model.json").read_text()).get("meilleur_modele", "xgb")
MODEL_NAME = {"xgb": "XGBoost", "enet": "Elastic Net"}[best]

if fv is None:
    st.title("Euro Govt Intelligence")
    st.warning("Les résultats ne sont pas encore disponibles : ils apparaissent après la prochaine exécution du pipeline.")
    st.stop()

months = sorted(fv["month"].unique())
sd = fv.groupby("country")["residu"].std()          # taille « normale » de l'écart, par pays


# ----------------------------------------------------------------- textes d'analyse
def verdict(residu, z, stress):
    """Phrase d'analyse selon l'écart avec la fair value (en pb) et sa taille relative (z)."""
    a = abs(residu)
    if z < 0.5:
        head, tone = "En ligne avec les fondamentaux", "ok"
        body = (f"Le spread est à moins de {a:.0f} pb de ce que les fondamentaux justifient : "
                "rien d'inhabituel, le marché ne paie ni trop ni trop peu de prime de risque.")
    elif residu > 0:
        head, tone = ("Prime élevée par rapport aux fondamentaux", "warn") if z < 1.5 else ("Prime très élevée", "alert")
        body = (f"Le marché demande **{a:.0f} pb de plus** que ce que les fondamentaux expliquent. "
                "Trois lectures possibles : une inquiétude que nos variables ne captent pas (politique, budget…), "
                "un excès de prudence des investisseurs, ou simplement une erreur du modèle.")
    else:
        head, tone = ("Spread bas par rapport aux fondamentaux", "info") if z < 1.5 else ("Spread très bas", "info")
        body = (f"Le marché demande **{a:.0f} pb de moins** que ce que les fondamentaux suggèrent : "
                "les investisseurs semblent plus confiants que les chiffres économiques ne l'indiquent "
                "(soutien de la BCE, recherche de rendement, ou variable manquante).")
    if stress is not None and not np.isnan(stress) and stress > 0.6 and abs(residu) > 0:
        body += f" Attention : le stress de marché est élevé ({stress:.2f} sur 1), une partie de l'écart peut venir du stress général."
    return head, body, tone


def card(tone, head, body):
    icon = {"ok": "✅", "warn": "⚠️", "alert": "🔴", "info": "ℹ️"}[tone]
    fn = {"ok": st.success, "warn": st.warning, "alert": st.error, "info": st.info}[tone]
    fn(f"**{icon} {head}**\n\n{body}")


def base_layout(fig, height=420):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=FONT), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.2)", zeroline=False)
    return fig


# ----------------------------------------------------------------- barre laterale
with st.sidebar:
    st.header("Réglages")
    country = st.selectbox("Pays", list(NAMES), format_func=NAMES.get)
    labels = [fr(pd.Timestamp(m), True) for m in months]
    sel = st.select_slider("Date d'analyse", options=list(range(len(months))), value=len(months) - 1,
                           format_func=lambda i: labels[i], help="Fais glisser pour voir l'analyse à une date passée.")
    t = pd.Timestamp(months[sel])
    st.divider()
    st.caption(f"Modèle de référence : **{MODEL_NAME}** (meilleure erreur hors échantillon).")
    st.caption("Données gratuites : BCE, Eurostat. Projet étudiant, pas un conseil en investissement.")

D = fv[fv.country == country].set_index("month").sort_index()
row = D.loc[t]
z = abs(row.residu) / sd[country]

st.title("Euro Govt Intelligence")
st.markdown(f"##### Le spread {NAMES[country].split(' ')[0]}–Allemagne est-il justifié par les fondamentaux ? "
            f"· analyse de **{fr(t)}**")

ecb = read(PROC / "ecb_sentiment_monthly.csv", parse_dates=["month"])
spc = read(PROC / "ecb_speeches_scored.csv", parse_dates=["date"])
ecbA = read(RES / "ecb_tests.csv")
ecbB = read(RES / "ecb_residual_corr.csv")

tab1, tab2, tab3, tab4, tab6, tab5 = st.tabs(["📊 Analyse", "🔍 Pourquoi cet écart ?", "✅ Peut-on se fier au modèle ?",
                                               "🧭 Ce qui fait bouger les spreads", "🏛️ Ton de la BCE", "📖 Méthode et glossaire"])

# ================================================================= 1. ANALYSE
with tab1:
    c1, c2, c3 = st.columns(3)
    prev = D["residu"].shift(3).get(t, np.nan)
    c1.metric("Spread observé", f"{row.spread:.0f} pb", help="Écart de rendement à 10 ans avec l'Allemagne (100 pb = 1 point).")
    c2.metric("Fair value (justifié par les fondamentaux)", f"{row.fair_value:.0f} pb")
    c3.metric("Écart observé − fair value", f"{row.residu:+.0f} pb",
              delta=None if np.isnan(prev) else f"{row.residu - prev:+.0f} pb vs il y a 3 mois", delta_color="off")
    head, body, tone = verdict(row.residu, z, row.stress_display)
    card(tone, head, body)
    st.caption(f"Pour situer : un écart « normal » pour ce pays est de ±{sd[country]:.0f} pb. "
               "Un écart n'est pas un signal d'achat ou de vente : historiquement, il ne prédit pas l'évolution future du spread.")

    win_sel = st.radio("Période affichée", ["2 ans", "5 ans", "10 ans", "Tout"], index=3, horizontal=True)
    n_years = {"2 ans": 2, "5 ans": 5, "10 ans": 10}.get(win_sel)
    Dfull = D
    if n_years:
        D = D[D.index >= (D.index.max() - pd.DateOffset(years=n_years))]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.56, 0.24, 0.20],
                        subplot_titles=("Spread observé et fair value (pb)", "Écart : au-dessus de 0 = prime « en trop », en dessous = spread « bas »",
                                        "Stress de marché (0 calme – 1 crise)"))
    fvv, sp = D["fair_value"], D["spread"]
    fig.add_trace(go.Scatter(x=D.index, y=fvv, line=dict(width=0), showlegend=False, hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=D.index, y=np.maximum(sp, fvv), fill="tonexty", fillcolor="rgba(236,70,71,0.28)",
                             line=dict(width=0), name="Prime au-dessus des fondamentaux", hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=D.index, y=fvv, line=dict(width=0), showlegend=False, hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=D.index, y=np.minimum(sp, fvv), fill="tonexty", fillcolor="rgba(37,125,224,0.25)",
                             line=dict(width=0), name="Spread sous les fondamentaux", hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=D.index, y=sp, name="Spread observé", line=dict(color=FONT, width=2),
                             hovertemplate="%{y:.0f} pb"), 1, 1)
    fig.add_trace(go.Scatter(x=D.index, y=fvv, name="Fair value", line=dict(color=COLORS[country], width=2, dash="dash"),
                             hovertemplate="%{y:.0f} pb"), 1, 1)
    fig.add_trace(go.Bar(x=D.index, y=D["residu"], marker_color=np.where(D["residu"] >= 0, RED, BLUE), name="Écart",
                         showlegend=False, hovertemplate="%{y:+.0f} pb"), 2, 1)
    fig.add_trace(go.Scatter(x=D.index, y=D["stress_display"], line=dict(color="#888888", width=1.5), name="Stress",
                             showlegend=False, hovertemplate="%{y:.2f}"), 3, 1)
    for a, b, name in CRISES:
        for r in (1, 2, 3):
            fig.add_vrect(x0=a, x1=b, fillcolor="rgba(128,128,128,0.13)", line_width=0, row=r, col=1)
        fig.add_annotation(x=a, y=1.0, yref="y domain", text=name, showarrow=False, xanchor="left", yanchor="top",
                           font=dict(size=10, color="#888888"), row=1, col=1)
    fig.add_vline(x=t, line=dict(color=COLORS[country], width=1.5, dash="dot"))
    base_layout(fig, 620)
    fig.update_layout(legend=dict(orientation="h", y=1.14, x=0), margin=dict(l=10, r=10, t=90, b=10))
    fig.update_annotations(font_size=13)
    D = Dfull
    st.plotly_chart(fig, width="stretch")
    st.caption("Zones grises : épisodes de crise. Trait pointillé vertical : la date d'analyse choisie dans la barre de gauche. "
               "Chaque point de la fair value est une prédiction faite avec les seules données connues à l'époque.")

    st.subheader("Où en sont les trois pays ?")
    rows = []
    for c in NAMES:
        r = fv[(fv.country == c) & (fv.month == t)].iloc[0]
        zc = abs(r.residu) / sd[c]
        lab = "En ligne" if zc < 0.5 else (("Prime élevée" if zc < 1.5 else "Prime très élevée") if r.residu > 0 else "Spread bas")
        rows.append((c, r.spread, r.fair_value, r.residu, lab))
    cols = st.columns(3)
    for col, (c, s_, f_, r_, lab) in zip(cols, rows):
        with col:
            st.markdown(f"**{NAMES[c]}**")
            fig2 = go.Figure(go.Bar(x=["Observé", "Fair value"], y=[s_, f_], marker_color=[FONT, COLORS[c]], text=[f"{s_:.0f}", f"{f_:.0f}"],
                                    textposition="outside", hoverinfo="skip"))
            fig2.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font=dict(color=FONT), yaxis=dict(visible=False, range=[0, max(s_, f_) * 1.25 + 5]), showlegend=False)
            st.plotly_chart(fig2, width="stretch", key=f"mini_{c}")
            st.caption(f"{lab} ({r_:+.0f} pb)")

# ================================================================= 2. POURQUOI
with tab2:
    st.markdown(f"### Qu'est-ce qui explique le niveau du spread {NAMES[country].split(' ')[0]} en {fr(t)} ?")
    st.markdown("Le modèle estime le spread à partir de 9 variables. Voici combien **chacune ajoute ou retire** au spread, "
                "par rapport à une situation « moyenne ». Les barres rouges **augmentent** le spread (le risque perçu est plus élevé), "
                "les barres bleues le **réduisent**.")
    if shv is None:
        st.info("Détail indisponible.")
    else:
        S = shv[(shv.country == country) & (shv.month == t)]
        if S.empty:
            st.info("Pas de détail pour cette date.")
        else:
            S = S.iloc[0].drop(["month", "country"]).astype(float)
            S = S.reindex(S.abs().sort_values().index)
            fig3 = go.Figure(go.Bar(y=[LABELS.get(i, i) for i in S.index], x=S.values, orientation="h",
                                    marker_color=np.where(S.values >= 0, RED, BLUE), text=[f"{v:+.0f}" for v in S.values],
                                    textposition="outside", hovertemplate="%{y} : %{x:+.1f} pb<extra></extra>"))
            base_layout(fig3, 380)
            fig3.update_layout(hovermode="closest", xaxis_title="Contribution au spread (pb)", showlegend=False)
            fig3.update_yaxes(gridcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig3, width="stretch")
            top = S.reindex(S.abs().sort_values(ascending=False).index).head(3)
            lines = []
            for k, v in top.items():
                sens = "pousse le spread **à la hausse**" if v > 0 else "**tire le spread vers le bas**"
                lines.append(f"- **{LABELS.get(k, k)}** ({v:+.0f} pb) : {MEANING.get(k, k)} {sens}.")
            st.markdown("**À retenir, les trois facteurs les plus marquants :**\n" + "\n".join(lines))
            st.caption("Lecture : ce sont des contributions statistiques, pas des causes prouvées. Elles viennent du modèle entraîné sur toute la période "
                       "(pour comprendre), alors que la fair value du graphique est calculée en temps réel (pour juger). Les deux peuvent légèrement différer.")

# ================================================================= 3. FIABILITE
with tab3:
    st.markdown("### Le modèle est-il meilleur qu'une règle simple ?")
    st.markdown("On mesure l'erreur moyenne (en pb) de chaque méthode **sur des dates qu'elle n'a jamais vues**. Plus la barre est courte, mieux c'est.")
    if met is None:
        st.info("Résultats indisponibles.")
    else:
        full = met[(met.groupe == "full") & (met.pays == "tous")].iloc[0]
        items = [("Moyenne historique du pays", full.rmse_moy, "#9aa0a6", "Aucun fondamental : on prédit toujours le spread moyen passé."),
                 ("Elastic Net", full.rmse_enet, "#6a4ce2", "Modèle linéaire simple."),
                 ("XGBoost", full.rmse_xgb, "#257de0", "Modèle plus flexible (arbres)."),
                 ("Spread du mois précédent", full.rmse_naif, "#f2a600", "Utilise le marché lui-même : une borne, pas une fair value.")]
        fig4 = go.Figure(go.Bar(y=[i[0] for i in items], x=[i[1] for i in items], orientation="h", marker_color=[i[2] for i in items],
                                text=[f"{i[1]:.0f} pb" for i in items], textposition="outside",
                                hovertext=[i[3] for i in items], hovertemplate="%{hovertext}<extra></extra>"))
        base_layout(fig4, 300)
        fig4.update_layout(hovermode="closest", showlegend=False, xaxis_range=[0, max(i[1] for i in items) * 1.2], xaxis_title="Erreur moyenne hors échantillon (pb, plus petit = mieux)")
        fig4.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig4, width="stretch")
        gain = (1 - full[f"rmse_{best}"] / full.rmse_moy) * 100
        st.success(f"**Oui, les fondamentaux apportent de l'information** : {MODEL_NAME} réduit l'erreur de **{gain:.0f} %** "
                   "par rapport à la moyenne historique.")
        st.warning("**Mais le modèle ne bat pas le « spread du mois précédent ».** C'est normal, ce dernier contient déjà toute l'information du marché : "
                   "il sert de borne, pas d'objectif. Notre fair value cherche à dire ce qui est *justifié*, pas à prévoir le mois suivant.")

        st.markdown("### Tient-il dans toutes les périodes ?")
        st.caption("Chaque case indique de combien l'erreur du modèle est plus faible que celle de la moyenne historique.")
        names = {"full": "Toute la période", "pre_2012": "Avant mi-2012 (crise de la dette)", "post_2012": "Après 2012",
                 "qe_2015_2022": "Période de QE (2015–2022)", "hors_qe": "Hors QE"}
        cols = st.columns(len(names))
        for col, (g, nm) in zip(cols, names.items()):
            r = met[(met.groupe == g) & (met.pays == "tous")]
            if r.empty:
                continue
            r = r.iloc[0]
            ratio = r[f"rmse_vs_moy_{best}"]
            ratio_e = r["rmse_vs_moy_enet"]
            col.metric(nm, f"−{(1 - ratio) * 100:.0f} %", help=f"Erreur de {MODEL_NAME} en moins, par rapport à la moyenne historique, sur cette période.")
            col.caption("✅ gain solide" if ratio < 0.8 else "⚠️ gain modeste")
            if ratio_e >= 1:
                col.caption("⚠️ l'Elastic Net fait moins bien que la moyenne")
        st.info("**À retenir :** le gain existe partout, mais il est plus faible pendant le QE : quand la BCE achetait massivement des obligations, "
                "les spreads étaient moins liés aux fondamentaux. Le modèle linéaire (Elastic Net) y perd même son avantage.")
        with st.expander("Voir les chiffres détaillés"):
            st.dataframe(met[met.pays == "tous"].drop(columns="pays").round(2), width="stretch")
            if win is not None:
                st.caption("Fenêtre d'apprentissage glissante (10 ans) contre croissante :")
                st.dataframe(win[win.pays == "tous"].drop(columns="pays").round(2), width="stretch")

# ================================================================= 4. DRIVERS
with tab4:
    st.markdown("### Quelles variables comptent le plus ?")
    st.markdown("Importance moyenne de chaque variable dans le modèle (en pb de spread). Plus la barre est longue, plus elle pèse. "
                "Change de période pour voir si les moteurs changent.")
    if shp is None:
        st.info("Indisponible.")
    else:
        pnames = {"full": "Toute la période", "pre_2012": "Avant mi-2012", "post_2012": "Après 2012", "qe_2015_2022": "Période de QE"}
        per = st.radio("Période", list(pnames), format_func=pnames.get, horizontal=True)
        who = st.radio("Pays", ["tous"] + list(NAMES), format_func=lambda c: "Les trois" if c == "tous" else NAMES[c], horizontal=True)
        S = shp[(shp.periode == per) & (shp.pays == who)].sort_values("mean_abs_shap_bp")
        fig5 = go.Figure(go.Bar(y=[LABELS.get(v, v) for v in S.variable], x=S.mean_abs_shap_bp, orientation="h",
                                marker_color=COLORS.get(who, "#257de0"), text=[f"{v:.0f}" for v in S.mean_abs_shap_bp],
                                textposition="outside", hovertemplate="%{y} : %{x:.1f} pb<extra></extra>"))
        base_layout(fig5, 380)
        fig5.update_layout(hovermode="closest", showlegend=False, xaxis_title="Poids moyen dans le spread (pb)")
        fig5.update_yaxes(gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig5, width="stretch")
        tops = S.sort_values("mean_abs_shap_bp", ascending=False).head(3)
        st.markdown("**Les trois variables qui pèsent le plus :** " + ", ".join(f"**{LABELS.get(v, v)}**" for v in tops.variable) + ".")
        st.caption("Ces poids mesurent l'influence dans le modèle, pas une relation de cause à effet.")
    if enet is not None:
        with st.expander("Détail technique : coefficients de l'Elastic Net"):
            e = enet.copy()
            e["variable"] = e["variable"].map(lambda v: LABELS.get(v, v.replace("pays_", "Niveau moyen ")))
            st.dataframe(e.round(2), width="stretch")

# ================================================================= 6. BCE
with tab6:
    st.markdown("### Le ton de la BCE : plutôt « faucon » ou « colombe » ?")
    st.markdown("On lit les discours publics des membres de la BCE et on compte des **expressions de politique monétaire**. "
                "🦅 **Faucon** = message de resserrement (« raise interest rates », « inflationary pressures »). "
                "🕊️ **Colombe** = message de soutien (« accommodative », « downside risks »). "
                "Une négation inverse le sens (« not accommodative » compte comme faucon) et les mots d'humeur (« I am not happy ») sont ignorés.")
    if ecb is None or spc is None:
        st.info("L'indice sera disponible après la prochaine exécution du pipeline.")
    else:
        E = ecb.set_index("month")["hawk_net_3m"].dropna()
        mu, sg = E.mean(), E.std()
        Et = E[E.index <= t]
        cur = Et.iloc[-1] if len(Et) else np.nan
        if not np.isnan(cur):
            zc = (cur - mu) / sg
            lab = "🦅 plutôt faucon" if zc > 0.5 else ("🕊️ plutôt colombe" if zc < -0.5 else "⚖️ neutre")
            c1, c2 = st.columns([1, 2])
            c1.metric(f"Ton en {fr(Et.index[-1])}", lab, help="Moyenne sur 3 mois, comparée à la moyenne depuis 1999.")
            c2.markdown(f"Indice **{cur:+.2f}** (de −1 très colombe à +1 très faucon), contre une moyenne de {mu:+.2f} depuis 1999. "
                        f"{'La BCE parle plus durement qu’à l’habitude : elle insiste sur le risque d’inflation.' if zc > 0.5 else ('La BCE parle plus doucement qu’à l’habitude : elle insiste sur le soutien à l’économie.' if zc < -0.5 else 'Le ton est proche de sa moyenne historique.')}")
        figE = go.Figure()
        figE.add_trace(go.Scatter(x=E.index, y=E.values, line=dict(color=FONT, width=2), name="Indice (moyenne 3 mois)",
                                  hovertemplate="%{y:+.2f}"))
        figE.add_hline(y=mu, line=dict(color="#888888", dash="dot", width=1))
        for a, b, name in [("2011-03-01", "2011-07-31", "Hausses 2011"), ("2012-07-01", "2012-10-31", "Whatever it takes"),
                           ("2015-01-01", "2016-06-30", "QE"), ("2022-06-01", "2023-09-30", "Resserrement 2022-23")]:
            figE.add_vrect(x0=a, x1=b, fillcolor="rgba(128,128,128,0.13)", line_width=0)
            figE.add_annotation(x=a, y=1.0, yref="y domain", text=name, showarrow=False, xanchor="left", yanchor="top",
                                font=dict(size=10, color="#888888"))
        figE.add_vline(x=t, line=dict(color="#257de0", width=1.5, dash="dot"))
        base_layout(figE, 330)
        figE.update_layout(showlegend=False, yaxis_title="← colombe · faucon →")
        st.plotly_chart(figE, width="stretch")
        st.caption("Pointillé gris : moyenne depuis 1999. Zones grises : épisodes connus qui servent de contrôle (l'indice doit y être du bon côté).")

        st.markdown("#### Les derniers discours")
        last = spc[spc.date <= t + pd.offsets.MonthEnd(0)].head(8)
        for _, r in last.iterrows():
            if pd.isna(r.net):
                badge = "➖ peu d'expressions repérées"
            else:
                badge = "🦅 faucon" if r.net > 0.25 else ("🕊️ colombe" if r.net < -0.25 else "⚖️ neutre")
                badge += f" ({r.net:+.2f})"
            st.markdown(f"**{r.date:%d/%m/%Y}** · {r.speakers} : *{r.title}*  \n{badge} · expressions : {r.top_terms if isinstance(r.top_terms, str) else '—'}")

        st.markdown("#### Cela change-t-il quelque chose pour les spreads ?")
        if ecbA is not None and ecbB is not None:
            rA = ecbA[(ecbA.periode == "full") & (ecbA.modele == best)].iloc[0]
            rB = ecbB[ecbB.pays == "tous"].iloc[0]
            if rA.distinct_du_hasard == 1:
                st.success(f"**Test A (aide à expliquer le niveau du spread) :** ajouter le ton de la BCE réduit l'erreur de {MODEL_NAME} de "
                           f"**{rA.gain_pct:.1f} %**, plus que les {rA.placebo_max_pct:.1f} % du meilleur des essais « au hasard ». Un signal, à prendre avec prudence.")
            else:
                st.warning(f"**Test A (aide à expliquer le niveau du spread) :** ajouter le ton de la BCE change l'erreur de {MODEL_NAME} de "
                           f"{rA.gain_pct:+.1f} %, **pas mieux qu'un indice tiré au hasard** ({rA.placebo_max_pct:+.1f} % au mieux). Pas de preuve d'un effet.")
            par_pays = ", ".join(f"{c} {ecbB[ecbB.pays == c].iloc[0].corr_residu:+.2f}" for c in COUNTRIES_APP if (ecbB.pays == c).any())
            if rB.ic95_bas <= 0 <= rB.ic95_haut:
                st.warning(f"**Test B (explique l'écart avec la fair value) :** corrélation de {rB.corr_residu:+.2f} entre le ton et l'écart, "
                           "mais l'intervalle de confiance inclut 0 : **rien de distinguable du hasard**.")
            else:
                st.info(f"**Test B (explique l'écart avec la fair value) :** les mois où la BCE parle plus « faucon », l'écart avec la fair value est "
                        f"en moyenne plus élevé (corrélation {rB.corr_residu:+.2f}, intervalle {rB.ic95_bas:+.2f} à {rB.ic95_haut:+.2f}, hors de 0). "
                        f"Par pays : {par_pays}. **Mais** c'est une relation simultanée : le ton d'aujourd'hui ne prédit pas l'évolution de l'écart "
                        f"à 3 mois ({rB.corr_variation_residu_3m:+.2f}), et elle est surtout visible pour la France. Elle peut refléter une période "
                        "commune (inflation, taux élevés) plutôt qu'un effet des discours.")
            st.caption("Le « test au hasard » rejoue le même modèle avec l'indice décalé d'une durée aléatoire : même allure, mais aucun lien réel avec les spreads. "
                       "Une corrélation n'est pas une causalité : la BCE peut aussi réagir aux spreads.")
        with st.expander("Limites de cet indicateur"):
            st.markdown("- C'est un **compteur d'expressions**, pas une vraie compréhension du texte : il ne détecte ni l'ironie ni les nuances.\n"
                        "- Il compte ce qui est dit, pas ce qui est décidé (les décisions de taux ont leur propre effet).\n"
                        "- Les discours sont irréguliers : certains mois en ont très peu, le ton est alors reporté du mois précédent.\n"
                        "- Indicateur **exploratoire**, à ne pas lire comme un résultat solide.")

# ================================================================= 5. METHODE
with tab5:
    st.markdown("""
### La question
Un pays comme l'Italie paie plus cher que l'Allemagne pour emprunter à 10 ans. **Cet écart (le spread) est-il justifié par l'économie du pays,
ou reflète-t-il autre chose** (peur des marchés, spéculation, politique) ?

### La méthode, en 4 étapes
1. **Les données.** Rendements à 10 ans (BCE) et indicateurs économiques (Eurostat), toujours **comparés à l'Allemagne** : dette, déficit, croissance, chômage,
   inflation, production, confiance. S'y ajoute un indice de stress de marché.
2. **La fair value.** Un modèle apprend la relation entre ces indicateurs et le spread. Sa prédiction est le spread « justifié ».
3. **L'écart.** Observé − fair value. Positif : le marché demande plus que ce que l'économie justifie.
4. **Le test honnête.** Pour chaque date, le modèle n'a le droit d'utiliser que ce qui était connu *avant* (« walk-forward »), avec les vrais délais de publication.

### Limites à garder en tête
- Peu de données réellement indépendantes (environ 340 mois, très corrélés entre eux).
- Les indicateurs économiques bougent lentement, les marchés vite.
- Régimes différents (euro, crise de 2012, achats de la BCE).
- On utilise les chiffres tels que publiés aujourd'hui (révisés), avec des délais de publication estimés.
- Un écart n'est **pas** une opportunité de trading.

### Glossaire
- **pb (point de base)** : 0,01 point de pourcentage. 100 pb = 1 point.
- **Spread** : rendement du pays moins rendement allemand (Bund) à 10 ans.
- **Fair value** : spread justifié par les fondamentaux, selon le modèle.
- **Walk-forward** : test qui rejoue l'histoire en n'utilisant que le passé.
- **Elastic Net / XGBoost** : deux modèles, l'un linéaire et simple, l'autre plus flexible.
- **SHAP** : méthode qui répartit la prédiction entre les variables.
- **Stress de marché (CISS)** : indice de la BCE entre 0 (calme) et 1 (crise).
- **QE** : achats d'obligations par la BCE (2015–2022).
""")
