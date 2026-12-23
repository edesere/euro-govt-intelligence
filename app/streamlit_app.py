"""EURO GOVT INTELLIGENCE - Streamlit app (v3, English, interactive and commented).

Question: is the OAT / BTP / Bonos - Bund spread justified by fundamentals, or driven by the market?
Reads the files produced by the pipeline (data/processed) and by the models (results)."""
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
NAMES = {"FR": "France (OAT)", "IT": "Italy (BTP)", "ES": "Spain (Bonos)"}
SHORT = {"FR": "France", "IT": "Italy", "ES": "Spain"}
COLORS = {"FR": "#257de0", "IT": "#f47230", "ES": "#00b894"}       # one colour per country, everywhere
RED, BLUE = "#ec4647", "#257de0"
LABELS = {
    "d_esi": "Economic sentiment (ESI)", "d_unemp": "Unemployment", "d_debt_q": "Public debt (quarterly)",
    "d_debt_a": "Public debt (annual)", "d_deficit_a": "Public deficit", "d_gdp_qoq": "GDP growth",
    "d_ip_yoy": "Industrial production", "d_hicp_yoy": "Inflation", "stress": "Market stress", "hawk": "ECB tone",
}
# plain-language meaning of a contribution
MEANING = {
    "d_esi": "business and consumer confidence, compared with Germany",
    "d_unemp": "the unemployment rate, compared with Germany",
    "d_debt_q": "the level of public debt, compared with Germany",
    "d_debt_a": "the level of public debt (annual data), compared with Germany",
    "d_deficit_a": "the public deficit, compared with Germany",
    "d_gdp_qoq": "GDP growth, compared with Germany",
    "d_ip_yoy": "industrial production, compared with Germany",
    "d_hicp_yoy": "inflation, compared with Germany",
    "stress": "overall stress in European financial markets",
}
EN_COLS = {"groupe": "period", "rmse_enet": "RMSE Elastic Net", "rmse_xgb": "RMSE XGBoost", "rmse_naif": "RMSE previous month",
           "rmse_moy": "RMSE historical avg", "mae_enet": "MAE Elastic Net", "mae_xgb": "MAE XGBoost", "mae_naif": "MAE previous month",
           "mae_moy": "MAE historical avg", "rmse_vs_naif_enet": "ratio vs previous (ENet)", "rmse_vs_naif_xgb": "ratio vs previous (XGB)",
           "rmse_vs_moy_enet": "ratio vs avg (ENet)", "rmse_vs_moy_xgb": "ratio vs avg (XGB)"}
CRISES = [("2011-07-01", "2012-09-01", "Debt crisis"), ("2020-02-15", "2020-06-30", "Covid"),
          ("2022-02-24", "2022-12-31", "Energy / inflation shock")]

st.set_page_config(page_title="Euro Govt Intelligence", page_icon="📈", layout="wide")


def fm(ts, short=False):
    """Month label in English, e.g. 'November 2026' or 'Nov 2026'."""
    return ts.strftime("%b %Y") if short else ts.strftime("%B %Y")


def crises_in(lo, hi):
    """Crisis bands overlapping [lo, hi], clipped to that range (so shaded areas never stretch the time axis)."""
    out = []
    for a, b, name in CRISES:
        a_, b_ = pd.Timestamp(a), pd.Timestamp(b)
        if b_ >= lo and a_ <= hi:
            out.append((max(a_, lo), min(b_, hi), name))
    return out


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
    st.warning("Results are not available yet: they appear after the next pipeline run.")
    st.stop()

months = sorted(fv["month"].unique())
sd = fv.groupby("country")["residu"].std()          # "normal" size of the gap, per country


# ----------------------------------------------------------------- analysis texts
def verdict(residual, z, stress):
    """Plain-language verdict based on the gap to fair value (bp) and its relative size (z)."""
    a = abs(residual)
    if z < 0.5:
        head, tone = "In line with fundamentals", "ok"
        body = (f"The spread is within {a:.0f} bp of what fundamentals justify: nothing unusual, "
                "the market is neither paying too much nor too little risk premium.")
    elif residual > 0:
        head, tone = ("Premium above fundamentals", "warn") if z < 1.5 else ("Very high premium", "alert")
        body = (f"The market is asking **{a:.0f} bp more** than fundamentals explain. "
                "Three possible readings: a concern our variables do not capture (politics, budget...), "
                "excess caution from investors, or simply a model error.")
    else:
        head, tone = ("Spread below fundamentals", "info") if z < 1.5 else ("Very low spread", "info")
        body = (f"The market is asking **{a:.0f} bp less** than fundamentals suggest: "
                "investors seem more confident than the economic data would imply "
                "(ECB support, search for yield, or a missing variable).")
    if stress is not None and not np.isnan(stress) and stress > 0.6 and abs(residual) > 0:
        body += f" Note: market stress is high ({stress:.2f} out of 1), so part of the gap may come from general stress."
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


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    country = st.selectbox("Country", list(NAMES), format_func=NAMES.get)
    labels = [fm(pd.Timestamp(m), True) for m in months]
    sel = st.select_slider("Analysis date", options=list(range(len(months))), value=len(months) - 1,
                           format_func=lambda i: labels[i], help="Slide to see the analysis at a past date.")
    t = pd.Timestamp(months[sel])
    st.divider()
    st.caption(f"Reference model: **{MODEL_NAME}** (lowest out-of-sample error).")
    st.caption("Free data: ECB, Eurostat. Student project, not investment advice.")

D = fv[fv.country == country].set_index("month").sort_index()
row = D.loc[t]
z = abs(row.residu) / sd[country]

st.title("Euro Govt Intelligence")
st.markdown(f"##### Is the {SHORT[country]}–Germany spread justified by fundamentals? · analysis for **{fm(t)}**")

ecb = read(PROC / "ecb_sentiment_monthly.csv", parse_dates=["month"])
spc = read(PROC / "ecb_speeches_scored.csv", parse_dates=["date"])
ecbA = read(RES / "ecb_tests.csv")
ecbB = read(RES / "ecb_residual_corr.csv")
ecbV = read(RES / "ecb_variants.csv")
ecbV2 = read(RES / "ecb_variants_r2.csv")
ecbEv = read(RES / "ecb_event_study.csv")
try:
    ecbL = json.load(open(RES / "ecb_learned_summary.json"))
except Exception:  # noqa: BLE001
    ecbL = None
epu = read(PROC / "epu_monthly.csv", parse_dates=["month"])
elec = read(ROOT / "data" / "elections.csv", parse_dates=["date"])
sd_ = read(PROC / "stress_daily.csv", parse_dates=["date"])
sc_ = read(PROC / "stress_components_daily.csv", parse_dates=["date"])
polA = read(RES / "politics_tests.csv")
polB = read(RES / "politics_corr.csv")
evp = read(RES / "election_event_path.csv")
evs = read(RES / "election_summary.csv")
evt = read(RES / "election_events.csv", parse_dates=["date"])

tab1, tab2, tab3, tab4, tab8, tab6, tab7, tab5 = st.tabs(["📊 Analysis", "🔍 Why this gap?", "✅ Can we trust the model?",
                                                         "🧭 What moves spreads", "🌡️ Stress index", "🏛️ ECB tone", "🗳️ Politics",
                                                         "📖 Method and glossary"])

# ================================================================= 1. ANALYSIS
with tab1:
    c1, c2, c3 = st.columns(3)
    prev = D["residu"].shift(3).get(t, np.nan)
    c1.metric("Observed spread", f"{row.spread:.0f} bp", help="10-year yield gap with Germany (100 bp = 1 percentage point).")
    c2.metric("Fair value (justified by fundamentals)", f"{row.fair_value:.0f} bp")
    c3.metric("Observed − fair value", f"{row.residu:+.0f} bp",
              delta=None if np.isnan(prev) else f"{row.residu - prev:+.0f} bp vs 3 months ago", delta_color="off")
    head, body, tone = verdict(row.residu, z, row.stress_display)
    card(tone, head, body)
    st.caption(f"For scale: a \"normal\" gap for this country is about ±{sd[country]:.0f} bp. "
               "A gap is not a buy or sell signal: historically it does not predict the future move of the spread.")

    cc1, cc2 = st.columns([3, 1])
    win_sel = cc1.radio("Period shown", ["2 years", "5 years", "10 years", "All"], index=3, horizontal=True)
    show_el = cc2.checkbox("Show national elections", value=True)
    n_years = {"2 years": 2, "5 years": 5, "10 years": 10}.get(win_sel)
    Dfull = D
    if n_years:
        D = D[D.index >= (D.index.max() - pd.DateOffset(years=n_years))]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.56, 0.24, 0.20],
                        subplot_titles=("Observed spread and fair value (bp)", "Gap: above 0 = premium \"too high\", below 0 = spread \"low\"",
                                        "Market stress (0 calm – 1 crisis)"))
    fvv, sp = D["fair_value"], D["spread"]
    fig.add_trace(go.Scatter(x=D.index, y=fvv, line=dict(width=0), showlegend=False, hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=D.index, y=np.maximum(sp, fvv), fill="tonexty", fillcolor="rgba(236,70,71,0.28)",
                             line=dict(width=0), name="Premium above fundamentals", hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=D.index, y=fvv, line=dict(width=0), showlegend=False, hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=D.index, y=np.minimum(sp, fvv), fill="tonexty", fillcolor="rgba(37,125,224,0.25)",
                             line=dict(width=0), name="Spread below fundamentals", hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=D.index, y=sp, name="Observed spread", line=dict(color=FONT, width=2),
                             hovertemplate="%{y:.0f} bp"), 1, 1)
    fig.add_trace(go.Scatter(x=D.index, y=fvv, name="Fair value", line=dict(color=COLORS[country], width=2, dash="dash"),
                             hovertemplate="%{y:.0f} bp"), 1, 1)
    fig.add_trace(go.Bar(x=D.index, y=D["residu"], marker_color=np.where(D["residu"] >= 0, RED, BLUE), name="Gap",
                         showlegend=False, hovertemplate="%{y:+.0f} bp"), 2, 1)
    fig.add_trace(go.Scatter(x=D.index, y=D["stress_display"], line=dict(color="#888888", width=1.5), name="Stress",
                             showlegend=False, hovertemplate="%{y:.2f}"), 3, 1)
    for a, b, name in crises_in(D.index.min(), D.index.max()):
        for r in (1, 2, 3):
            fig.add_vrect(x0=a, x1=b, fillcolor="rgba(128,128,128,0.13)", line_width=0, row=r, col=1)
        fig.add_annotation(x=a, y=1.0, yref="y domain", text=name, showarrow=False, xanchor="left", yanchor="top",
                           font=dict(size=10, color="#888888"), row=1, col=1)
    if show_el and elec is not None:
        for _, e in elec[(elec.country == country) & (elec.date >= D.index.min()) & (elec.date <= D.index.max())].iterrows():
            fig.add_vline(x=e.date, line=dict(color="#c0392b", width=1, dash="dashdot"), row=1, col=1)
    if D.index.min() <= t <= D.index.max():
        fig.add_vline(x=t, line=dict(color=COLORS[country], width=1.5, dash="dot"))
    base_layout(fig, 620)
    fig.update_xaxes(range=[D.index.min(), D.index.max()])
    fig.update_layout(legend=dict(orientation="h", y=1.14, x=0), margin=dict(l=10, r=10, t=90, b=10))
    fig.update_annotations(font_size=13)
    D = Dfull
    st.plotly_chart(fig, width="stretch")
    st.caption("Grey areas: crisis episodes. Vertical dotted line: the analysis date chosen in the sidebar. "
               "Red dash-dot lines: national elections of the selected country. "
               "Each fair-value point is a prediction made using only the data known at the time.")

    st.subheader("Where do the three countries stand?")
    rows = []
    for c in NAMES:
        r = fv[(fv.country == c) & (fv.month == t)].iloc[0]
        zc = abs(r.residu) / sd[c]
        lab = "In line" if zc < 0.5 else (("High premium" if zc < 1.5 else "Very high premium") if r.residu > 0 else "Low spread")
        rows.append((c, r.spread, r.fair_value, r.residu, lab))
    ymax = max(max(r[1], r[2]) for r in rows) * 1.25 + 5      # same scale for the 3 countries so bars are comparable
    cols = st.columns(3)
    for col, (c, s_, f_, r_, lab) in zip(cols, rows):
        with col:
            st.markdown(f"**{NAMES[c]}**")
            fig2 = go.Figure(go.Bar(x=["Observed", "Fair value"], y=[s_, f_], marker_color=[FONT, COLORS[c]],
                                    text=[f"{s_:.0f}", f"{f_:.0f}"], textposition="outside", hoverinfo="skip"))
            fig2.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font=dict(color=FONT), yaxis=dict(visible=False, range=[0, ymax]), showlegend=False)
            st.plotly_chart(fig2, width="stretch", key=f"mini_{c}")
            st.caption(f"{lab} ({r_:+.0f} bp)")

# ================================================================= 2. WHY
with tab2:
    st.markdown(f"### What explains the level of the {SHORT[country]} spread in {fm(t)}?")
    st.markdown("The model estimates the spread from 9 variables. Here is how much **each one adds or removes**, "
                "compared with an \"average\" situation. **Red** bars push the spread **up** (higher perceived risk), "
                "**blue** bars push it **down**.")
    if shv is None:
        st.info("Breakdown not available.")
    else:
        S = shv[(shv.country == country) & (shv.month == t)]
        if S.empty:
            st.info("No breakdown for this date.")
        else:
            S = S.iloc[0].drop(["month", "country"]).astype(float)
            S = S.reindex(S.abs().sort_values().index)
            fig3 = go.Figure(go.Bar(y=[LABELS.get(i, i) for i in S.index], x=S.values, orientation="h",
                                    marker_color=np.where(S.values >= 0, RED, BLUE), text=[f"{v:+.0f}" for v in S.values],
                                    textposition="outside", hovertemplate="%{y}: %{x:+.1f} bp<extra></extra>"))
            base_layout(fig3, 380)
            fig3.update_layout(hovermode="closest", xaxis_title="Contribution to the spread (bp)", showlegend=False)
            fig3.update_yaxes(gridcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig3, width="stretch")
            top = S.reindex(S.abs().sort_values(ascending=False).index).head(3)
            lines = []
            for k, v in top.items():
                sens = "pushes the spread **up**" if v > 0 else "pulls the spread **down**"
                lines.append(f"- **{LABELS.get(k, k)}** ({v:+.0f} bp): {MEANING.get(k, k)} {sens}.")
            st.markdown("**Key takeaways, the three most important factors:**\n" + "\n".join(lines))
            st.caption("Note: these are statistical contributions, not proven causes. They come from the model trained on the whole period "
                       "(to understand), whereas the fair value in the chart is computed in real time (to judge). The two can differ slightly.")

# ================================================================= 3. RELIABILITY
with tab3:
    st.markdown("### Is the model better than a simple rule?")
    st.markdown("We measure each method's average error (in bp) **on dates it has never seen**. The shorter the bar, the better.")
    if met is None:
        st.info("Results not available.")
    else:
        full = met[(met.groupe == "full") & (met.pays == "tous")].iloc[0]
        items = [("Country historical average", full.rmse_moy, "#9aa0a6", "No fundamentals: always predicts the past average spread."),
                 ("Elastic Net", full.rmse_enet, "#6a4ce2", "Simple linear model."),
                 ("XGBoost", full.rmse_xgb, "#257de0", "More flexible model (decision trees)."),
                 ("Previous month's spread", full.rmse_naif, "#f2a600", "Uses the market itself: an upper bound, not a fair value.")]
        fig4 = go.Figure(go.Bar(y=[i[0] for i in items], x=[i[1] for i in items], orientation="h", marker_color=[i[2] for i in items],
                                text=[f"{i[1]:.0f} bp" for i in items], textposition="outside",
                                hovertext=[i[3] for i in items], hovertemplate="%{hovertext}<extra></extra>"))
        base_layout(fig4, 300)
        fig4.update_layout(hovermode="closest", showlegend=False, xaxis_range=[0, max(i[1] for i in items) * 1.2],
                           xaxis_title="Average out-of-sample error (bp, smaller = better)")
        fig4.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig4, width="stretch")
        gain = (1 - full[f"rmse_{best}"] / full.rmse_moy) * 100
        st.success(f"**Yes, fundamentals carry information**: {MODEL_NAME} cuts the error by **{gain:.0f}%** "
                   "compared with the historical average.")
        st.warning("**But the model does not beat the \"previous month's spread\".** That is expected: it already contains all the market's information, "
                   "so it is an upper bound, not a target. Our fair value aims to say what is *justified*, not to forecast next month.")

        st.markdown("### Does it hold in every period?")
        st.caption("Each box shows by how much the model's error is lower than the historical average's.")
        names = {"full": "Whole period", "pre_2012": "Before mid-2012 (debt crisis)", "post_2012": "After 2012",
                 "qe_2015_2022": "QE period (2015–2022)", "hors_qe": "Outside QE"}
        cols = st.columns(len(names))
        for col, (g, nm) in zip(cols, names.items()):
            r = met[(met.groupe == g) & (met.pays == "tous")]
            if r.empty:
                continue
            r = r.iloc[0]
            ratio = r[f"rmse_vs_moy_{best}"]
            ratio_e = r["rmse_vs_moy_enet"]
            col.metric(nm, f"−{(1 - ratio) * 100:.0f}%", help=f"Lower error of {MODEL_NAME} than the historical average over this period.")
            col.caption("✅ solid gain" if ratio < 0.8 else "⚠️ modest gain")
            if ratio_e >= 1:
                col.caption("⚠️ Elastic Net does worse than the average")
        st.info("**Key takeaway:** the gain exists everywhere, but it is smaller during QE: when the ECB was buying bonds massively, "
                "spreads were less tied to fundamentals. The linear model (Elastic Net) even loses its edge there.")
        with st.expander("See detailed figures"):
            st.dataframe(met[met.pays == "tous"].drop(columns="pays").rename(columns=EN_COLS).round(2), width="stretch")
            if win is not None:
                st.caption("Rolling 10-year training window versus expanding window:")
                st.dataframe(win[win.pays == "tous"].drop(columns="pays").rename(columns=EN_COLS).round(2), width="stretch")

# ================================================================= 4. DRIVERS
with tab4:
    st.markdown("### Which variables matter most?")
    st.markdown("Average importance of each variable in the model (in bp of spread). The longer the bar, the more it weighs. "
                "Change the period to see whether the drivers change.")
    if shp is None:
        st.info("Not available.")
    else:
        pnames = {"full": "Whole period", "pre_2012": "Before mid-2012", "post_2012": "After 2012", "qe_2015_2022": "QE period"}
        per = st.radio("Period", list(pnames), format_func=pnames.get, horizontal=True)
        who = st.radio("Country", ["tous"] + list(NAMES), format_func=lambda c: "All three" if c == "tous" else NAMES[c], horizontal=True)
        S = shp[(shp.periode == per) & (shp.pays == who)].sort_values("mean_abs_shap_bp")
        fig5 = go.Figure(go.Bar(y=[LABELS.get(v, v) for v in S.variable], x=S.mean_abs_shap_bp, orientation="h",
                                marker_color=COLORS.get(who, "#257de0"), text=[f"{v:.0f}" for v in S.mean_abs_shap_bp],
                                textposition="outside", hovertemplate="%{y}: %{x:.1f} bp<extra></extra>"))
        base_layout(fig5, 380)
        fig5.update_layout(hovermode="closest", showlegend=False, xaxis_title="Average weight in the spread (bp)")
        fig5.update_yaxes(gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig5, width="stretch")
        tops = S.sort_values("mean_abs_shap_bp", ascending=False).head(3)
        st.markdown("**The three heaviest variables:** " + ", ".join(f"**{LABELS.get(v, v)}**" for v in tops.variable) + ".")
        st.caption("These weights measure influence inside the model, not cause and effect.")
    if enet is not None:
        with st.expander("Technical detail: Elastic Net coefficients"):
            e = enet.copy()
            e["variable"] = e["variable"].map(lambda v: LABELS.get(v, v.replace("pays_", "Average level ")))
            e = e.rename(columns={"coef_standardisee": "standardised coefficient"})
            st.dataframe(e.round(2), width="stretch")

# ================================================================= 8. STRESS INDEX
with tab8:
    st.markdown("### Euro sovereign stress index (daily)")
    st.markdown("How nervous are euro bond and financial markets **right now**? The index goes from **0 (calm)** to **1 (crisis)**. "
                "It is rebuilt every day from the ECB's own stress indicators and from the extra yield euro governments pay over AAA issuers.")
    if sd_ is None:
        st.info("The stress index will be available after the next pipeline run.")
    else:
        SD = sd_.set_index("date")
        version = st.radio("Version", ["Full index (with sovereign premium)", "Market-only (used inside the model)"], horizontal=True,
                           help="The market-only version leaves out the sovereign premium, which is itself close to an average spread: "
                                "using it to explain spreads would be circular.")
        col = "stress_full_corr" if version.startswith("Full") else "stress_exsov_corr"
        X = SD[col].dropna()
        t_end = t + pd.offsets.MonthEnd(0)
        Xt = X[X.index <= t_end]
        cur, cur_d = Xt.iloc[-1], Xt.index[-1]
        q50, q80, q95 = X.quantile([0.5, 0.8, 0.95])
        zone = "calm" if cur < q50 else ("elevated" if cur < q80 else ("tense" if cur < q95 else "crisis-level"))
        zcol = {"calm": "#2e9e6b", "elevated": "#e0b100", "tense": "#e8772e", "crisis-level": "#d64545"}[zone]
        pct_days = (X < cur).mean() * 100
        g1, g2 = st.columns([1, 1.4])
        with g1:
            figG = go.Figure(go.Indicator(mode="gauge+number", value=cur, number=dict(valueformat=".2f", font=dict(color=FONT)),
                                          gauge=dict(axis=dict(range=[0, 1], tickcolor=FONT), bar=dict(color=zcol, thickness=0.28),
                                                     steps=[dict(range=[0, q50], color="rgba(46,158,107,0.22)"),
                                                            dict(range=[q50, q80], color="rgba(224,177,0,0.22)"),
                                                            dict(range=[q80, q95], color="rgba(232,119,46,0.25)"),
                                                            dict(range=[q95, 1], color="rgba(214,69,69,0.28)")])))
            figG.update_layout(height=260, margin=dict(l=20, r=20, t=20, b=0), paper_bgcolor="rgba(0,0,0,0)", font=dict(color=FONT))
            st.plotly_chart(figG, width="stretch")
            st.caption(f"As of {cur_d:%d %b %Y}. Zones are set from the index's own history: below the median = calm, "
                       "median to 80th percentile = elevated, 80th–95th = tense, above 95th = crisis-level.")
        with g2:
            def val_ago(days):
                v = Xt[Xt.index <= cur_d - pd.Timedelta(days=days)]
                return v.iloc[-1] if len(v) else np.nan
            m1, m2, m3 = st.columns(3)
            m1.metric("Now", f"{cur:.2f}", help="Stress level on the last available day before the end of the selected month.")
            m2.metric("1 month ago", f"{val_ago(30):.2f}", delta=f"{cur - val_ago(30):+.2f}", delta_color="inverse")
            m3.metric("1 year ago", f"{val_ago(365):.2f}", delta=f"{cur - val_ago(365):+.2f}", delta_color="inverse")
            say = {"calm": "Markets are calm: sovereign spreads are not being pushed around by general stress.",
                   "elevated": "Stress is somewhat above its usual level. Spreads can widen a little for reasons unrelated to fundamentals.",
                   "tense": "Markets are tense. A good part of any spread widening may reflect general nervousness, not country fundamentals.",
                   "crisis-level": "Stress is at crisis-like levels. Spread moves are likely dominated by market panic rather than fundamentals."}[zone]
            st.info(f"**{zone.capitalize()}.** Stress is higher than on **{pct_days:.0f}%** of all days since {X.index.min():%Y}. {say}")
            peaks = []
            for nm, a, b in [("2011–12 debt crisis", "2011-06-01", "2012-12-31"), ("Covid, 2020", "2020-02-01", "2020-06-30"),
                             ("2022 energy shock", "2022-01-01", "2022-12-31")]:
                w = X[a:b]
                if len(w):
                    peaks.append(f"{nm}: **{w.max():.2f}** ({w.idxmax():%b %Y})")
            if peaks:
                st.caption("Past peaks, for scale: " + " · ".join(peaks))

        win2 = st.radio("Period shown", ["1 year", "3 years", "10 years", "All"], index=1, horizontal=True, key="stress_win")
        ny = {"1 year": 1, "3 years": 3, "10 years": 10}.get(win2)
        Xp = X[X.index >= X.index.max() - pd.DateOffset(years=ny)] if ny else X
        figS = go.Figure()
        figS.add_hrect(y0=q95, y1=1, fillcolor="rgba(214,69,69,0.10)", line_width=0)
        figS.add_hrect(y0=q80, y1=q95, fillcolor="rgba(232,119,46,0.08)", line_width=0)
        figS.add_trace(go.Scatter(x=Xp.index, y=Xp.values, line=dict(color=FONT, width=1.6), name="Stress index", hovertemplate="%{y:.2f}"))
        for a, b, name in crises_in(Xp.index.min(), Xp.index.max()):
            figS.add_vrect(x0=a, x1=b, fillcolor="rgba(128,128,128,0.13)", line_width=0)
            figS.add_annotation(x=a, y=1.0, yref="y domain", text=name, showarrow=False, xanchor="left", yanchor="top",
                                font=dict(size=10, color="#888888"))
        if Xp.index.min() <= cur_d <= Xp.index.max():
            figS.add_vline(x=cur_d, line=dict(color="#257de0", width=1.5, dash="dot"))
        base_layout(figS, 340)
        figS.update_xaxes(range=[Xp.index.min(), Xp.index.max()])
        figS.update_layout(showlegend=False, yaxis=dict(range=[0, 1], title="0 calm – 1 crisis", gridcolor="rgba(128,128,128,0.2)"))
        st.plotly_chart(figS, width="stretch")
        st.caption("Shaded bands: tense (80th–95th percentile) and crisis-level (above 95th). Grey areas: crisis episodes. Dotted line: the analysis date.")

        st.markdown("#### What is behind the index?")
        if sc_ is None:
            st.caption("The component breakdown will appear after the next pipeline run.")
        else:
            C = sc_.set_index("date")
            Ct = C[C.index <= t_end].dropna(how="all")
            cl = Ct.iloc[-1].dropna()
            CN = {"premium": ("Sovereign premium", "Extra yield all euro governments pay over AAA issuers (only in the full version)."),
                  "equity": ("Equity market", "How violently euro-area stock prices are moving."),
                  "fi": ("Financial sector", "Stress in banks and insurers."),
                  "mm": ("Money market", "Tension in short-term bank funding."),
                  "bond": ("Bond market", "Volatility of government bond prices.")}
            cl = cl[[k for k in CN if k in cl.index]]
            figC = go.Figure(go.Bar(y=[CN[k][0] for k in cl.index], x=cl.values * 100, orientation="h", marker_color="#257de0",
                                    text=[f"{v * 100:.0f}" for v in cl.values], textposition="outside",
                                    hovertext=[CN[k][1] for k in cl.index], hovertemplate="%{hovertext}<extra></extra>"))
            base_layout(figC, 260)
            figC.update_layout(hovermode="closest", showlegend=False, xaxis=dict(range=[0, 115], title="Percentile of its own history (0 = calmest ever, 100 = most stressed ever)"))
            figC.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
            st.plotly_chart(figC, width="stretch")
            top_k = cl.idxmax()
            st.markdown(f"**Right now, the most stressed component is: {CN[top_k][0].lower()}** ({cl.max() * 100:.0f}th percentile). {CN[top_k][1]}")
            with st.expander("Show the components over time"):
                pick = st.multiselect("Components", [CN[k][0] for k in cl.index], default=[CN[k][0] for k in cl.index])
                figT = go.Figure()
                inv = {v[0]: k for k, v in CN.items()}
                palette = ["#257de0", "#f47230", "#00b894", "#8e44ad", "#c9a000"]
                Cp = C[C.index >= Xp.index.min()]
                for i, nm in enumerate(pick):
                    k = inv[nm]
                    if k in Cp:
                        figT.add_trace(go.Scatter(x=Cp.index, y=Cp[k] * 100, name=nm, line=dict(width=1.5, color=palette[i % 5]), hovertemplate="%{y:.0f}"))
                base_layout(figT, 320)
                figT.update_layout(yaxis_title="Percentile (0–100)")
                st.plotly_chart(figT, width="stretch")

        st.markdown(f"#### Does stress move the {SHORT[country]} spread?")
        M_ = D.dropna(subset=["stress_display", "spread"])
        if len(M_) > 24:
            r_ = np.corrcoef(M_["stress_display"], M_["spread"])[0, 1]
            figX = go.Figure(go.Scatter(x=M_["stress_display"], y=M_["spread"], mode="markers",
                                        marker=dict(size=7, color=M_.index.year, colorscale="Viridis", showscale=True,
                                                    colorbar=dict(title="Year", thickness=10), line=dict(width=0.5, color="rgba(255,255,255,0.6)")),
                                        text=[fm(x, True) for x in M_.index], hovertemplate="%{text}<br>stress %{x:.2f}, spread %{y:.0f} bp<extra></extra>"))
            base_layout(figX, 340)
            figX.update_layout(hovermode="closest", xaxis_title="Monthly stress index (full version)", yaxis_title=f"{SHORT[country]} spread (bp)", showlegend=False)
            st.plotly_chart(figX, width="stretch")
            st.caption(f"Each dot is a month since 2009. Correlation: **{r_:+.2f}**. Stress and spreads tend to rise together, "
                       "which is why the model uses the market-only version of stress: it controls for general nervousness without using the spread itself.")
        with st.expander("How is the index built?"):
            st.markdown("""
1. **Components.** Four daily stress indicators from the ECB (equity, financial sector, money market, bond market) plus, in the full version,
   the **sovereign premium**: the average extra yield of all euro issuers over AAA-rated ones.
2. **Same scale.** Each component is converted to its **percentile rank in its own past** (expanding window, so no look-ahead).
3. **Combination.** Components are not averaged equally: following the ECB's CISS idea, the index gives **more weight when components move together**
   (a market-wide panic), using a correlation measure updated daily.
4. **Two versions.** The full version describes the market. The market-only version excludes the sovereign premium, because that premium is almost an
   average spread: using it to explain spreads would be circular.
5. **Check.** The index peaks in 2011–12, March 2020 and 2022, and stays low in the calm of 2017–2018.

*Limit:* the ECB components are contributions to its composite indicator, so they are not fully independent of each other.""")

# ================================================================= 6. ECB
with tab6:
    st.markdown("### ECB tone: more \"hawkish\" or \"dovish\"?")
    st.markdown("We read the public speeches of ECB officials and count **monetary-policy phrases**. "
                "🦅 **Hawkish** = tightening message (\"raise interest rates\", \"inflationary pressures\"). "
                "🕊️ **Dovish** = supportive message (\"accommodative\", \"downside risks\"). "
                "A negation flips the meaning (\"not accommodative\" counts as hawkish) and mood words (\"I am not happy\") are ignored.")
    if ecb is None or spc is None:
        st.info("The index will be available after the next pipeline run.")
    else:
        E = ecb.set_index("month")["hawk_net_3m"].dropna()
        mu, sg = E.mean(), E.std()
        if "hawk_spkadj_3m" in ecb:      # tone vs what each speaker usually says, in units of its own recent spread (past only)
            A_ = ecb.set_index("month")["hawk_spkadj_3m"]
            Z = (A_ / A_.shift(1).rolling(60, min_periods=24).std()).dropna()
        else:
            Z = pd.Series(dtype=float)
        Et = E[E.index <= t]
        cur = Et.iloc[-1] if len(Et) else np.nan
        Zt = Z[Z.index <= t]
        if not np.isnan(cur):
            zc = Zt.iloc[-1] if len(Zt) else (cur - mu) / sg
            lab = "🦅 rather hawkish" if zc > 0.5 else ("🕊️ rather dovish" if zc < -0.5 else "⚖️ neutral")
            c1, c2 = st.columns([1, 2])
            c1.metric(f"Tone in {fm(Et.index[-1])}", lab, help="3-month average of each speech's tone minus what its speaker usually says (past speeches only).")
            c2.markdown(f"The reading compares each speech with **what its speaker usually says** (so a month with many naturally hawkish speakers does not look hawkish by itself). "
                        f"Latest value: **{zc:+.1f}** typical deviations from normal. For reference, the raw phrase index is {cur:+.2f}, on a scale that leans dovish "
                        f"(average {mu:+.2f} since 1999). "
                        f"{'The ECB is speaking more firmly than usual: it stresses the inflation risk.' if zc > 0.5 else ('The ECB is speaking more softly than usual: it stresses support for the economy.' if zc < -0.5 else 'The tone is close to its recent norm.')}")
        view = st.radio("Chart", ["Compared with what speakers usually say (recommended)", "Raw phrase index"], horizontal=True, key="ecb_view") if len(Z) else "Raw phrase index"
        rel = view.startswith("Compared")
        Y = Z if rel else E
        figE = go.Figure()
        figE.add_trace(go.Scatter(x=Y.index, y=Y.values, line=dict(color=FONT, width=2), name="Index (3-month average)",
                                  hovertemplate="%{y:+.2f}"))
        figE.add_hline(y=0 if rel else mu, line=dict(color="#888888", dash="dot", width=1))
        for i_, (a, b, name) in enumerate([("2011-03-01", "2011-07-31", "2011 hikes"), ("2012-07-01", "2012-10-31", "Whatever it takes"),
                                           ("2015-01-01", "2016-06-30", "QE"), ("2022-06-01", "2023-09-30", "2022-23 tightening")]):
            figE.add_vrect(x0=a, x1=b, fillcolor="rgba(128,128,128,0.13)", line_width=0)
            figE.add_annotation(x=a, y=1.0 - 0.09 * (i_ % 2), yref="y domain", text=name, showarrow=False, xanchor="left", yanchor="top",
                                font=dict(size=10, color="#888888"))
        if Y.index.min() <= t <= Y.index.max():
            figE.add_vline(x=t, line=dict(color="#257de0", width=1.5, dash="dot"))
        base_layout(figE, 330)
        figE.update_xaxes(range=[Y.index.min(), Y.index.max()])
        figE.update_layout(showlegend=False, yaxis_title=("← softer than usual · firmer than usual →" if rel else "← dovish · hawkish →"))
        st.plotly_chart(figE, width="stretch")
        st.caption(("Zero = what speakers usually say (computed with past speeches only); the scale is the typical size of recent deviations. " if rel else
                    "Grey dotted line: average since 1999. ") +
                   "Grey areas: well-known episodes used as a check (the index should sit on the right side there).")

        # --- what drives the tone: phrases over the last 3 months
        st.markdown("#### Which phrases drive the tone?")
        win = spc[(spc.date <= t + pd.offsets.MonthEnd(0)) & (spc.date > t + pd.offsets.MonthEnd(0) - pd.DateOffset(months=3))]
        cnt = {}
        for ts in win["top_terms"].dropna():
            for part in str(ts).split("; "):
                part = part.strip()
                if len(part) > 3 and part[0] in "+-" and " x" in part:
                    ph, n = part[1:].rsplit(" x", 1)
                    cnt[(ph, part[0])] = cnt.get((ph, part[0]), 0) + int(n)
        if cnt:
            P_ = pd.DataFrame([(k[0], k[1], v) for k, v in cnt.items()], columns=["phrase", "sign", "n"])
            hk = P_[P_.sign == "+"].nlargest(6, "n").iloc[::-1]
            dv = P_[P_.sign == "-"].nlargest(6, "n").iloc[::-1]
            g1, g2 = st.columns(2)
            for gcol, dd, ttl, colr in ((g1, hk, "🦅 Hawkish phrases", "#d64545"), (g2, dv, "🕊️ Dovish phrases", "#257de0")):
                with gcol:
                    st.markdown(f"**{ttl}**")
                    fg = go.Figure(go.Bar(y=dd.phrase, x=dd.n, orientation="h", marker_color=colr, text=dd.n, textposition="outside"))
                    base_layout(fg, 230)
                    fg.update_layout(hovermode="closest", showlegend=False, xaxis=dict(visible=False))
                    st.plotly_chart(fg, width="stretch", key=f"phr_{ttl[:6]}")
            st.caption("Most frequent phrases in the speeches of the 3 months up to the analysis date (top 5 per speech). "
                       "A negation flips the side: \"not accommodative\" is counted as hawkish.")
        else:
            st.caption("No scored speech in the 3 months before this date.")

        # --- who is speaking
        if "spk_w" in spc:
            st.markdown("#### Who is speaking?")
            yr = spc[(spc.date <= t + pd.offsets.MonthEnd(0)) & (spc.date > t + pd.offsets.MonthEnd(0) - pd.DateOffset(months=12))].dropna(subset=["net"])
            if len(yr):
                yr = yr.assign(group=np.where(yr.spk_w > 1, "Executive Board", "Other officials"))
                tb = yr.groupby("group").agg(speeches=("net", "size"), average_tone=("net", "mean")).round(2).reset_index()
                tb.columns = ["Speakers", "Speeches (12 months)", "Average tone"]
                st.dataframe(tb, hide_index=True, width="stretch")
                st.caption("The Executive Board (President, Vice-President, members) sets the line; national governors often differ. "
                           "Weighting Board speakers 3× barely changes the index (see below), so the simple version is kept.")

        st.markdown("#### Latest speeches")
        last = spc[spc.date <= t + pd.offsets.MonthEnd(0)].head(8)
        for _, r in last.iterrows():
            if pd.isna(r.net):
                badge = "➖ too few phrases found"
            else:
                badge = "🦅 hawkish" if r.net > 0.25 else ("🕊️ dovish" if r.net < -0.25 else "⚖️ neutral")
                badge += f" ({r.net:+.2f})"
            st.markdown(f"**{r.date:%d/%m/%Y}** · {r.speakers}: *{r.title}*  \n{badge} · phrases: {r.top_terms if isinstance(r.top_terms, str) else '—'}")

        st.markdown("#### Does it change anything for spreads?")
        if ecbA is not None and ecbB is not None:
            rA = ecbA[(ecbA.periode == "full") & (ecbA.modele == best)].iloc[0]
            rB = ecbB[ecbB.pays == "tous"].iloc[0]
            if rA.distinct_du_hasard == 1:
                st.success(f"**Test A (helps explain the spread level):** adding the ECB tone reduces {MODEL_NAME}'s error by "
                           f"**{rA.gain_pct:.1f}%**, more than the {rA.placebo_max_pct:.1f}% of the best \"random\" attempt. A signal, to be treated with caution.")
            else:
                st.warning(f"**Test A (helps explain the spread level):** adding the ECB tone changes {MODEL_NAME}'s error by "
                           f"{rA.gain_pct:+.1f}%, **no better than a randomly shifted index** ({rA.placebo_max_pct:+.1f}% at best). No evidence of an effect.")
            par_pays = ", ".join(f"{c} {ecbB[ecbB.pays == c].iloc[0].corr_residu:+.2f}" for c in COUNTRIES_APP if (ecbB.pays == c).any())
            if rB.ic95_bas <= 0 <= rB.ic95_haut:
                st.warning(f"**Test B (explains the gap to fair value):** correlation of {rB.corr_residu:+.2f} between the tone and the gap, "
                           "but the confidence interval includes 0: **nothing distinguishable from chance**.")
            else:
                st.info(f"**Test B (explains the gap to fair value):** in months when the ECB sounds more hawkish, the gap to fair value is "
                        f"higher on average (correlation {rB.corr_residu:+.2f}, interval {rB.ic95_bas:+.2f} to {rB.ic95_haut:+.2f}, excluding 0). "
                        f"By country: {par_pays}. **However**, this is a simultaneous relationship: today's tone does not predict how the gap "
                        f"moves over the next 3 months ({rB.corr_variation_residu_3m:+.2f}), and it is mostly visible for France. It may reflect a "
                        "common period (high inflation and rates) rather than an effect of the speeches.")
            st.caption("The \"random test\" reruns the same model with the index shifted by a random amount of time: same shape, but no real link with spreads. "
                       "Correlation is not causation: the ECB may also react to spreads.")
        if ecbV is not None:
            with st.expander("What else did we try to improve the indicator? (9 variants tested)"):
                NM = {"hawk_base_3m": "Current index", "hawk_spk_3m": "Weighted by speaker (Board ×3)", "hawk_centred_3m": "Minus usual level (5 years)",
                      "hawk_z_3m": "Standardised vs usual level", "hawk_spk_z_3m": "Speaker-weighted and standardised",
                      "hawk_surprise_3m": "Change vs last 12 months", "pol_3m": "Policy axis only",
                      "risk_3m": "Risk-talk intensity", "frag_3m": "Fragmentation vocabulary"}
                V = ecbV.copy()
                tbl = pd.DataFrame({
                    "Variant": V.variante.map(NM),
                    "Episodes right (of 4)": V.episodes_ok_sur_4.map(lambda x: "—" if pd.isna(x) else f"{x:.0f}"),
                    "Link with gap to fair value": [f"{a:+.2f}  [{b:+.2f}, {c:+.2f}]" for a, b, c in zip(V.corr_residu, V.ic95_bas, V.ic95_haut)],
                    "Link with next ECB rate move (6 m)": V.corr_taux_futur_6m.map(lambda x: "—" if pd.isna(x) else f"{x:+.2f}"),
                    "Improves the model?": ["yes" if k else "no" for k in V.retenue_regle]})
                st.dataframe(tbl, hide_index=True, width="stretch")
                st.markdown("**What we learned**\n"
                            "- **Nothing improves the spread model.** None of the 9 variants beats randomly shifted copies of itself, so the model keeps using the original index (itself weak).\n"
                            "- **Weighting by speaker changes almost nothing** (correlation 0.999 with the original): not worth the complexity.\n"
                            "- **Standardising removes the +0.20 link with the gap**: that link looks like a slow, shared trend (for instance, 2022 onwards combined a firmer ECB and wide gaps) rather than speeches moving spreads.\n"
                            "- **Standardised tone looks better at announcing ECB rate moves, but only because of 2022–23.** Outside that episode the link is about zero (−0.02), so it is **not** evidence of predictive power. It is used here because it is easier to read, not because it forecasts.\n"
                            "- **Risk-talk intensity** and **fragmentation vocabulary** are negatively linked to the gap (the ECB talks about them more when spreads are *below* fair value), with no predictive value: probably the ECB reacting to market conditions, not the reverse.")
                if ecbL:
                    st.markdown(f"**A data-learned vocabulary does worse than the hand-built one.** A model that learns which words precede rate moves (trained before mid-2014, tested from 2015) "
                                f"has a correlation of {ecbL['corr_test_learned_same_speeches']:+.2f} with later rate moves, versus **{ecbL['corr_test_lexicon_same_speeches']:+.2f}** for the phrase lexicon on the same speeches. "
                                "Its top words are dates and meeting names, i.e. it memorised the past instead of learning monetary language.")
                st.caption("Nine variants were compared: with that many tries, one apparent success could be luck, so a variant had to beat the best random shift, pass all four episodes and have a confidence interval excluding 0.")
        if ecbV2 is not None:
            with st.expander("Second round: better reading of each sentence (4 more variants + a market check)"):
                NM2 = {"hawk_base_3m": "Current phrase index", "hawk_z_3m": "Standardised vs usual level", "hawk_dir_3m": "+ direction rules",
                       "hawk_topic_3m": "+ weight by monetary-policy content", "hawk_spkadj_3m": "+ minus the speaker's usual tone",
                       "hawk_all_3m": "All three together"}
                W = ecbV2.copy()
                tb2 = pd.DataFrame({"Variant": W.variante.map(NM2),
                                    "Speeches scored": W.couverture_variante.map(lambda x: f"{x * 100:.0f}%"),
                                    "Episodes right (of 4)": W.episodes_ok_sur_4.map(lambda x: f"{x:.0f}"),
                                    "Link with gap to fair value": [f"{a:+.2f}  [{b:+.2f}, {c:+.2f}]" for a, b, c in zip(W.corr_residu, W.ic95_bas, W.ic95_haut)],
                                    "Improves the model?": ["yes" if k else "no" for k in W.retenue_regle]})
                st.dataframe(tb2, hide_index=True, width="stretch")
                st.markdown("**New rules:** a topic and a direction word close together count as a signal (\"inflation has risen\" is hawkish, \"growth is slowing\" dovish, "
                            "a negation flips it), speeches that are not in English are dropped, and each speech can be compared with what its speaker usually says.")
                st.markdown("- **Coverage rises from 55% to 68% of speeches** while all four known episodes are still on the right side.\n"
                            "- **Still nothing that improves the spread model:** no variant beats randomly shifted copies of itself.")
                if ecbEv is not None and len(ecbEv):
                    E1 = ecbEv[(ecbEv.sous_echantillon == "tous")].set_index("ton")
                    nm_t = {"net": "Phrases only", "net_dir": "+ direction rules", "net_dir_adj": "+ minus speaker's usual tone"}
                    ev = pd.DataFrame({"Tone measure": [nm_t.get(i, i) for i in E1.index],
                                       "Speeches": E1.n.values,
                                       "Move of 2-year yield per +1 of tone (bp)": [f"{x:+.2f}" for x in E1.pente_pb_par_unite],
                                       "Chance it is luck (p)": [f"{x:.2f}" for x in E1.p_permutation]})
                    st.markdown("**Market check.** Does a speech's tone move the euro 2-year yield (which reflects expected ECB rates) in the next two days?")
                    st.dataframe(ev, hide_index=True, width="stretch")
                    st.markdown("The sign is right everywhere and each refinement helps a little (the effect grows from phrases only, to direction rules, to speaker-adjusted), "
                                "but **no result is clearly distinguishable from luck** (p above 0.05), and the size is tiny, under 1 basis point per full unit of tone. "
                                "Speeches are rarely news for markets. The speaker-adjusted version is shown above because it covers more speeches and avoids composition effects, "
                                "**not because it forecasts**.")
                st.caption("Permutation test: the same tones shuffled within each year. About 15 comparisons were made, so isolated p-values near 0.05 should not be over-read.")
        with st.expander("Limits of this indicator"):
            st.markdown("- It is a **phrase counter**, not real understanding of the text: it does not detect irony or nuance.\n"
                        "- It counts what is said, not what is decided (rate decisions have their own effect).\n"
                        "- Speeches are irregular: some months have very few, so the tone is carried over from the previous month.\n"
                        "- This is an **exploratory** indicator, not a solid result.")

# ================================================================= 7. POLITICS
with tab7:
    st.markdown("### Politics: do elections and political uncertainty move the gap?")
    st.markdown("Fundamentals do not include politics. So if investors fear an election outcome, it should show up in the **gap to fair value**, "
                "not in the fair value itself. Two tests: (1) a news-based **policy uncertainty index** for each country, "
                "(2) the gap **around national elections**.")
    if epu is None or elec is None or evp is None:
        st.info("The political analysis will be available after the next pipeline run.")
    else:
        U = epu.set_index("month")[f"d_epu_{country}"].dropna()
        figU = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.5, 0.5],
                             subplot_titles=(f"Policy uncertainty: {SHORT[country]} minus Germany (standardised)", "Gap to fair value (bp)"))
        figU.add_trace(go.Scatter(x=U.index, y=U.values, line=dict(color=COLORS[country], width=2), name="Uncertainty",
                                  hovertemplate="%{y:+.2f}"), 1, 1)
        figU.add_trace(go.Bar(x=D.index, y=D["residu"], marker_color=np.where(D["residu"] >= 0, RED, BLUE), name="Gap",
                              showlegend=False, hovertemplate="%{y:+.0f} bp"), 2, 1)
        for _, e in elec[elec.country == country].iterrows():
            for r in (1, 2):
                figU.add_vline(x=e.date, line=dict(color="#c0392b", width=1, dash="dashdot"), row=r, col=1)
        figU.add_hline(y=0, line=dict(color="#888888", width=1), row=1, col=1)
        base_layout(figU, 460)
        figU.update_layout(showlegend=False)
        st.plotly_chart(figU, width="stretch")
        st.caption("Red dash-dot lines: national elections (scheduled and snap). Uncertainty is measured relative to Germany and to each country's own history; "
                   "it uses a one-month publication lag.")

        st.markdown("#### What happens to the gap around elections?")
        P_ = evp[evp.country == "tous"].sort_values("k")
        P_c = evp[evp.country == country].sort_values("k")
        figV = go.Figure()
        figV.add_trace(go.Bar(x=P_["k"], y=P_["mean"], name="All three countries", marker_color="#9aa0a6",
                              hovertemplate="month %{x}: %{y:+.1f} bp<extra>All</extra>"))
        if len(P_c):
            figV.add_trace(go.Scatter(x=P_c["k"], y=P_c["mean"], name=SHORT[country], mode="lines+markers",
                                      line=dict(color=COLORS[country], width=2), hovertemplate="month %{x}: %{y:+.1f} bp<extra>" + SHORT[country] + "</extra>"))
        figV.add_vline(x=0, line=dict(color="#c0392b", width=1.5, dash="dash"))
        base_layout(figV, 340)
        figV.update_layout(hovermode="closest", xaxis_title="Months relative to the election month (0 = election)", yaxis_title="Average gap vs country norm (bp)",
                           legend=dict(orientation="h", y=1.12, x=0))
        st.plotly_chart(figV, width="stretch")
        st.caption("Average gap to fair value (relative to each country's own average) in the months before and after national elections. "
                   "Only elections from 2009 onward can be measured, because the model needs 10 years of history before its first prediction.")
        if evs is not None and len(evs):
            r_all = evs[evs.groupe == "toutes"].iloc[0]
            sig = (r_all.p_pre < 0.05) or (r_all.p_post < 0.05)
            msg = (f"Across **{int(r_all.n_events)} elections**, the gap averages **{r_all.pre:+.0f} bp** in the 3 months before and "
                   f"**{r_all.post:+.0f} bp** in the 3 months from election month onward. "
                   f"Compared with randomly drawn dates, these values are {'**unusual**' if sig else '**not unusual**'} "
                   f"(p = {r_all.p_pre:.2f} before, {r_all.p_post:.2f} after; below 0.05 would count as unusual).")
            (st.success if sig else st.warning)(msg)
        if polA is not None and polB is not None:
            rA = polA[(polA.periode == "full") & (polA.modele == best)].iloc[0]
            rB = polB[polB.pays == "tous"].iloc[0]
            if rA.distinct_du_hasard == 1:
                st.success(f"**Uncertainty index as a model input:** reduces {MODEL_NAME}'s error by **{rA.gain_pct:.1f}%**, more than the best random test ({rA.placebo_max_pct:+.1f}%). A signal, to be treated with caution.")
            else:
                st.warning(f"**Uncertainty index as a model input:** changes {MODEL_NAME}'s error by {rA.gain_pct:+.1f}%, "
                           f"**no better than a randomly shifted index** ({rA.placebo_max_pct:+.1f}% at best). No evidence it improves the fair value.")
            by_c = ", ".join(f"{c} {polB[polB.pays == c].iloc[0].corr_residu:+.2f}" for c in COUNTRIES_APP if (polB.pays == c).any())
            if rB.ic95_bas <= 0 <= rB.ic95_haut:
                st.warning(f"**Uncertainty index vs the gap:** correlation {rB.corr_residu:+.2f} (by country: {by_c}); the confidence interval includes 0, "
                           "so **nothing distinguishable from chance**.")
            else:
                st.info(f"**Uncertainty index vs the gap:** correlation {rB.corr_residu:+.2f} (by country: {by_c}), interval {rB.ic95_bas:+.2f} to {rB.ic95_haut:+.2f}.")
        with st.expander("Election calendar and individual results"):
            if evt is not None:
                E_ = evt.copy()
                E_["before (bp)"] = E_[[f"k{k}" for k in (-3, -2, -1)]].mean(axis=1).round(0)
                E_["from election (bp)"] = E_[[f"k{k}" for k in (0, 1, 2, 3)]].mean(axis=1).round(0)
                E_["type"] = np.where(E_.snap == 1, "snap / early", "scheduled")
                E_["date"] = E_["date"].dt.strftime("%d/%m/%Y")
                st.dataframe(E_[["country", "date", "kind", "type", "before (bp)", "from election (bp)"]].rename(columns={"kind": "election"}), width="stretch")
                st.caption("Blank values = before 2009 (no out-of-sample fair value yet). Calendar compiled by hand from public sources; first round dates for France.")
        with st.expander("Limits"):
            st.markdown("- Only **about 16 elections** can be measured, so even a real effect would be hard to detect.\n"
                        "- Elections are not isolated: they often coincide with crises (Spain 2011, Italy 2018 and 2022, France 2024).\n"
                        "- The uncertainty index counts newspaper articles, so it also reacts to non-electoral news.\n"
                        "- Snap elections could not be anticipated; scheduled ones could. We split the two in the summary.")

# ================================================================= 5. METHOD
with tab5:
    st.markdown("""
### The question
A country like Italy pays more than Germany to borrow for 10 years. **Is this gap (the spread) justified by the country's economy,
or does it reflect something else** (market fear, speculation, politics)?

### The method, in 4 steps
1. **The data.** 10-year yields (ECB) and economic indicators (Eurostat), always **compared with Germany**: debt, deficit, growth, unemployment,
   inflation, production, confidence. A market stress index is added.
2. **The fair value.** A model learns the relationship between these indicators and the spread. Its prediction is the "justified" spread.
3. **The gap.** Observed − fair value. Positive: the market asks more than the economy justifies.
4. **The honest test.** For each date, the model may only use what was known *before* ("walk-forward"), with real publication delays.

### Limits to keep in mind
- Little truly independent data (about 340 months, strongly correlated with each other).
- Economic indicators move slowly, markets move fast.
- Different regimes (euro, 2012 crisis, ECB bond purchases).
- Figures are used as published today (revised), with estimated publication delays.
- A gap is **not** a trading opportunity.

### Glossary
- **bp (basis point)**: 0.01 percentage point. 100 bp = 1 point.
- **Spread**: a country's 10-year yield minus the German (Bund) yield.
- **Fair value**: the spread justified by fundamentals, according to the model.
- **Walk-forward**: a test that replays history using only the past.
- **Elastic Net / XGBoost**: two models, one simple and linear, one more flexible.
- **SHAP**: a method that splits a prediction among the variables.
- **Market stress (CISS)**: ECB index from 0 (calm) to 1 (crisis).
- **QE**: bond purchases by the ECB (2015–2022).
- **Hawkish / dovish**: favouring tighter / looser monetary policy.
""")
