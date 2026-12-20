"""Dengue Outbreak Early-Warning Dashboard (BAM project).

Run locally:   streamlit run app.py
Files needed next to this script: dengue_pipeline.py, dengue_features_train.csv,
dengue_labels_train.csv (or inside data/), model_results.csv, test_predictions.csv, best_model.json
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor

import dengue_pipeline as dp

st.set_page_config(page_title="Dengue Early-Warning | BAM", page_icon="🦟", layout="wide")

CITY_NAME = {"sj": "San Juan", "iq": "Iquitos"}
# Colour scheme: navy, royal blue, mint and amber
NAVY, BLUE, MINT, AMBER = "#111842", "#2b3f94", "#34b37e", "#f5b83d"
CITY_COL = {"San Juan": BLUE, "Iquitos": MINT}
INK, GREY, RED = NAVY, "#9aa1bd", "#e5484d"
BAND_COL = {"GREEN": MINT, "AMBER": AMBER, "RED": RED}
FONT = "Calibri, Carlito, 'Segoe UI', sans-serif"
NAVY_SCALE = [[0, "#eef1f6"], [0.5, "#7d8bc9"], [1, BLUE]]
HERE = os.path.dirname(os.path.abspath(__file__))

# Calibri everywhere, minimum font size 12 px, white "cards" for charts, metrics and tables
st.markdown(f"""<style>
html, body, [class*="css"], .stApp, .stMarkdown, button, input, select, textarea {{ font-family: {FONT} !important; }}
[data-testid="stCaptionContainer"], .stApp small, [data-testid="stWidgetLabel"] p {{ font-size: 14px !important; }}
.stApp code {{ font-family: {FONT} !important; font-size: 15px !important; color: {BLUE}; background: #e4e8f5; }}
h1 {{ color: {NAVY}; font-weight: 700; font-size: 2.2rem !important; }}
h2, h3, h4, h5 {{ color: {NAVY}; font-weight: 700; }}
.block-container {{ padding-top: 2.2rem; }}
[data-testid="stSidebar"] h1 {{ color: #ffffff; font-size: 1.6rem !important; }}
[data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] small {{ color: #5fd39c !important; font-size: 14px !important; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: 6px 4px; font-size: 16px; }}
[data-testid="stMetric"], [data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stGraphVizChart"] {{
    background: #ffffff; border-radius: 14px; padding: 14px 16px; box-shadow: 0 2px 10px rgba(17,24,66,0.07); }}
[data-testid="stMetricLabel"] p {{ font-size: 15px !important; color: #5a6185; }}
[data-testid="stMetricValue"] {{ color: {BLUE}; font-weight: 700; font-size: 2rem !important; }}
[data-testid="stMetricDelta"] {{ font-size: 14px !important; }}
[data-testid="stAlert"] {{ border-radius: 12px; }}
.stTabs [data-baseweb="tab"] {{ font-size: 16px; font-weight: 600; }}
.stTabs [aria-selected="true"] {{ color: {BLUE}; }}
</style>""", unsafe_allow_html=True)


def path(name):
    for p in [os.path.join(HERE, name), os.path.join(HERE, "data", name)]:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


# ---------------------------------------------------------------- data + model
@st.cache_data
def load():
    raw = dp.load_raw(path("dengue_features_train.csv"), path("dengue_labels_train.csv"))
    df = dp.clean(raw)
    df["City"] = df.city.map(CITY_NAME)
    full = dp.add_features(df)
    known, future = dp.split_known_future(full)
    results = pd.read_csv(path("model_results.csv")).rename(columns={"Unnamed: 0": "Model"})
    if "Model" not in results.columns:
        results = results.rename(columns={results.columns[0]: "Model"})
    preds = pd.read_csv(path("test_predictions.csv"), parse_dates=["week_start_date", "forecast_date"])
    meta = json.load(open(path("best_model.json")))
    return raw, df, known, future, results, preds, meta


@st.cache_resource
def final_model(_known, params_json):
    params = json.loads(params_json)
    m = GradientBoostingRegressor(random_state=42, subsample=0.8, **params)
    m.fit(_known[dp.feature_columns()], np.log1p(_known.target))
    return m


raw, df, known, future, results, preds, meta = load()
FEATS = dp.feature_columns()
BEST = meta["best_model"]
GB_PARAMS = meta["best_params"].get("Gradient Boosting (tuned)", {})
model = final_model(known, json.dumps(GB_PARAMS))
FACTOR_DEFAULT = float(meta.get("alert_factor", 0.7))


def forecast(X):
    return np.clip(np.expm1(model.predict(X)), 0, None)


def band(v, city, f):
    return dp.alert_level(v, city, f).split(":")[0]


def style(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=60, b=10), template="plotly_white", title_y=0.97,
                      legend=dict(orientation="h", y=-0.12, x=0, yanchor="top", title_text="", font_size=13),
                      hovermode="x unified", font=dict(family=FONT, color=INK, size=13),
                      title_font=dict(family=FONT, size=18, color=NAVY), hoverlabel=dict(font_family=FONT, font_size=13),
                      paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", colorway=[BLUE, MINT, AMBER, NAVY, GREY])
    fig.update_xaxes(gridcolor="#edf0f6", linecolor="#dfe3ec", tickfont_size=12, title_font_size=13)
    fig.update_yaxes(gridcolor="#edf0f6", linecolor="#dfe3ec", tickfont_size=12, title_font_size=13)
    fig.update_annotations(font_size=12)
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🦟 Dengue Early-Warning")
st.sidebar.caption("BAM Project: Predictive Analytics | Operations domain")
page = st.sidebar.radio("Go to", ["1. Business Problem", "2. Graphical EDA", "3. Methodology",
                                  "4. Models Comparison", "5. Results", "6. Live Demo"])
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model in use:** {BEST}  \n**Forecast horizon:** {meta['horizon']} weeks ahead  \n"
                    f"**Data:** DengAI (NOAA / CDC), {len(raw):,} city-weeks")

# ================================================================= 1. BUSINESS
if page.startswith("1"):
    st.title("Forecasting dengue cases 4 weeks ahead")
    st.markdown("#### So that hospitals and vector-control teams act **before** the wave peaks, not after")
    sj = df[df.city == "sj"].total_cases
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Worst week, San Juan", f"{sj.max():,} cases", f"{sj.max() / sj.median():.0f}x a typical week", delta_color="off")
    c2.metric("Typical (median) week, San Juan", f"{sj.median():.0f} cases")
    c3.metric("Lead time given by the model", "4 weeks")
    test_mae = results.set_index("Model").loc[BEST, "MAE"]
    naive_mae = results.set_index("Model").loc["Naive persistence", "MAE"]
    c4.metric("Error vs 'same as this week'", f"{test_mae:.1f} vs {naive_mae:.1f} cases/wk",
              f"-{(1 - test_mae / naive_mae):.0%} error", delta_color="inverse")

    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("The business problem")
        st.markdown("""
**Who:** city health department and its hospitals (San Juan, Puerto Rico and Iquitos, Peru).

**Decisions taken every week:**
1. **Hospital capacity**: beds, nurses, platelet units to keep ready
2. **Vector control**: when and where to send fogging crews and larvae clean-up drives (these work only *before* the peak)
3. **Public communication**: when to issue an alert

**Why prediction:** surveillance tells us *last week*. Every action above takes **2 to 6 weeks** to set up, so reacting to today's count is always one wave late.

**Predictive question:** using climate and surveillance data available today, **how many cases will each city report 4 weeks from now?**
""")
    with right:
        st.subheader("Type of problem")
        st.markdown("""
- **Supervised learning**: every past week has a known outcome (`total_cases`), and we learn X → y
- **Regression**: the target is a count (0 to 461), not a yes/no class; the alert band is derived from it
- **Time series**: no shuffling; past cases are valid predictors
- **Not unsupervised**: clustering finds similar weeks but never says *how many cases*, and cannot be scored against reality
""")
        st.subheader("Cost of mistakes")
        st.markdown("""
| Error | Consequence |
|---|---|
| Under-forecast (missed outbreak) | Beds run out, patients turned away. **Most costly** |
| Over-forecast (false alarm) | Idle staff, wasted insecticide. Recoverable |
""")
    st.subheader("Alert playbook driven by the forecast")
    st.dataframe(pd.DataFrame({
        "Band": ["🟢 GREEN", "🟠 AMBER", "🔴 RED"],
        "Rule (forecast for t+4)": ["below city's 75th percentile", "75th to 90th percentile", "above 90th percentile (outbreak)"],
        "San Juan cut-off": [f"< {dp.THRESHOLDS['sj'][0]}", f"{dp.THRESHOLDS['sj'][0]} to {dp.THRESHOLDS['sj'][1]}", f"≥ {dp.THRESHOLDS['sj'][1]}"],
        "Iquitos cut-off": [f"< {dp.THRESHOLDS['iq'][0]}", f"{dp.THRESHOLDS['iq'][0]} to {dp.THRESHOLDS['iq'][1]}", f"≥ {dp.THRESHOLDS['iq'][1]}"],
        "Action": ["Routine surveillance", "Pre-book surge nurses, check platelet stock, larvae clean-up in hotspots",
                   "Open surge beds, start fogging, public advisory"]}), hide_index=True, width="stretch")

# ================================================================= 2. EDA
elif page.startswith("2"):
    st.title("Graphical EDA")
    cities = st.multiselect("Cities", ["San Juan", "Iquitos"], default=["San Juan", "Iquitos"])
    d = df[df.City.isin(cities)]
    if d.empty:
        st.warning("Pick at least one city."); st.stop()

    t1, t2, t3, t4 = st.tabs(["Cases over time", "Distribution & seasonality", "Climate drivers (lags)", "Correlation & collinearity"])
    with t1:
        fig = px.line(d, x="week_start_date", y="total_cases", color="City", color_discrete_map=CITY_COL,
                      labels={"week_start_date": "Week", "total_cases": "Weekly cases"}, title="Weekly dengue cases")
        for c in cities:
            code = [k for k, v in CITY_NAME.items() if v == c][0]
            fig.add_hline(y=dp.THRESHOLDS[code][1], line_dash="dot", line_color=CITY_COL[c],
                          annotation_text=f"{c} outbreak line", annotation_position="top right" if code == "iq" else "top left")
        st.plotly_chart(style(fig, 420), width="stretch")
        st.info("**Insight:** cases arrive in waves that build over several weeks, so momentum is predictable. "
                "Outbreak years (San Juan 1991, 1994, 1998, 2005, 2007) bring several times the cases of a normal season (1994: 6,533 cases vs 492 in 2000).")
        yr = d.groupby(["City", "year"]).total_cases.sum().reset_index()
        st.plotly_chart(style(px.bar(yr, x="year", y="total_cases", color="City", barmode="group", color_discrete_map=CITY_COL,
                                     title="Total cases by year", labels={"total_cases": "Cases"}), 320), width="stretch")
    with t2:
        a, b = st.columns(2)
        log = a.toggle("Log scale (log 1 + cases)")
        h = d.assign(v=np.log1p(d.total_cases) if log else d.total_cases)
        a.plotly_chart(style(px.histogram(h, x="v", color="City", nbins=45, barmode="overlay", opacity=0.75,
                                          color_discrete_map=CITY_COL, labels={"v": "log(1+cases)" if log else "Weekly cases"},
                                          title="Distribution of weekly cases")), width="stretch")
        b.plotly_chart(style(px.box(d, x="City", y="total_cases", color="City", color_discrete_map=CITY_COL,
                                    title="Outlier weeks (real outbreaks, kept)")), width="stretch")
        s = d.groupby(["City", "weekofyear"]).total_cases.median().reset_index()
        st.plotly_chart(style(px.line(s, x="weekofyear", y="total_cases", color="City", color_discrete_map=CITY_COL, markers=True,
                                      title="Seasonality: median cases by week of year",
                                      labels={"weekofyear": "Week of year", "total_cases": "Median cases"})), width="stretch")
        st.info("**Insight:** strongly right-skewed counts, so we judge by MAE and train trees on log(1+cases). "
                "Seasons differ by city: San Juan peaks Aug to Nov, Iquitos Dec to Feb, so seasonality is modelled per city.")
    with t3:
        drivers = st.multiselect("Climate drivers", dp.DRIVERS, default=["avg_temp_c", "min_temp_c", "spec_humidity", "stn_rain_mm"])
        rows = []
        for c in cities:
            code = [k for k, v in CITY_NAME.items() if v == c][0]
            s = df[df.city == code].sort_values("week_start_date")
            for v in drivers:
                for L in range(13):
                    rows.append({"City": c, "driver": v, "lag": L, "corr": s.total_cases.corr(s[v].shift(L))})
        lc = pd.DataFrame(rows)
        if not lc.empty:
            fig = px.line(lc, x="lag", y="corr", color="driver", facet_col="City", markers=True,
                          title="Correlation of cases with climate L weeks earlier", labels={"lag": "Lag (weeks)", "corr": "Correlation"})
            st.plotly_chart(style(fig, 400), width="stretch")
        st.info("**Insight:** in San Juan the temperature and humidity signal peaks about **8 weeks earlier** (mosquito "
                "breeding + incubation). That delay is what makes a 4-week-ahead forecast possible. Iquitos' climate signal is weaker.")
        sj = df[df.city == "sj"].sort_values("week_start_date").copy()
        sj["min temp °C, 8-wk avg, 4 wks earlier"] = sj.min_temp_c.rolling(8).mean().shift(4)
        sj["Outbreak week"] = np.where(sj.total_cases > dp.THRESHOLDS["sj"][1], "yes", "no")
        fig = px.scatter(sj.dropna(), x="min temp °C, 8-wk avg, 4 wks earlier", y="total_cases", color="Outbreak week",
                         color_discrete_map={"yes": RED, "no": BLUE}, opacity=0.6, title="San Juan: the temperature gate")
        fig.add_vline(x=23.5, line_dash="dot", line_color=GREY, annotation_text="23.5 °C")
        st.plotly_chart(style(fig), width="stretch")
        st.info("**Insight:** no San Juan outbreak week ever followed an 8-week minimum temperature at or below 23.5 °C. "
                "A threshold effect like this suits tree models, not straight lines.")
    with t4:
        cols = ["veg_mean", "stn_rain_mm", "rain_reanalysis", "avg_temp_c", "min_temp_c", "max_temp_c", "dew_point_c",
                "spec_humidity", "rel_humidity", "temp_range_c", "stn_avg_temp_c", "stn_min_temp_c", "total_cases"]
        cm = d[cols].corr().round(2)
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation heatmap")
        st.plotly_chart(style(fig, 560), width="stretch")
        st.info("**Insight:** temperature, dew point and humidity correlate above 0.9 (VIF up to 531): severe "
                "multicollinearity. We keep one variable per family and add Ridge/Lasso and tree models, which cope with it.")

# ================================================================= 3. METHODOLOGY
elif page.startswith("3"):
    st.title("Data processing and analysis methodology")
    st.graphviz_chart("""
    digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef1f6", color="#2b3f94", fontname="Calibri", fontsize=12, fontcolor="#111842"];
      a [label="Raw data\\n1,456 city-weeks\\n20 climate cols"]; b [label="Cleaning\\nffill per city, drop dup col,\\nK→°C, week 53→52"];
      c [label="Feature engineering\\nlags 2/4/8, 8-wk rolling,\\ncases lags, sin/cos season"]; d [label="Chronological split\\n75% train / 25% unseen"];
      e [label="Models\\n7 algorithms + 2 baselines\\nTimeSeriesSplit CV"]; f [label="Select by CV MAE\\n→ alert dial on\\nout-of-fold forecasts"];
      g [label="Test once on\\nunseen years"]; a->b->c->d->e->f->g }""")
    a, b = st.columns(2)
    with a:
        st.subheader("1. Cleaning")
        miss = raw.isna().mean().mul(100).round(1).sort_values(ascending=False).head(8).rename("% missing")
        st.dataframe(miss, width="stretch")
        st.markdown("""
- **Missing values** (≤ 13%, mostly vegetation in San Juan) → **forward-fill within each city**: weather is persistent; mean-fill would mix cities
- `reanalysis_sat_precip_amt_mm` is an **exact copy** of `precipitation_amt_mm` → dropped
- Kelvin → Celsius; week 53 folded into 52; no duplicate weeks, no negative counts
""")
        st.subheader("3. Train / test split")
        sp = []
        tr, te = dp.time_split(known)
        for nm, part in [("Train", tr), ("Test (unseen)", te)]:
            for c, g in part.groupby("city"):
                sp.append({"City": CITY_NAME[c], "Set": nm, "Start": g.week_start_date.min(), "End": g.week_start_date.max()})
        fig = px.timeline(pd.DataFrame(sp), x_start="Start", x_end="End", y="City", color="Set",
                          color_discrete_map={"Train": BLUE, "Test (unseen)": MINT})
        st.plotly_chart(style(fig, 230), width="stretch")
        st.caption("Chronological, per city. A random split would let the model see the future (leakage).")
    with b:
        st.subheader("2. Preprocessing and feature engineering (49 predictors)")
        st.dataframe(pd.DataFrame({
            "Feature group": ["Target", "City", "Season", "Climate now", "Lagged climate", "Rolling climate", "Surveillance", "Scaling", "Target transform"],
            "Construction": ["cases at week t+4", "city_sj (binary one-hot)", "sin/cos of target week", "8 drivers (one per collinear family)",
                             "each driver at t-2, t-4, t-8", "8-week mean of each driver", "cases t, t-1, t-2, t-3, 4-wk mean, trend",
                             "StandardScaler in pipeline (linear models)", "log(1+y) for tree models"],
            "Why": ["4 weeks of lead time to act", "different scale per city", "week 52 next to week 1", "avoid VIF > 100",
                    "biological delay seen in EDA", "smooths noisy weekly weather", "epidemic momentum",
                    "penalties need a common scale; fit on train only", "outbreak outliers"]}), hide_index=True, width="stretch")
        st.subheader("4. Performance metrics")
        st.dataframe(pd.DataFrame({
            "Metric": ["MAE (primary)", "RMSE", "R²", "Skill vs naive", "Outbreak recall", "Alert precision", "Onset weeks caught"],
            "Meaning": ["avg |actual − forecast| in cases", "punishes big misses", "share of variation explained",
                        "1 − MAE/MAE_naive: does it beat 'same as now'?", "real outbreak weeks flagged RED",
                        "RED alerts that were real", "outbreaks flagged while city still calm"],
            "Why here": ["readable by managers; robust to outbreak spikes", "big misses = overflowing wards", "overall fit",
                         "momentum makes naive strong", "missed outbreak is costliest", "false alarms waste crews",
                         "the early-warning value"]}), hide_index=True, width="stretch")
        st.caption("Not accuracy (that is for classification) and not MAPE (Iquitos often has 0 cases, so MAPE explodes).")

# ================================================================= 4. MODELS
elif page.startswith("4"):
    st.title("Models comparison")
    st.markdown("All models trained on the same 49 predictors and training weeks, scored on the **unseen test years**. "
                "The final model is chosen by **cross-validated MAE on training years** (`CV MAE (train)`), not by the test column, so the test score stays honest.")
    r = results.copy()
    r["Type"] = np.where(r.Model.isin(["Naive persistence", "Seasonal median"]), "Baseline",
                         np.where(r.Model.str.contains("Linear|Ridge|Lasso"), "Linear", "Tree / ensemble"))
    metric = st.selectbox("Metric", ["MAE", "RMSE", "R2", "Skill vs naive", "CV MAE (train)", "Outbreak recall", "Alert precision"])
    asc = metric in ["MAE", "RMSE", "CV MAE (train)"]
    rr = r.dropna(subset=[metric]).sort_values(metric, ascending=not asc)
    fig = px.bar(rr, x=metric, y="Model", orientation="h", color="Type", text=rr[metric].round(3),
                 color_discrete_map={"Baseline": GREY, "Linear": MINT, "Tree / ensemble": BLUE},
                 title=f"{metric} by model ({'lower' if asc else 'higher'} is better)")
    fig.update_yaxes(categoryorder="array", categoryarray=list(rr.Model), title="")
    if metric in ["MAE", "RMSE"]:
        fig.add_vline(x=r.set_index("Model").loc["Naive persistence", metric], line_dash="dot", annotation_text="naive rule")
    st.plotly_chart(style(fig, 520).update_layout(hovermode="closest"), width="stretch")
    show = ["Model", "MAE", "RMSE", "R2", "Skill vs naive", "CV MAE (train)", "MAE San Juan", "MAE Iquitos", "Outbreak recall", "Alert precision"]
    st.dataframe(r[show].set_index("Model").style.format("{:.3f}").highlight_min(subset=["MAE", "RMSE", "CV MAE (train)"], color="#d6f3e5")
                 .highlight_max(subset=["R2", "Skill vs naive"], color="#d6f3e5"), width="stretch")
    a, b = st.columns(2)
    with a:
        cv = r.dropna(subset=["CV MAE (train)"])
        fig = px.scatter(cv, x="CV MAE (train)", y="MAE", text="Model", color="Type",
                         color_discrete_map={"Linear": MINT, "Tree / ensemble": BLUE}, title="Cross-validation vs test")
        fig.update_traces(textposition="top center", marker_size=10)
        st.plotly_chart(style(fig, 420).update_layout(hovermode="closest"), width="stretch")
    with b:
        st.subheader("Reading the scoreboard")
        st.markdown(f"""
- **Seasonal median is worst**: the calendar alone can't foresee an outbreak year.
- **Naive persistence is tough** (MAE {results.set_index('Model').loc['Naive persistence','MAE']:.1f}) because epidemics have momentum.
- **Linear models ≈ naive**: they can't represent the temperature gate.
- **Boosting wins**: it combines momentum with lagged-climate thresholds.
- **Random Forest overfits** (train MAE 5 vs test 11).
- **Tuning** improved CV slightly but not the test score: the differences are within fold-to-fold noise. We keep the CV choice: **{BEST}**.
""")

# ================================================================= 5. RESULTS
elif page.startswith("5"):
    st.title("Results on unseen years")
    r = results.set_index("Model")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test MAE", f"{r.loc[BEST, 'MAE']:.2f} cases/wk", f"naive {r.loc['Naive persistence', 'MAE']:.2f}", delta_color="off")
    c2.metric("Skill vs naive", f"{r.loc[BEST, 'Skill vs naive']:.0%}")
    c3.metric("R²", f"{r.loc[BEST, 'R2']:.2f}", f"naive {r.loc['Naive persistence', 'R2']:.2f}", delta_color="off")
    c4.metric("RMSE", f"{r.loc[BEST, 'RMSE']:.1f}")

    city = st.radio("City", ["San Juan", "Iquitos"], horizontal=True)
    code = "sj" if city == "San Juan" else "iq"
    p = preds[preds.city == code]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p.forecast_date, y=p.target, name="Actual", line=dict(color=INK, width=2)))
    fig.add_trace(go.Scatter(x=p.forecast_date, y=p.predicted, name=f"Forecast made 4 weeks earlier ({BEST})", line=dict(color=MINT, width=2.5)))
    fig.add_trace(go.Scatter(x=p.forecast_date, y=p.naive, name="Naive: same as 4 weeks earlier", line=dict(color=GREY, dash="dash", width=1.5)))
    fig.add_hline(y=dp.THRESHOLDS[code][1], line_dash="dot", line_color=RED, annotation_text="RED line")
    st.plotly_chart(style(fig, 430).update_layout(title=f"{city}: actual vs 4-week-ahead forecast (test period)"), width="stretch")
    st.info("**Insight:** the naive line is the actual line shifted a month to the right: it always reports the peak late. "
            "The model bends earlier but under-shoots the top of big peaks, so the alert uses a lower cut-off (the dial below).")

    st.subheader("Alert dial: when should the model raise a RED alert?")
    f = st.slider("RED alert when forecast ≥ this share of the RED line", 0.4, 1.0, FACTOR_DEFAULT, 0.05,
                  help=f"{FACTOR_DEFAULT} was chosen on training-year out-of-fold forecasts (lowest value keeping precision ≥ 0.45).")
    red = np.array([dp.THRESHOLDS[c][1] for c in preds.city])
    act = preds.target.values >= red; now = preds.cases_lag0.values >= red; onset = act & ~now
    rows = []
    for nm, flag in [("Naive persistence", now), (f"Model, f = {f:.2f}", preds.predicted.values >= f * red)]:
        rows.append({"Rule": nm, "Outbreak weeks caught": f"{(act & flag).sum()} / {act.sum()}",
                     "Onset weeks caught (city still calm)": f"{(onset & flag).sum()} / {onset.sum()}",
                     "False alarms": int((flag & ~act).sum()),
                     "Recall": round((act & flag).sum() / act.sum(), 2), "Precision": round((act & flag).sum() / max(flag.sum(), 1), 2)})
    st.dataframe(pd.DataFrame(rows).set_index("Rule"), width="stretch")
    st.caption("Lower f → more outbreaks caught early, more false alarms. Moving the dial is a business decision about "
               "the cost of a missed outbreak vs a wasted fogging campaign.")

    a, b = st.columns(2)
    with a:
        bands = ["GREEN", "AMBER", "RED"]
        ab = [band(v, code, 1.0) for v in p.target]; pb = [band(v, code, f) for v in p.predicted]
        cm = pd.crosstab(pd.Categorical(ab, bands), pd.Categorical(pb, bands)).reindex(index=bands, columns=bands, fill_value=0)
        fig = px.imshow(cm.values, x=[f"pred {x}" for x in bands], y=[f"actual {x}" for x in bands], text_auto=True,
                        color_continuous_scale=NAVY_SCALE, title=f"{city}: alert-band confusion matrix")
        st.plotly_chart(style(fig, 380).update_layout(hovermode="closest"), width="stretch")
    with b:
        imp = pd.Series(model.feature_importances_, index=FEATS).sort_values(ascending=False).head(12)[::-1]
        fig = px.bar(x=imp.values, y=imp.index, orientation="h", title="Top 12 drivers of the forecast",
                     labels={"x": "Importance", "y": ""}, color_discrete_sequence=[BLUE])
        st.plotly_chart(style(fig, 380).update_layout(hovermode="closest"), width="stretch")
        share = pd.Series(model.feature_importances_, index=FEATS)
        st.caption(f"Surveillance features carry {share[share.index.str.startswith('cases_')].sum():.0%} of importance; "
                   f"season + lagged climate {1 - share[share.index.str.startswith('cases_')].sum():.0%}. Timely case reporting is the key input.")

    st.subheader("Forecast for the weeks after the data ends (real future)")
    fu = future[["city", "week_start_date", "total_cases"]].copy()
    fu["Forecast for week"] = (fu.week_start_date + pd.Timedelta(weeks=4)).dt.date
    fu["Forecast cases"] = forecast(future[FEATS]).round(0)
    fu["Alert"] = [dp.alert_level(v, c, FACTOR_DEFAULT) for v, c in zip(fu["Forecast cases"], fu.city)]
    fu = fu.rename(columns={"city": "City", "week_start_date": "Data week", "total_cases": "Cases reported"})
    fu["City"] = fu.City.map(CITY_NAME); fu["Data week"] = fu["Data week"].dt.date
    st.dataframe(fu, hide_index=True, width="stretch")

# ================================================================= 6. DEMO
else:
    st.title("Live demo: get a 4-week-ahead forecast")
    st.markdown("Start from a real week in the data, then change this week's surveillance counts and the climate to see how the forecast reacts.")
    c1, c2 = st.columns([1, 2])
    city = c1.selectbox("City", ["San Juan", "Iquitos"])
    code = "sj" if city == "San Juan" else "iq"
    weeks = known[known.city == code].sort_values("week_start_date")
    default_ix = int(weeks.total_cases.values.argmax()) - 6 if code == "sj" else len(weeks) - 1
    wk = c2.select_slider("Start from data week", options=list(weeks.week_start_date.dt.date), value=list(weeks.week_start_date.dt.date)[max(default_ix, 0)])
    base = weeks[weeks.week_start_date.dt.date == wk].iloc[0]

    st.markdown("##### Surveillance: cases reported")
    s = st.columns(4)
    lags = [s[i].number_input(lbl, 0, 1000, int(base[f"cases_lag{i}"]), key=f"l{i}_{code}_{wk}")
            for i, lbl in enumerate(["This week", "1 week ago", "2 weeks ago", "3 weeks ago"])]
    st.markdown("##### Climate (8-week average, the signal the model reads most)")
    spec = {"min_temp_c": ("Min temperature °C", 14.0, 27.0), "avg_temp_c": ("Avg temperature °C", 21.0, 30.0),
            "spec_humidity": ("Specific humidity g/kg", 11.0, 21.0), "rel_humidity": ("Relative humidity %", 60.0, 100.0),
            "stn_rain_mm": ("Station rain mm/wk", 0.0, 200.0), "rain_reanalysis": ("Reanalysis rain kg/m²", 0.0, 250.0),
            "veg_mean": ("Vegetation index", -0.1, 0.6), "temp_range_c": ("Diurnal temp range °C", 1.0, 16.0)}
    cols = st.columns(4); clim = {}
    for i, (k, (lbl, lo, hi)) in enumerate(spec.items()):
        v = float(np.clip(base[f"{k}_roll8"], lo, hi))
        clim[k] = cols[i % 4].slider(lbl, lo, hi, round(v, 2), key=f"{k}_{code}_{wk}")
    f = st.slider("Alert dial (share of the RED line that triggers RED)", 0.4, 1.0, FACTOR_DEFAULT, 0.05)

    def build(lag_vals, climate):
        x = base[FEATS].copy().astype(float)
        x["cases_lag0"], x["cases_lag1"], x["cases_lag2"], x["cases_lag3"] = lag_vals
        x["cases_roll4"] = np.mean(lag_vals); x["cases_trend"] = lag_vals[0] - lag_vals[3]
        for k, v in climate.items():
            shift = v - base[f"{k}_roll8"]     # move the whole recent climate history by the same amount
            x[k] = base[k] + shift
            for L in dp.CLIMATE_LAGS:
                x[f"{k}_lag{L}"] = base[f"{k}_lag{L}"] + shift
            x[f"{k}_roll8"] = v
        return x.to_frame().T

    X = build(lags, clim)
    pred = float(forecast(X)[0])
    target_date = pd.Timestamp(wk) + pd.Timedelta(weeks=4)
    alert = dp.alert_level(pred, code, f)
    seasonal = known[(known.city == code) & (known.target_week == int(base.target_week))].target.median()

    st.markdown("---")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric(f"Forecast for week of {target_date.date()}", f"{pred:.0f} cases")
    r2.metric("Naive (same as this week)", f"{lags[0]} cases")
    r3.metric("Seasonal normal for that week", f"{seasonal:.0f} cases")
    if pd.notna(base.target):
        r4.metric("What actually happened", f"{base.target:.0f} cases", help="Only shown because this is a historical week with known outcome.")
    b = alert.split(":")[0]
    action = {"GREEN": "Routine surveillance. No surge preparation needed.",
              "AMBER": "Pre-book surge nurses, check platelet stock, start larvae clean-up drives in hotspots.",
              "RED": "Open surge beds, launch fogging campaign, issue public advisory. Treat the number as a lower bound."}[b]
    st.markdown(f"<div style='padding:16px 18px;border-radius:14px;border-left:10px solid {BAND_COL[b]};background:#ffffff;"
                f"box-shadow:0 2px 10px rgba(17,24,66,0.07);font-size:16px'>"
                f"<b style='font-size:1.25em;color:{BAND_COL[b]}'>{alert}</b><br>{action}</div>", unsafe_allow_html=True)

    st.markdown("##### What-if: how the forecast changes with the 8-week minimum temperature")
    grid = np.linspace(spec["min_temp_c"][1], spec["min_temp_c"][2], 27)
    ys = [float(forecast(build(lags, {**clim, "min_temp_c": t}))[0]) for t in grid]
    fig = go.Figure(go.Scatter(x=grid, y=ys, line=dict(color=CITY_COL[city], width=2.5), name="forecast"))
    fig.add_vline(x=clim["min_temp_c"], line_dash="dot", annotation_text="your input")
    fig.add_hline(y=f * dp.THRESHOLDS[code][1], line_dash="dot", line_color=RED, annotation_text="RED trigger")
    st.plotly_chart(style(fig, 320).update_layout(xaxis_title="8-week avg min temperature °C", yaxis_title="Forecast cases",
                                                  hovermode="closest"), width="stretch")
    st.caption("Other inputs held fixed. The model is a gradient-boosted tree, so the response comes in steps (thresholds), as the EDA suggested.")
