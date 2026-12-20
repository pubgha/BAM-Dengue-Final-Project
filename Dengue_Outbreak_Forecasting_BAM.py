#!/usr/bin/env python
# coding: utf-8

# # Dengue Outbreak Early-Warning System
# ## Forecasting weekly dengue cases 4 weeks ahead for hospital and vector-control planning
# 
# **BAM Project: Predictive Analytics** | Domain: **Operations (public-health and hospital operations)**
# 
# Student: `________________`  Roll No.: `________`  Section: `__`
# 
# | Step | What it means | Where in this notebook |
# |---|---|---|
# | **1. Case** | The business problem and the decision it supports | Section 1 |
# | **2. Concept** | Supervised or unsupervised; target and predictors | Sections 2 and 3 |
# | **3. Code** | Cleaning, EDA, preprocessing, feature engineering, models | Sections 4 to 10 |
# | **4. Clash** | Model accuracy against a naive rule, lead time against accuracy | Sections 9 to 12 |
# | **5. Call** | What the health department should do with the forecast | Sections 13 and 14 |
# 
# Run all cells top to bottom (**Kernel > Restart & Run All**). Files needed in the same folder: `dengue_features_train.csv`, `dengue_labels_train.csv`, `dengue_pipeline.py`.

# ## 1. Business problem identification
# 
# **Context.** Dengue is a mosquito-borne disease. Cases move in seasonal waves that become outbreaks in some years. In an outbreak year, San Juan (Puerto Rico) saw **461 cases in a single week**, against a typical (median) week of 19.
# 
# **Who has the problem.** The city health department and its hospitals. Each week they decide:
# 1. **Hospital capacity:** how many beds, nurses and blood-platelet units to keep ready.
# 2. **Vector control:** where and when to send fogging crews and run larvae clean-up drives. These work only **before** the peak.
# 3. **Public communication:** when to issue an alert.
# 
# **Why this needs prediction, not reporting.** Surveillance data says what happened *last week*. Every action above needs **2 to 6 weeks** to set up. A department that reacts to this week's count is always one wave late.
# 
# **The predictive question.**
# > Using climate data and surveillance counts available today, **how many dengue cases will each city report 4 weeks from now?**
# 
# **How the answer is used.** The forecast feeds an alert band for each city: GREEN (normal), AMBER (above the city's 75th percentile) or RED (above its 90th percentile, outbreak). Each band triggers a staffing and vector-control playbook.
# 
# **What a mistake costs.**
# - **Under-forecast (missed outbreak):** beds run out, patients are turned away, deaths. The most costly error.
# - **Over-forecast (false alarm):** idle staff and wasted insecticide. Costly, but recoverable.
# 
# So besides average error we track **how many real outbreak weeks the model flags in advance** (recall on outbreak weeks).
# 
# **Data.** DengAI (DrivenData / NOAA / CDC): weekly data for **San Juan (1990 to 2008)** and **Iquitos, Peru (2000 to 2010)**. 1,456 city-weeks with 20 climate measures (satellite vegetation index, rainfall, temperature, humidity) and the reported dengue case count.

# ## 2. Is this supervised or unsupervised learning?
# 
# **Supervised learning, specifically a regression problem.**
# 
# | Test | This project | Conclusion |
# |---|---|---|
# | Is there a known outcome for past examples? | Yes. Every historical week has a recorded `total_cases`. | Labelled data, so **supervised** |
# | Do we want to predict that outcome for new cases? | Yes. Cases 4 weeks ahead for a week not yet seen. | Learning a mapping X → y, so **supervised** |
# | What type is the outcome? | A count: 0, 1, 2, … 461. Continuous-like and ordered. | **Regression** (not classification) |
# | Are we looking for hidden groups with no answer key? | No. | Not **unsupervised** |
# 
# **Why not unsupervised?** Clustering (K-Means) or PCA would group weeks with similar weather, but they never learn *how many cases* follow. No error is measured against a real answer, so the health department could not judge whether to trust it. Unsupervised methods have only a supporting role here, for example to reduce the many correlated temperature columns; they cannot produce the forecast.
# 
# **Why regression and not classification?** We could predict only "outbreak: yes/no". But a hospital needs the *size* (40 vs 400 cases means different staffing). We predict the number, then *derive* the alert class from it. One model answers both questions.
# 
# **A special feature: it is a time-series regression.** Rows are ordered in time, so (a) we cannot shuffle when splitting train and test, and (b) past values of the target are legitimate predictors because they are known on the day of forecasting.

# ## 3. Target variable and predictor variables
# 
# **Target (y):** `target` = `total_cases` reported in week **t + 4**, for the same city.
# 
# **Predictors (X), all known at week t:**
# 
# | Group | Variables | Why it should matter |
# |---|---|---|
# | City | `city_sj` (1 = San Juan, 0 = Iquitos) | The two cities have very different scale and seasonality |
# | Season | `tw_sin`, `tw_cos` (cyclical week of the target week) | Dengue peaks at a fixed time of year |
# | Temperature | avg / min temperature, diurnal range | Warmth speeds mosquito breeding and virus incubation |
# | Humidity | specific and relative humidity | Mosquitoes survive longer in humid air |
# | Rainfall | station and reanalysis rainfall | Standing water = breeding sites |
# | Vegetation | `veg_mean` (satellite NDVI) | Proxy for moisture and shade around the city |
# | Lagged climate | each driver 2, 4 and 8 weeks back, and its 8-week average | The egg → mosquito → bite → symptoms cycle takes weeks |
# | Surveillance | cases this week and 1 to 3 weeks back, 4-week average, trend | An epidemic grows from its current size |
# 
# The raw file has 20 climate columns. After cleaning and feature engineering the model uses **49 predictors**.

# ## 4. Set up and load the data

# In[1]:


get_ipython().run_line_magic('pip', 'install -q xgboost statsmodels')

import warnings; warnings.filterwarnings("ignore")
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, confusion_matrix
from xgboost import XGBRegressor
from sklearn.base import clone
from statsmodels.stats.outliers_influence import variance_inflation_factor

import dengue_pipeline as dp   # our shared cleaning + feature code (also used by the Streamlit app)

pd.set_option("display.max_columns", 40); pd.set_option("display.precision", 3)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
                     "axes.grid": True, "grid.alpha": 0.25})
CITY_COL = {"sj": "#257de0", "iq": "#f47230"}
CITY_NAME = {"sj": "San Juan", "iq": "Iquitos"}
print("Tools ready.")


# In[2]:


features = pd.read_csv("dengue_features_train.csv")
labels = pd.read_csv("dengue_labels_train.csv")
print("Features:", features.shape, "  Labels:", labels.shape)
raw = features.merge(labels, on=["city", "year", "weekofyear"], how="inner")
print("Merged:", raw.shape)
raw.head()


# In[3]:


raw.tail()


# In[4]:


raw.info()


# ## 5. Data cleaning
# 
# Checks: (1) missing values, (2) duplicate rows, (3) duplicate columns, (4) wrong units, (5) wrong types, (6) odd values.

# In[5]:


miss = raw.isna().sum()
miss = pd.DataFrame({"missing": miss, "% missing": (miss / len(raw) * 100).round(1)})
miss[miss.missing > 0].sort_values("missing", ascending=False)


# In[6]:


fig, ax = plt.subplots(figsize=(11, 3.2))
sns.heatmap(raw.isna().T, cbar=False, cmap=["#f2f2f2", "#257de0"], ax=ax)
ax.set_title("Missing values by row (blue = missing)", fontweight="bold"); ax.set_xlabel("Row (sorted by city, then time)")
plt.tight_layout(); plt.show()
print("Missing by city (%):"); print((raw.groupby("city").apply(lambda g: g.isna().mean()*100)).T.round(1).query("sj > 0 or iq > 0"))


# **Insight.** Missing values are few (under 4% for all but one column) and come in short runs of consecutive weeks. The exception is `ndvi_ne` (vegetation, north-east), 13% missing, almost all in San Juan, where the satellite pixel often falls over the sea.
# 
# **Treatment.** We **forward-fill within each city**: a missing week takes the last known week's value. Weather changes slowly, so last week is the best guess. Filling with the overall mean would mix San Juan with Iquitos and break the time pattern. Dropping rows would leave gaps in the weekly sequence that the lag features depend on.

# In[7]:


print("Duplicate city-week rows:", raw.duplicated(["city", "year", "weekofyear"]).sum())
print("Fully duplicate rows:    ", raw.duplicated().sum())
same = (raw["precipitation_amt_mm"] - raw["reanalysis_sat_precip_amt_mm"]).abs().max()
print("Max difference between precipitation_amt_mm and reanalysis_sat_precip_amt_mm:", same)
print("Weeks numbered 53:", (raw.weekofyear == 53).sum())
print("Negative case counts:", (raw.total_cases < 0).sum())


# **Insight.** No duplicate weeks. But two rainfall columns are **identical** (difference 0), so one is dropped: it adds no information and doubles the collinearity. A few years have a week 53; we fold it into week 52 so seasonality stays on a 52-week cycle. Reanalysis temperatures are in **Kelvin** while station ones are in **Celsius**, so we convert all to Celsius.
# 
# All of this is in `dp.clean()` in `dengue_pipeline.py`, so the Streamlit app cleans data exactly the same way.

# In[8]:


df = dp.clean(raw)
print("After cleaning:", df.shape, "| missing values left:", int(df.isna().sum().sum()))
df.head()


# ## 6. Non-graphical EDA

# In[9]:


df.describe().T


# In[10]:


summary = df.groupby("city")["total_cases"].agg(weeks="size", mean="mean", median="median", std="std",
                                                 min="min", max="max", skew="skew")
summary["start"] = df.groupby("city")["week_start_date"].min().dt.date
summary["end"] = df.groupby("city")["week_start_date"].max().dt.date
summary


# **Insight.**
# - San Juan is the bigger problem: **about 4.5x more cases per week** on average, and a worst week of 461 against 116 for Iquitos.
# - In both cities the **mean is well above the median** and skew is high (above 3). Most weeks are quiet; a few outbreak weeks are huge. This tells us to (a) judge models by MAE, which outliers do not dominate, and (b) consider a log transform of the target.
# - The cities do not overlap fully in time (San Juan 1990 to 2008, Iquitos 2000 to 2010), so each city is split by its own timeline.

# In[11]:


df["alert_band"] = [dp.alert_level(c, city).split(":")[0] for c, city in zip(df.total_cases, df.city)]
print("Alert thresholds (75th, 90th percentile of weekly cases):", dp.THRESHOLDS)
pd.crosstab(df.city, df.alert_band, normalize="index").round(3) * 100


# In[12]:


yearly = df.groupby(["city", "year"])["total_cases"].sum().unstack(0)
print("Worst 4 years by total cases:", {CITY_NAME[c]: yearly[c].dropna().sort_values(ascending=False).head(4).index.tolist() for c in ["sj", "iq"]})
yearly.rename(columns=CITY_NAME).T


# In[13]:


df["month"] = df.week_start_date.dt.month
pd.crosstab(df.month, df.city, values=df.total_cases, aggfunc="mean").round(1).rename(columns=CITY_NAME)


# **Insight.** The season differs by city.
# - **San Juan** peaks in **August to November** (October is the worst month, about 7x April), the hot, wet end of the Caribbean summer, and is quietest in March to May.
# - **Iquitos** (Peruvian Amazon) peaks in **December to February** and is quietest in June to August.
# 
# So the week of the year must be modelled **per city**. A single seasonal rule for both cities would be wrong.
# 
# Some years are far worse than others (San Juan 1994 with 6,533 cases against 492 in 2000; Iquitos 2008). Seasonality alone cannot predict those, which is why the climate and surveillance features matter.

# In[14]:


num = df.select_dtypes("number").drop(columns=["year", "month"])
corr_city = pd.DataFrame({CITY_NAME[c]: df[df.city == c][num.columns].corr()["total_cases"] for c in ["sj", "iq"]})
corr_city.drop("total_cases").sort_values("San Juan")


# **Insight.** No single same-week climate variable has a strong correlation with cases (all below 0.25 in absolute value; the week of the year is the strongest in San Juan at 0.29). Temperature and humidity are mildly positive; diurnal temperature range is negative: steadier, muggier weather means more cases. Weak same-week correlations are expected, because weather acts on cases **with a delay** of several weeks. The graphical EDA tests this directly.

# ## 7. Graphical EDA

# In[15]:


fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=False)
for ax, c in zip(axes, ["sj", "iq"]):
    s = df[df.city == c]
    ax.plot(s.week_start_date, s.total_cases, color=CITY_COL[c], lw=1.2)
    ax.axhline(dp.THRESHOLDS[c][1], color="#666", ls="--", lw=1)
    ax.text(s.week_start_date.iloc[5], dp.THRESHOLDS[c][1] * 1.08, "outbreak line (90th pct)", color="#666", fontsize=9)
    ax.set_title(f"{CITY_NAME[c]}: weekly dengue cases", fontweight="bold", loc="left"); ax.set_ylabel("Cases")
plt.tight_layout(); plt.show()


# **Insight.** Cases come in **waves** that build over several weeks, then fade, not as random spikes. A wave that builds gradually is predictable a few weeks ahead from its own momentum. San Juan's 1994 and 1998 outbreaks dwarf everything else, so the model must cope with rare extremes.

# In[16]:


fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for c in ["sj", "iq"]:
    axes[0].hist(df[df.city == c].total_cases, bins=40, alpha=0.75, color=CITY_COL[c], label=CITY_NAME[c])
axes[0].set_title("Distribution of weekly cases", fontweight="bold"); axes[0].set_xlabel("Cases"); axes[0].legend()
for c in ["sj", "iq"]:
    axes[1].hist(np.log1p(df[df.city == c].total_cases), bins=30, alpha=0.75, color=CITY_COL[c], label=CITY_NAME[c])
axes[1].set_title("After log(1 + cases)", fontweight="bold"); axes[1].set_xlabel("log(1 + cases)")
sns.boxplot(data=df, x="city", y="total_cases", palette=CITY_COL, ax=axes[2])
axes[2].set_xticklabels([CITY_NAME[t.get_text()] for t in axes[2].get_xticklabels()])
axes[2].set_title("Boxplot: outlier weeks", fontweight="bold"); axes[2].set_xlabel("")
plt.tight_layout(); plt.show()


# **Insight.** The raw distribution is strongly right-skewed with a long outbreak tail; the boxplot flags many outlier weeks. These are **real outbreaks, not data errors**, so we keep them, since predicting them is the whole point. The log transform makes the distribution far more symmetric, so tree models will be trained on `log(1 + cases)` and their predictions converted back.

# In[17]:


fig, ax = plt.subplots(figsize=(11, 3.8))
for c in ["sj", "iq"]:
    w = df[df.city == c].groupby("weekofyear").total_cases
    ax.plot(w.median().index, w.median(), color=CITY_COL[c], lw=2, label=f"{CITY_NAME[c]} median")
    ax.fill_between(w.median().index, w.quantile(.25), w.quantile(.75), color=CITY_COL[c], alpha=0.15)
ax.set_title("Seasonality: median cases by week of year (band = middle 50% of years)", fontweight="bold")
ax.set_xlabel("Week of year"); ax.set_ylabel("Cases"); ax.legend()
plt.tight_layout(); plt.show()


# **Insight.** A clear and **different** seasonal cycle in each city, confirming the monthly table. We encode the week as `sin`/`cos` so that week 52 sits next to week 1 (a plain 1 to 52 number would put them furthest apart).

# In[18]:


drivers = ["avg_temp_c", "min_temp_c", "spec_humidity", "rel_humidity", "stn_rain_mm", "veg_mean", "temp_range_c"]
lags = range(0, 13)
fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, c in zip(axes, ["sj", "iq"]):
    s = df[df.city == c].sort_values("week_start_date")
    for v in drivers:
        ax.plot(list(lags), [s.total_cases.corr(s[v].shift(L)) for L in lags], marker="o", ms=3, lw=1.5, label=v)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_title(f"{CITY_NAME[c]}: correlation of cases with climate L weeks earlier", fontweight="bold", loc="left", fontsize=10)
    ax.set_xlabel("Lag L (weeks)")
axes[0].set_ylabel("Correlation with cases"); axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
plt.tight_layout(); plt.show()


# **Insight: the most important EDA chart.** In San Juan, the correlation of cases with temperature and specific humidity **rises as we look further back** and peaks about **8 weeks earlier** (around 0.30, against about 0.19 for the same week). That matches the biology: warmth and humidity breed mosquitoes, the virus incubates in the mosquito, then in the human, then the case is reported. Cases follow the weather of about **two months ago**. In Iquitos the climate signal is weaker and does not build with the lag, so expect climate to help less there. So we build lagged climate features (2, 4 and 8 weeks) plus 8-week rolling averages. It also means that a forecast 4 weeks ahead already "knows" much of the climate that will drive it.

# In[19]:


s = df[df.city == "sj"].sort_values("week_start_date")
acf = pd.DataFrame({CITY_NAME[c]: [df[df.city == c].sort_values("week_start_date").total_cases.autocorr(L) for L in range(1, 13)]
                    for c in ["sj", "iq"]}, index=range(1, 13))
ax = acf.plot(kind="bar", color=[CITY_COL["sj"], CITY_COL["iq"]], figsize=(10, 3.5), width=0.75)
ax.set_title("Autocorrelation: cases vs cases L weeks earlier", fontweight="bold"); ax.set_xlabel("Lag L (weeks)"); ax.set_ylabel("Correlation")
plt.tight_layout(); plt.show(); print(acf.round(2).T)


# **Insight.** This week's cases are strongly correlated with the cases of 1 to 4 weeks earlier (0.96 falling to 0.81 in San Juan, 0.75 to 0.49 in Iquitos). Momentum is the single most powerful signal. It also warns us: a "model" that just repeats this week's number will look good. Every model must beat that naive rule to be worth anything (Section 9).

# In[20]:


fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for c in ["sj", "iq"]:
    s = df[df.city == c].sort_values("week_start_date")
    lagged = s.min_temp_c.rolling(8).mean().shift(4)
    axes[0].scatter(lagged, s.total_cases, s=8, alpha=0.5, color=CITY_COL[c], label=CITY_NAME[c])
    axes[1].scatter(s.spec_humidity.rolling(8).mean().shift(4), s.total_cases, s=8, alpha=0.5, color=CITY_COL[c])
    axes[2].scatter(s.stn_rain_mm.rolling(8).mean().shift(4), s.total_cases, s=8, alpha=0.5, color=CITY_COL[c])
axes[0].set_xlabel("Min temp °C (8-wk avg, 4 wks earlier)"); axes[1].set_xlabel("Specific humidity g/kg (8-wk avg, 4 wks earlier)")
axes[2].set_xlabel("Station rain mm (8-wk avg, 4 wks earlier)")
for a in axes: a.set_ylabel("Cases")
axes[0].legend(); fig.suptitle("Lagged climate vs cases", fontweight="bold"); plt.tight_layout(); plt.show()


# In[21]:


s = df[df.city == "sj"].sort_values("week_start_date")
mt = s.min_temp_c.rolling(8).mean().shift(4); outbreak = s.total_cases > dp.THRESHOLDS["sj"][1]
for t in [23.0, 23.5, 24.0]:
    print(f"8-wk min temp (4 wks earlier) <= {t} C: outbreak share {outbreak[mt <= t].mean():.1%} | above: {outbreak[mt > t].mean():.1%}")


# **Insight.** In San Juan, **no outbreak week ever followed an 8-week average minimum temperature at or below 23.5 °C** (measured 4 weeks earlier). Above it, about 1 week in 7 was an outbreak week. This is a **threshold** effect (a "gate"), not a straight line: warmth is necessary but not sufficient. Rainfall alone shows no clear pattern. Thresholds and interactions are exactly what tree models (Random Forest, Gradient Boosting) capture and linear models miss.

# In[22]:


clim = ["veg_mean", "rain_sat_mm", "rain_reanalysis", "stn_rain_mm", "air_temp_c", "avg_temp_c", "dew_point_c", "max_temp_c",
        "min_temp_c", "rel_humidity", "spec_humidity", "temp_range_c", "stn_avg_temp_c", "stn_max_temp_c", "stn_min_temp_c", "stn_temp_range_c", "total_cases"]
fig, ax = plt.subplots(figsize=(11, 8.5))
sns.heatmap(df[clim].corr(), cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".1f", annot_kws={"size": 7}, ax=ax)
ax.set_title("Correlation heatmap of climate variables", fontweight="bold"); plt.tight_layout(); plt.show()


# In[23]:


X_vif = df[clim[:-1]]
vif = pd.DataFrame({"feature": X_vif.columns,
                    "VIF": [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]}).sort_values("VIF", ascending=False)
vif.round(1)


# **Insight: multicollinearity.** Temperature, dew point and specific humidity correlate above 0.9 with each other, and their VIFs run into the hundreds (dew point 531) (a VIF above 10 already signals a problem). Consequences:
# 1. A plain linear regression will have **unstable coefficients** that cannot be read one by one.
# 2. We keep **one representative per family** as a base driver (`avg_temp_c`, `min_temp_c`, `spec_humidity`, `rel_humidity`, `stn_rain_mm`, `rain_reanalysis`, `veg_mean`, `temp_range_c`) and build lags from those.
# 3. We include **Ridge and Lasso**, which are designed for correlated predictors, and tree models, which are not hurt by collinearity.

# In[24]:


fig, ax = plt.subplots(figsize=(12, 3.8))
sns.boxplot(data=df[df.city == "sj"], x="year", y="total_cases", color="#257de0", ax=ax, fliersize=2)
ax.set_title("San Juan: weekly cases by year", fontweight="bold"); plt.xticks(rotation=45); plt.tight_layout(); plt.show()


# **Insight.** Outbreak years (1991, 1994, 1998, 2005, 2007) recur every 3 to 7 years, probably as new virus serotypes arrive and immunity fades. Climate alone cannot explain this, which is why recent surveillance counts are a necessary predictor. It also shows that the **test period (the final years) contains a real outbreak (2007)**, so the evaluation is demanding.
# 
# ### EDA summary for the business
# 1. Dengue comes in seasonal waves, with occasional outbreak years 5 to 10 times worse.
# 2. Climate drives cases with a **6 to 10 week delay**, so we can see outbreaks coming.
# 3. Momentum is strong: current cases predict near-term cases, so any model must beat "same as now".
# 4. The effect of climate is a threshold (warm gate): we expect boosted trees to beat linear models.
# 5. Climate variables are heavily collinear: use regularisation or trees.

# ## 8. Data preprocessing, standardization and feature engineering
# 
# | Step | What | Why |
# |---|---|---|
# | Target shift | `target` = cases at t + 4 | Gives 4 weeks of lead time to act |
# | Cyclical season | `sin`/`cos` of the target week | Week 52 next to week 1 |
# | City encoding | `city_sj` binary (one-hot, first dropped) | Only 2 cities, so one column |
# | Lagged climate | drivers at t-2, t-4, t-8 | Biological delay seen in the EDA |
# | Rolling climate | 8-week average of each driver | Smooths noisy weekly weather; best lag signal |
# | Surveillance lags | cases at t, t-1, t-2, t-3; 4-week average; trend (t minus t-3) | Momentum and direction of the wave |
# | Rows dropped | first 8 weeks per city (lags undefined) and last 4 (target unknown) | No invented values |
# | Standardization | `StandardScaler` inside the pipeline (linear models only) | Ridge/Lasso penalties need features on one scale; fitted on training data only |
# | Log target | `log(1 + target)` for tree models | Reduces the pull of outbreak outliers |
# 
# **No leakage:** every feature uses information available on the day of the forecast (week t). The scaler is fitted inside each training fold.

# In[25]:


full = dp.add_features(df)
known, future = dp.split_known_future(full)
FEATURES = dp.feature_columns()
print(f"Rows with features: {len(full)} | modelling rows: {len(known)} | real-future rows (target not yet known): {len(future)}")
print(f"Number of predictors: {len(FEATURES)}")
known[["city", "week_start_date", "total_cases", "cases_lag1", "cases_trend", "min_temp_c_roll8", "tw_sin", "target"]].head(8)


# ### Train / test split: chronological, not random
# 
# With a random split, the model would train on weeks from 2007 and be tested on 2006: it would **see the future**, and its score would be falsely high. We split **by time**, separately for each city: the first 75% of weeks are training data, the **last 25% is the unseen test set**, locked away until the final evaluation.
# 
# For tuning we use `TimeSeriesSplit` (5 folds), where each fold trains only on the past and validates on the next block.

# In[26]:


train, test = dp.time_split(known, test_share=0.25)
train = train.sort_values("week_start_date").reset_index(drop=True)   # time order for TimeSeriesSplit
for name, part in [("Train", train), ("Test (unseen)", test)]:
    print(f"{name:14s}", part.groupby("city").week_start_date.agg(["min", "max", "size"]).assign(
        min=lambda x: x["min"].dt.date, max=lambda x: x["max"].dt.date).to_dict("index"))
X_train, y_train = train[FEATURES], train["target"]
X_test, y_test = test[FEATURES], test["target"]


# In[27]:


sc = StandardScaler().fit(X_train)
demo = pd.DataFrame(sc.transform(X_train), columns=FEATURES)[["min_temp_c", "spec_humidity", "stn_rain_mm", "cases_lag0"]]
print("Before scaling (mean, std):"); print(X_train[demo.columns].agg(["mean", "std"]).round(2))
print("\nAfter StandardScaler (mean, std):"); print(demo.agg(["mean", "std"]).round(2))


# ## 9. Performance metrics we will use
# 
# | Metric | Formula (idea) | Why we use it | Read it as |
# |---|---|---|---|
# | **MAE** (primary) | average of \|actual − forecast\| | In cases, easy for a hospital manager; not dominated by one outbreak week; the DengAI benchmark metric | "On average the forecast is off by X cases a week" |
# | **RMSE** | √(average of squared error) | Punishes big misses more, and big misses are the dangerous ones in an outbreak | Compare with MAE: a large gap means some big misses |
# | **R²** | 1 − SSE/SST | Share of week-to-week variation explained | 1 = perfect, 0 = no better than the average |
# | **Skill vs naive** | 1 − MAE_model / MAE_naive | Does the model beat "4 weeks from now = today"? If not, it adds no value | Above 0% = adds value |
# | **Outbreak recall** | flagged outbreak weeks / all real outbreak weeks | The cost of a missed outbreak is highest | Share of RED weeks warned 4 weeks ahead |
# | **Alert precision** | real outbreak weeks / weeks flagged RED | False alarms waste crews | Share of RED alerts that were real |
# 
# **Why not accuracy or MAPE?** Accuracy is for classification. MAPE divides by actual cases, which are often 0 to 2 in Iquitos, so it explodes and becomes meaningless.
# 
# ### Two baselines every model must beat
# 1. **Seasonal median:** the median for that city and week of year in the training years.
# 2. **Naive persistence:** cases in 4 weeks = cases this week.

# In[28]:


def evaluate(name, y_true, pred, frame):
    pred = np.clip(pred, 0, None)
    out = {"Model": name, "MAE": mean_absolute_error(y_true, pred),
           "RMSE": np.sqrt(mean_squared_error(y_true, pred)), "R2": r2_score(y_true, pred)}
    for c in ["sj", "iq"]:
        m = (frame.city == c).values
        out[f"MAE {CITY_NAME[c]}"] = mean_absolute_error(y_true[m], pred[m])
    # outbreak warning: actual RED weeks vs forecast RED
    actual_red = np.array([dp.alert_level(a, c).startswith("RED") for a, c in zip(y_true, frame.city)])
    pred_red = np.array([dp.alert_level(p, c).startswith("RED") for p, c in zip(pred, frame.city)])
    out["Outbreak recall"] = (actual_red & pred_red).sum() / max(actual_red.sum(), 1)
    out["Alert precision"] = (actual_red & pred_red).sum() / max(pred_red.sum(), 1)
    return out

results, preds = [], {}
seasonal = train.groupby(["city", "target_week"]).target.median()
preds["Seasonal median"] = np.array([seasonal.get((c, w), train.target.median()) for c, w in zip(test.city, test.target_week)])
preds["Naive persistence"] = test.cases_lag0.values
for n in preds: results.append(evaluate(n, y_test.values, preds[n], test))
pd.DataFrame(results).set_index("Model").round(3)


# ## 10. Develop and compare multivariate predictive models
# 
# Seven models, from simple to complex, all trained on the same 49 predictors and the same training weeks:
# 
# | Model | Type | Why try it |
# |---|---|---|
# | Linear Regression | Linear | Simplest multivariate benchmark, interpretable |
# | Ridge | Linear + L2 penalty | Handles the multicollinearity found in the VIF check |
# | Lasso | Linear + L1 penalty | Also drops useless lags (feature selection) |
# | Decision Tree | Tree | Captures the temperature/humidity threshold; readable |
# | Random Forest | Bagging ensemble | Many trees averaged, so less overfitting |
# | Gradient Boosting | Boosting ensemble | Trees in sequence, each fixing the last one's errors |
# | XGBoost | Regularised boosting | Faster, with built-in regularisation |
# 
# Step 1: fit each with sensible default settings. Step 2: tune the strongest with time-series cross-validation.

# In[29]:


LOG_MODELS = {"Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost"}
models = {
    "Linear Regression": Pipeline([("scale", StandardScaler()), ("m", LinearRegression())]),
    "Ridge":             Pipeline([("scale", StandardScaler()), ("m", Ridge(alpha=10))]),
    "Lasso":             Pipeline([("scale", StandardScaler()), ("m", Lasso(alpha=1, max_iter=20000))]),
    "Decision Tree":     DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=42),
    "Random Forest":     RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "XGBoost":           XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8, random_state=42),
}
tscv = TimeSeriesSplit(n_splits=5)
cv_mae = {}

def cv_score(est, use_log):
    # Average MAE (in cases) over 5 time-ordered folds of the TRAINING data only
    errs = []
    for a, b in tscv.split(X_train):
        yt = np.log1p(y_train.iloc[a]) if use_log else y_train.iloc[a]
        e = clone(est).fit(X_train.iloc[a], yt)
        p = e.predict(X_train.iloc[b]); p = np.expm1(p) if use_log else p
        errs.append(mean_absolute_error(y_train.iloc[b], np.clip(p, 0, None)))
    return np.mean(errs)

fitted = {}
for name, m in models.items():
    y_fit = np.log1p(y_train) if name in LOG_MODELS else y_train
    cv_mae[name] = cv_score(m, name in LOG_MODELS)
    m.fit(X_train, y_fit)
    p = m.predict(X_test); p = np.expm1(p) if name in LOG_MODELS else p
    preds[name] = np.clip(p, 0, None); fitted[name] = m
    results.append(evaluate(name, y_test.values, preds[name], test))
base_table = pd.DataFrame(results).set_index("Model")
naive_mae = base_table.loc["Naive persistence", "MAE"]
base_table["Skill vs naive"] = 1 - base_table["MAE"] / naive_mae
base_table["CV MAE (train)"] = pd.Series(cv_mae)
base_table.round(3).sort_values("MAE")


# **Reading the scoreboard (default settings).**
# - The **seasonal median is the worst** (MAE 14.3): the calendar alone cannot forecast an outbreak year.
# - **Naive persistence** is a tough benchmark (MAE 10.5) because of the strong momentum seen in the EDA.
# - **Linear models roughly tie the naive rule** (Lasso 3% better, Ridge equal, plain OLS worse). They cannot model the temperature gate.
# - **Boosting models beat the naive rule**: Gradient Boosting by 16%, XGBoost by 13%. They combine momentum with the lagged-climate thresholds.
# - The single **Decision Tree** and the **Random Forest** lose to the naive rule. The overfitting table below shows why.
# - **Watch the outbreak recall column:** boosting catches *fewer* outbreak weeks (36 to 38%) than the naive rule (57%). Its average error is lower, but it under-forecasts peaks. Section 11 deals with this.
# 
# `CV MAE (train)` is the score from 5 time-ordered folds inside the training years. It is higher than the test MAE because the early folds train on only a few years. **We choose the final model by this column, not by the test column**: picking whichever model is luckiest on the test years would flatter the score we report.

# In[30]:


# Overfitting check: training vs test MAE
rows = []
for name, m in fitted.items():
    ptr = m.predict(X_train); ptr = np.expm1(ptr) if name in LOG_MODELS else ptr
    rows.append({"Model": name, "Train MAE": mean_absolute_error(y_train, np.clip(ptr, 0, None)),
                 "Test MAE": base_table.loc[name, "MAE"]})
gap = pd.DataFrame(rows).set_index("Model"); gap["Gap"] = gap["Test MAE"] - gap["Train MAE"]; gap.round(2)


# **Insight.** The linear models have *no* gap (they underfit: too simple for the threshold effect). The Random Forest has the largest gap: 5 cases on training data, 11 on unseen years, so it memorises the training outbreaks. Gradient Boosting has the best balance, a small gap and the lowest test error.

# ### Improve the models: hyperparameter tuning with time-series cross-validation
# 
# `GridSearchCV` with `TimeSeriesSplit(5)`, scored by MAE, on **training data only**. The test set stays locked.

# In[31]:


search_space = {
    "Lasso (tuned)": (Pipeline([("scale", StandardScaler()), ("m", Lasso(max_iter=20000))]),
                      {"m__alpha": [0.1, 0.3, 1, 2, 5]}, False),
    "Random Forest (tuned)": (RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
                              {"max_depth": [6, None], "min_samples_leaf": [3, 8], "max_features": [0.3, 0.6]}, True),
    "Gradient Boosting (tuned)": (GradientBoostingRegressor(random_state=42, subsample=0.8),
                                  {"n_estimators": [150, 300], "learning_rate": [0.03, 0.06], "max_depth": [2, 3]}, True),
    "XGBoost (tuned)": (XGBRegressor(subsample=0.8, colsample_bytree=0.8, random_state=42),
                        {"n_estimators": [200, 400], "learning_rate": [0.03, 0.06], "max_depth": [2, 3, 4]}, True),
}
best_params = {}
for name, (est, grid, use_log) in search_space.items():
    gs = GridSearchCV(est, grid, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1)
    gs.fit(X_train, np.log1p(y_train) if use_log else y_train)
    p = gs.predict(X_test); p = np.expm1(p) if use_log else p
    preds[name] = np.clip(p, 0, None); fitted[name] = gs.best_estimator_
    best_params[name] = gs.best_params_; cv_mae[name] = cv_score(gs.best_estimator_, use_log)   # in cases, comparable
    results.append(evaluate(name, y_test.values, preds[name], test))
    print(f"{name:27s} best {gs.best_params_}")


# In[32]:


table = pd.DataFrame(results).drop_duplicates("Model", keep="last").set_index("Model")
table["Skill vs naive"] = 1 - table["MAE"] / naive_mae
table["CV MAE (train)"] = pd.Series(cv_mae)
table = table.sort_values("CV MAE (train)", na_position="last")
table.round(3)


# In[33]:


fig, ax = plt.subplots(figsize=(10, 5))
t = table.sort_values("MAE", ascending=False)
colors = ["#257de0" if m == t["MAE"].idxmin() else ("#9c9c9c" if m in ["Naive persistence", "Seasonal median"] else "#a9c9f0") for m in t.index]
ax.barh(t.index, t["MAE"], color=colors)
ax.axvline(naive_mae, color="#666", ls="--", lw=1); ax.text(naive_mae + 0.1, 0.2, "naive rule", color="#666")
for i, v in enumerate(t["MAE"]): ax.text(v + 0.1, i, f"{v:.2f}", va="center", fontsize=9)
ax.set_xlabel("Test MAE (cases per week, lower is better)"); ax.set_title("Model comparison on unseen test weeks", fontweight="bold")
plt.tight_layout(); plt.show()


# In[34]:


BEST = table["CV MAE (train)"].idxmin()          # chosen on training folds only
best_model = fitted[BEST]
print("Best model (lowest cross-validated MAE):", BEST)
print(table.loc[BEST, ["MAE", "RMSE", "R2", "Skill vs naive", "Outbreak recall", "Alert precision"]].round(3))


# **Insight: tuning did not help on the test years.** The tuned boosting models score slightly *better* in cross-validation but slightly *worse* on the test years than the defaults. The difference (about 0.3 cases a week) is within the normal fold-to-fold wobble, so the data cannot really tell these settings apart. We follow the cross-validation choice and accept the test score it gives. That is the honest process, even when another row in the test column looks better.

# ## 11. Evaluate the best model in detail

# In[35]:


test_out = test[["city", "week_start_date", "target_week", "cases_lag0", "target"]].copy()
test_out["forecast_date"] = test_out.week_start_date + pd.Timedelta(weeks=dp.HORIZON)
test_out["predicted"] = preds[BEST]; test_out["naive"] = preds["Naive persistence"]
fig, axes = plt.subplots(2, 1, figsize=(12, 6.5))
for ax, c in zip(axes, ["sj", "iq"]):
    s = test_out[test_out.city == c]
    ax.plot(s.forecast_date, s.target, color="#191919", lw=1.6, label="Actual")
    ax.plot(s.forecast_date, s.predicted, color=CITY_COL[c], lw=2, label=f"{BEST} (4 weeks ahead)")
    ax.plot(s.forecast_date, s.naive, color="#9c9c9c", lw=1, ls="--", label="Naive persistence")
    ax.axhline(dp.THRESHOLDS[c][1], color="#ec4647", lw=0.8, ls=":")
    ax.set_title(f"{CITY_NAME[c]}: unseen test period", fontweight="bold", loc="left"); ax.set_ylabel("Cases"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()


# **Insight.** On weeks the model never saw, the forecast follows the rise and fall of each wave, including San Juan's 2007 outbreak. The naive line is the actual line shifted 4 weeks to the right: it **always reports the peak a month late**. The model bends earlier because it reads the trend and the lagged climate, but it **under-shoots the top of the peak**, the usual weakness of a model that has seen only a few outbreaks. If the alert used the forecast as it is, it would miss outbreaks. The next cells fix this with a business dial.

# ### The alert cut-off is a business dial
# 
# Because the model under-shoots peaks, we issue a RED alert when the forecast reaches a **fraction f of the RED threshold** rather than the full threshold. A lower f catches more outbreaks and raises more false alarms.
# 
# **How f is chosen without touching the test years:** we collect out-of-fold forecasts from the 5 time-series folds of the training data, then pick the **lowest f that keeps at least half of RED alerts real** (precision ≥ 0.45). The test years are used only to report the result.
# 
# A second measure matters here: **onset weeks**, outbreak weeks that arrive while the city is *not yet* in outbreak. The naive rule can never warn of these, because it only repeats the present. These weeks are where early warning earns its money.

# In[36]:


def red_line(cities): return np.array([dp.THRESHOLDS[c][1] for c in cities])
use_log = not any(k in BEST for k in ["Linear", "Ridge", "Lasso"])
oof = np.full(len(train), np.nan)
for a, b in tscv.split(X_train):
    e = clone(best_model).fit(X_train.iloc[a], np.log1p(y_train.iloc[a]) if use_log else y_train.iloc[a])
    p = e.predict(X_train.iloc[b]); oof[b] = np.expm1(p) if use_log else p
ok = ~np.isnan(oof); act_tr = (y_train.values >= red_line(train.city))[ok]
dial = []
for f in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
    flag = (oof >= f * red_line(train.city))[ok]
    dial.append({"f": f, "recall": (act_tr & flag).sum() / act_tr.sum(), "precision": (act_tr & flag).sum() / max(flag.sum(), 1)})
dial = pd.DataFrame(dial).set_index("f"); print("Out-of-fold results on TRAINING years:"); print(dial.round(2))
ALERT_FACTOR = float(dial[dial.precision >= 0.45].index.min())
print(f"\nChosen alert factor f = {ALERT_FACTOR}: RED when forecast >= {ALERT_FACTOR:.0%} of the RED threshold")


# In[37]:


redt = red_line(test.city); act = y_test.values >= redt; now_red = test.cases_lag0.values >= redt; onset = act & ~now_red
rows = []
for name, flag in [("Naive persistence", now_red), (f"{BEST}, f = 1.0", preds[BEST] >= redt),
                   (f"{BEST}, f = {ALERT_FACTOR}", preds[BEST] >= ALERT_FACTOR * redt)]:
    rows.append({"Rule": name, "Outbreak weeks caught": f"{(act & flag).sum()} of {act.sum()}",
                 "Onset weeks caught": f"{(onset & flag).sum()} of {onset.sum()}",
                 "False alarms": int((flag & ~act).sum()), "Recall": (act & flag).sum() / act.sum(),
                 "Precision": (act & flag).sum() / max(flag.sum(), 1)})
alert_table = pd.DataFrame(rows).set_index("Rule"); alert_table.round(2)


# **Insight.** Used as it is (f = 1.0), the model catches only 16 of 42 outbreak weeks. With the dial set on training data only (f = 0.7), it catches **22 of 42**, close to the naive rule's 24, with a similar number of false alarms (23 vs 21). **Its real gain is the onset weeks**: it warned of **3 of the 18 outbreak weeks that began while the city was still calm**, which the naive rule, by its design, cannot do. The gain is modest, and it should be presented as modest: the model is an early-warning **aid** for the epidemiologist, not an autopilot.

# In[38]:


cm_rows = []
for c in ["sj", "iq"]:
    s = test_out[test_out.city == c]
    a = [dp.alert_level(v, c).split(":")[0] for v in s.target]
    p = [dp.alert_level(v, c, ALERT_FACTOR).split(":")[0] for v in s.predicted]
    cm = pd.DataFrame(confusion_matrix(a, p, labels=["GREEN", "AMBER", "RED"]), index=["actual GREEN", "actual AMBER", "actual RED"],
                      columns=["pred GREEN", "pred AMBER", "pred RED"])
    print(f"\n{CITY_NAME[c]}: alert-band confusion matrix (test, alert factor {ALERT_FACTOR})"); print(cm)


# **Insight.** The bands make the forecast usable. In **San Juan** errors are mostly one band off: **no** actual RED week was forecast GREEN, so an AMBER forecast there is a reliable cue to start preparing. **Iquitos is harder**: 5 of its 21 RED weeks were still forecast GREEN, because its outbreaks are short and sharp and its climate signal is weak (Section 7). The department should rely more on the surveillance trend in Iquitos.

# In[39]:


res = test_out.target - test_out.predicted
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].scatter(test_out.predicted, res, s=10, alpha=0.6, c=test_out.city.map(CITY_COL)); axes[0].axhline(0, color="#666")
axes[0].set_xlabel("Predicted cases"); axes[0].set_ylabel("Actual minus predicted"); axes[0].set_title("Residuals vs prediction", fontweight="bold")
axes[1].scatter(test_out.target, test_out.predicted, s=10, alpha=0.6, c=test_out.city.map(CITY_COL))
mx = test_out.target.max(); axes[1].plot([0, mx], [0, mx], color="#666", ls="--")
axes[1].set_xlabel("Actual"); axes[1].set_ylabel("Predicted"); axes[1].set_title("Actual vs predicted", fontweight="bold")
plt.tight_layout(); plt.show()


# **Insight.** Residuals centre on zero for normal weeks, but the spread grows with the size of the wave, and the large positive residuals are outbreak peaks being under-forecast. This **heteroscedasticity** is typical for count data. It tells the business that the forecast is very reliable when it says "normal" and should be treated as a **lower bound** when it says "outbreak".

# In[40]:


if hasattr(best_model, "feature_importances_"):
    imp = pd.Series(best_model.feature_importances_, index=FEATURES).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9, 5))
    imp[::-1].plot(kind="barh", color="#257de0", ax=ax); ax.set_title(f"Top 15 drivers: {BEST}", fontweight="bold")
    ax.set_xlabel("Importance"); plt.tight_layout(); plt.show()
    importance = pd.Series(best_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print("Share of importance from surveillance features:", round(importance[importance.index.str.startswith("cases_")].sum(), 3))
    print("Share from climate + season features:          ", round(1 - importance[importance.index.str.startswith("cases_")].sum(), 3))


# **Insight.** Surveillance features (cases this week, the 4-week average, the trend) carry about **81% of the importance**, as the autocorrelation chart suggested. Season and lagged climate carry the remaining 19%. Small but useful: that is what lets the model see **when a wave will turn**, which is where it beats the naive rule. Business reading: **the forecast is only as good as the weekly surveillance reporting**, so timely case reporting from clinics is an operational must.

# ## 12. Clash: lead time against accuracy
# 
# A longer lead time gives the hospital more time to act, but the forecast gets worse. We repeat the best model's set-up at 2, 4 and 8 weeks ahead.

# In[41]:


rows = []
for h in [2, 4, 8]:
    k, _ = dp.split_known_future(dp.add_features(df, horizon=h))
    tr, te = dp.time_split(k); tr = tr.sort_values("week_start_date")
    m = clone(best_model).fit(tr[FEATURES], np.log1p(tr.target) if use_log else tr.target)
    p = m.predict(te[FEATURES]); p = np.clip(np.expm1(p) if use_log else p, 0, None)
    naive = mean_absolute_error(te.target, te.cases_lag0)
    rows.append({"Lead time (weeks)": h, "Model MAE": mean_absolute_error(te.target, p), "Naive MAE": naive,
                 "Skill vs naive": 1 - mean_absolute_error(te.target, p) / naive, "R2": r2_score(te.target, p)})
pd.DataFrame(rows).set_index("Lead time (weeks)").round(3)


# **Insight.** At **2 weeks** the error is small but the model adds almost nothing over the naive rule (1% skill), and 2 weeks is too short to hire nurses or run a fogging campaign. At **8 weeks** the model beats the naive rule by more (the naive rule gets very bad), but the error is about 12 cases a week and R² falls to 0.28: too rough to staff by. **4 weeks is the sweet spot**: clear skill over the naive rule, enough lead time for the playbook, and an error small enough to act on. That is why the project is framed at 4 weeks.

# ## 13. Predictions on seen data, unseen data and the real future
# 
# 1. **Seen (training) data:** in-sample fit.
# 2. **Unseen (test) data:** the honest score, computed above.
# 3. **The real future:** the last 4 weeks of each city's data have no target yet. We forecast cases for the 4 weeks **after the dataset ends**, a true out-of-sample forecast.

# In[42]:


def predict(model, X):
    p = model.predict(X); return np.clip(np.expm1(p) if use_log else p, 0, None)

seen = train[["city", "week_start_date", "target"]].copy(); seen["predicted"] = predict(best_model, X_train)
print(f"Seen (train) MAE:  {mean_absolute_error(seen.target, seen.predicted):.2f}")
print(f"Unseen (test) MAE: {mean_absolute_error(test_out.target, test_out.predicted):.2f}")
display(seen.sample(6, random_state=1).round(1))
display(test_out[["city", "forecast_date", "cases_lag0", "target", "predicted"]].sample(8, random_state=3).round(1))


# In[43]:


# Refit the final model on ALL known weeks (train + test), then forecast beyond the data
final_model = clone(best_model)
final_model.fit(known[FEATURES], np.log1p(known.target) if use_log else known.target)
fut = future[["city", "week_start_date", "total_cases"]].copy()
fut["forecast_for_week"] = (fut.week_start_date + pd.Timedelta(weeks=dp.HORIZON)).dt.date
fut["forecast_cases"] = predict(final_model, future[FEATURES]).round(0)
fut["alert"] = [dp.alert_level(v, c, ALERT_FACTOR) for v, c in zip(fut.forecast_cases, fut.city)]
fut.rename(columns={"week_start_date": "data_week", "total_cases": "cases_reported_that_week"})


# ## 14. Interactive dashboard (Streamlit)
# 
# The app `app.py` imports the same `dengue_pipeline.py`, so data cleaning and features are identical to this notebook. Its pages:
# 
# 1. **Business Problem**: the case, the decision, the cost of errors.
# 2. **Graphical EDA**: interactive time series, seasonality, lag-correlation, climate gates, correlation heatmap (filter by city).
# 3. **Methodology**: cleaning, feature engineering, chronological split, metrics.
# 4. **Models Comparison**: the scoreboard from this notebook, with metric selector.
# 5. **Results**: actual vs forecast on the unseen period, alert confusion matrix, drivers, real-future forecast.
# 6. **Live Demo**: the user enters city, week, current cases and climate; the app returns the 4-week-ahead forecast, alert band and recommended action.
# 
# The cell below saves the files the app reads.

# **Insight.** Both cities' datasets end in a quiet season (San Juan in April, Iquitos in June, the low months in Section 6), and the forecast for the following 4 weeks is GREEN for both. That matches the seasonal pattern: no preparation is needed yet. The real test is in the next season.

# In[44]:


table.round(4).to_csv("model_results.csv")
alert_table.to_csv("alert_results.csv")
test_out.to_csv("test_predictions.csv", index=False)
json.dump({"best_model": BEST, "alert_factor": ALERT_FACTOR, "best_params": {k: {p: (v if not isinstance(v, np.generic) else v.item()) for p, v in d.items()} for k, d in best_params.items()},
           "horizon": dp.HORIZON}, open("best_model.json", "w"), indent=2)
print("Saved model_results.csv, test_predictions.csv, best_model.json")
print("Run the dashboard locally with:  streamlit run app.py")


# ## 15. Conclusions and recommendation
# 
# **Problem:** forecast weekly dengue cases 4 weeks ahead so the health department can scale beds, staff and vector control before a wave peaks. **Supervised regression** on time-ordered data.
# 
# **What we found**
# 1. Climate drives dengue with a **6 to 10 week delay**, and the effect is a warm-and-humid threshold. That gives real early-warning value.
# 2. Momentum is strong, so the honest benchmark is the naive rule "same as this week", not just R².
# 3. Linear models (even regularised) only tie the naive rule. The chosen model, **tuned Gradient Boosting** (picked by cross-validation, not by test score), cuts the error by **12%** on unseen years (MAE 9.2 vs 10.5 cases a week, R² 0.58 vs 0.44).
# 4. Taken as it is, the forecast under-shoots peaks. With an alert dial set on training data, it catches nearly as many outbreak weeks as the naive rule (22 vs 24 of 42) and also warns of some outbreak **onsets** (3 of 18) that the naive rule cannot see.
# 5. A 4-week lead time balances accuracy and the time needed to act.
# 
# **Recommendation to the health department**
# - Run the model every Monday after surveillance counts arrive; publish the alert band per city.
# - **AMBER forecast:** pre-book surge nurses, check platelet stock, start larvae clean-up in hotspots.
# - **RED forecast** (forecast at or above the dial share of the RED line): open surge beds, start fogging, issue a public advisory. Treat the case number as a **lower bound**: the model under-shoots peaks.
# - In Iquitos, give the surveillance trend more weight than the model: its climate signal is weak.
# - Invest in **on-time weekly case reporting**: it is the model's most important input.
# 
# **Limitations and next steps:** few outbreak years to learn from; no data on serotype or population immunity; climate is used as observed (no weather forecasts). Next: add serotype surveillance, try quantile regression for an upper-bound forecast, retrain every season.
