"""Shared data pipeline for the Dengue Outbreak Forecasting project.

The notebook and the Streamlit app both import this file, so the cleaning and
feature-engineering steps are written once and used the same way everywhere.
"""
import numpy as np
import pandas as pd

KEYS = ["city", "year", "weekofyear"]

# Short, readable names for the raw climate columns
RENAME = {
    "ndvi_ne": "veg_ne", "ndvi_nw": "veg_nw", "ndvi_se": "veg_se", "ndvi_sw": "veg_sw",
    "precipitation_amt_mm": "rain_sat_mm",
    "reanalysis_air_temp_k": "air_temp_k",
    "reanalysis_avg_temp_k": "avg_temp_k",
    "reanalysis_dew_point_temp_k": "dew_point_k",
    "reanalysis_max_air_temp_k": "max_temp_k",
    "reanalysis_min_air_temp_k": "min_temp_k",
    "reanalysis_precip_amt_kg_per_m2": "rain_reanalysis",
    "reanalysis_relative_humidity_percent": "rel_humidity",
    "reanalysis_sat_precip_amt_mm": "rain_sat_dup",
    "reanalysis_specific_humidity_g_per_kg": "spec_humidity",
    "reanalysis_tdtr_k": "temp_range_k",
    "station_avg_temp_c": "stn_avg_temp_c",
    "station_diur_temp_rng_c": "stn_temp_range_c",
    "station_max_temp_c": "stn_max_temp_c",
    "station_min_temp_c": "stn_min_temp_c",
    "station_precip_mm": "stn_rain_mm",
}

# The climate drivers we build lags for (mosquito breeding needs warmth + humidity + water)
DRIVERS = ["avg_temp_c", "min_temp_c", "spec_humidity", "rel_humidity",
           "stn_rain_mm", "rain_reanalysis", "veg_mean", "temp_range_c"]

CLIMATE_LAGS = [2, 4, 8]       # weeks: egg -> adult mosquito -> infection -> symptoms
CASE_LAGS = [0, 1, 2, 3]       # this week's and the last 3 weeks' surveillance counts


def load_raw(features_path, labels_path):
    f = pd.read_csv(features_path)
    l = pd.read_csv(labels_path)
    return f.merge(l, on=KEYS, how="inner")


def clean(df):
    """Rename, drop duplicate column, convert Kelvin to Celsius, fill gaps in time order."""
    d = df.rename(columns=RENAME).copy()
    d["week_start_date"] = pd.to_datetime(d["week_start_date"])
    d = d.sort_values(["city", "week_start_date"]).reset_index(drop=True)
    # rain_sat_dup is an exact copy of rain_sat_mm (correlation = 1.0)
    d = d.drop(columns=["rain_sat_dup"])
    for k in ["air_temp_k", "avg_temp_k", "dew_point_k", "max_temp_k", "min_temp_k"]:
        d[k.replace("_k", "_c")] = d[k] - 273.15
        d = d.drop(columns=[k])
    d = d.rename(columns={"temp_range_k": "temp_range_c"})  # a range in K equals a range in C
    num = d.select_dtypes("number").columns.drop(["year", "weekofyear", "total_cases"], errors="ignore")
    # Weather is persistent: last known value is the best estimate for a missing week.
    d[num] = d.groupby("city")[num].transform(lambda s: s.ffill().bfill())
    d["veg_mean"] = d[["veg_ne", "veg_nw", "veg_se", "veg_sw"]].mean(axis=1)
    # week 53 appears in a few years; fold it into week 52 for seasonality
    d["weekofyear"] = d["weekofyear"].clip(upper=52)
    return d


HORIZON = 4   # forecast 4 weeks ahead: enough lead time to add beds and send fogging crews


def add_features(d, horizon=HORIZON):
    """Build features known at week t and the target = cases at week t + horizon.

    Everything on the right-hand side uses only information available at week t,
    so there is no look-ahead leakage.
    Returns all rows; rows whose target is still in the future have target = NaN.
    """
    d = d.sort_values(["city", "week_start_date"]).copy()
    g = d.groupby("city")
    d["target"] = g["total_cases"].shift(-horizon)
    target_week = (d["weekofyear"] + horizon - 1) % 52 + 1
    d["target_week"] = target_week
    d["tw_sin"] = np.sin(2 * np.pi * target_week / 52)
    d["tw_cos"] = np.cos(2 * np.pi * target_week / 52)
    d["city_sj"] = (d["city"] == "sj").astype(int)
    for c in DRIVERS:
        for L in CLIMATE_LAGS:
            d[f"{c}_lag{L}"] = g[c].shift(L)
        d[f"{c}_roll8"] = g[c].transform(lambda s: s.rolling(8).mean())
    for L in CASE_LAGS:
        d[f"cases_lag{L}"] = g["total_cases"].shift(L)
    d["cases_roll4"] = g["total_cases"].transform(lambda s: s.rolling(4).mean())
    d["cases_trend"] = d["cases_lag0"] - d["cases_lag3"]
    feats = feature_columns(d)
    return d.dropna(subset=feats).reset_index(drop=True)


def feature_columns(d=None):
    cols = ["city_sj", "tw_sin", "tw_cos"] + DRIVERS
    for c in DRIVERS:
        cols += [f"{c}_lag{L}" for L in CLIMATE_LAGS] + [f"{c}_roll8"]
    cols += [f"cases_lag{L}" for L in CASE_LAGS] + ["cases_roll4", "cases_trend"]
    return cols


def split_known_future(d):
    """Rows with a known target (for modelling) and the final rows whose target is the real future."""
    return d[d["target"].notna()].reset_index(drop=True), d[d["target"].isna()].reset_index(drop=True)


def time_split(d, test_share=0.25):
    """Chronological split per city: the last 25% of each city's weeks is the unseen test."""
    tr, te = [], []
    for _, part in d.groupby("city"):
        part = part.sort_values("week_start_date")
        cut = int(len(part) * (1 - test_share))
        tr.append(part.iloc[:cut]); te.append(part.iloc[cut:])
    return pd.concat(tr).reset_index(drop=True), pd.concat(te).reset_index(drop=True)


# Alert bands = each city's historical 75th / 90th percentile of weekly cases
THRESHOLDS = {"sj": (37, 71), "iq": (9, 19)}


def alert_level(cases, city, factor=1.0):
    """Operational alert band. factor < 1 lowers the cut-offs to allow for a model that under-shoots peaks."""
    th = THRESHOLDS[city]
    if cases >= factor * th[1]:
        return "RED: outbreak"
    if cases >= factor * th[0]:
        return "AMBER: elevated"
    return "GREEN: normal"
