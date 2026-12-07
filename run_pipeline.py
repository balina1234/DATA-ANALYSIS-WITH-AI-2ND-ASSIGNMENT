"""
run_pipeline.py - Household electricity demand forecasting (7PAM2032, Assignment 2)

Runs the complete analysis from the notebook forecasting_assignment.ipynb as one script:

    Part 1   data download, missing values, hourly resampling, EDA, stationarity tests
    Part 2   forecasting problem definition
    Part 3   benchmark models (mean, naive, seasonal naive daily/weekly, drift)
    Part 4   SARIMA: AIC grid search, residual diagnostics, forecasts with 95% intervals
    Part 5   SARIMAX with measured variables and time features
    Part 6   LightGBM feature-based model
    Part 7   Chronos-2 foundation model
    Part 8   evaluation of all models
    Part 9   evidence for the six assignment questions
    Part 10  zip of all figures and tables
    Part 11  README.md and requirements.txt

Usage (from the repository folder):
    pip install -r requirements.txt
    python run_pipeline.py                # uses the cached SARIMA grid search if present
    python run_pipeline.py --rerun-grid   # repeat the 147-model grid search (~40 min)

Outputs: figures/  (every figure)   tables/  (every table and number used in the report)
"""

import argparse

import matplotlib
matplotlib.use("Agg")          # save figures to files without opening windows

parser = argparse.ArgumentParser(description="Household electricity demand forecasting pipeline")
parser.add_argument("--rerun-grid", action="store_true",
                    help="repeat the SARIMA grid search instead of loading tables/p4_sarima_grid_search.csv")
ARGS = parser.parse_args()



# ============================================================================================
# Setup
# ============================================================================================


# ============================================================================================
# Part 1 — Retrieve and prepare the data, EDA, components and stationarity
# ============================================================================================

# Step 1 - Imports and global settings used by every part of the notebook
import os, time, shutil, zipfile, itertools, urllib.request, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
from scipy.stats import norm

warnings.filterwarnings("ignore", category=FutureWarning)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "legend.frameon": False})

FIG_DIR, TABLE_DIR = "figures", "tables"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

TARGET = "Global_active_power"                     # kW, hourly mean (= kWh per hour)
EXOG = ["Global_reactive_power", "Voltage", "Global_intensity"]
HORIZON = 24                                       # forecast 24 hours ahead
TEST_DAYS = 14                                     # last 14 days = test period
DAILY, WEEKLY = 24, 168                            # seasonal periods in hours
SEED = 42
np.random.seed(SEED)

RUNTIME = {}    # seconds used by each model; filled in as models run (cost comparison, Part 8)


def savefig(name):
    """Save the current figure to figures/<name>.png and display it."""
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=200, bbox_inches="tight")
    plt.close("all")

# Step 2 - Download the dataset (skipped if the file is already present)
DATA_URL = ("https://archive.ics.uci.edu/static/public/235/"
            "individual+household+electric+power+consumption.zip")
TXT_FILE = "household_power_consumption.txt"


def download_dataset(url=DATA_URL, txt_file=TXT_FILE):
    """Download and unzip the UCI file once; later runs reuse it."""
    if not os.path.exists(txt_file):
        urllib.request.urlretrieve(url, "data.zip")
        with zipfile.ZipFile("data.zip") as zf:
            zf.extractall(".")
    return txt_file


raw_path = download_dataset()

# Step 3 - Load and parse the minute-level data
def load_raw(path):
    """Read the minute data: '?' = missing, combine Date + Time into one index,
    and put every minute on a full 1-minute grid so absent minutes become NaN."""
    df = pd.read_csv(path, sep=";", na_values=["?", ""], low_memory=False,
                     dtype={"Date": str, "Time": str})
    df.index = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df = df.drop(columns=["Date", "Time"]).astype(float).sort_index()
    df = df[~df.index.duplicated()]
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="min"))
    df.index.name = "datetime"
    # Energy not covered by the 3 sub-meters (Wh per minute): kW * 1000 / 60 - sub-meters
    df["Sub_metering_rest"] = (df[TARGET] * 1000 / 60
                               - df[["Sub_metering_1", "Sub_metering_2",
                                     "Sub_metering_3"]].sum(axis=1, min_count=3))
    return df


minute_df = load_raw(raw_path)
print(minute_df.shape, minute_df.index.min(), "->", minute_df.index.max())
print(minute_df.head())

# Step 4 - Missing values: how many, and how long are the gaps?
missing = pd.DataFrame({"n_missing": minute_df.isna().sum(),
                        "pct_missing": (100 * minute_df.isna().mean()).round(3)})
missing.to_csv(f"{TABLE_DIR}/p1_missing_minutes.csv")
print(missing)

is_na = minute_df[TARGET].isna()
run_id = (is_na != is_na.shift()).cumsum()
gaps = minute_df[TARGET][is_na].groupby(run_id[is_na]).apply(
    lambda s: pd.Series({"start": s.index[0], "end": s.index[-1], "minutes": len(s)})
).unstack().sort_values("minutes", ascending=False)
gaps.head(15).to_csv(f"{TABLE_DIR}/p1_longest_gaps.csv", index=False)
print(gaps.head(10))

pct = is_na.resample("MS").mean() * 100
plt.figure(figsize=(10, 3))
plt.bar(pct.index, pct.values, width=20, color="#eb6834")
plt.ylabel("% minutes missing"); plt.title("Missing data by month")
savefig("p1_missing_by_month")

# Step 5 - Resample to hourly means and fill the missing hours
def resample_hourly(minute_df, min_minutes=30):
    """Hourly means; an hour with fewer than 30 valid minutes counts as missing."""
    hourly = minute_df.resample("h").mean()
    counts = minute_df[TARGET].resample("h").count()
    hourly.loc[counts < min_minutes, :] = np.nan
    return hourly


def impute_hourly(hourly, cutoff, short_gap=3, max_weeks=4):
    """Fill missing hours WITHOUT using information from the test period or the future.

    cutoff = first hour of the test period. Rules:
    1. Gaps <= 3 h are linearly interpolated ONLY if the next observed value comes before
       the cutoff. Interpolation uses the value after the gap, so near or inside the test
       period it would copy future information into the past.
    2. All other gaps: the same hour 1-4 weeks EARLIER (past values only; keeps the daily
       and weekly pattern).
    3. Anything left: hour-of-week average computed on the TRAINING period only.
    The column 'imputed' flags filled hours (they are not used as LightGBM training targets)."""
    out = hourly.copy()
    out["imputed"] = out[TARGET].isna()
    how = np.asarray(out.index.dayofweek * 24 + out.index.hour)
    in_train = out.index < cutoff
    for col in hourly.columns:
        s = out[col]
        na = s.isna()
        run_len = na.groupby((na != na.shift()).cumsum()).transform("sum").where(na, 0)
        # time of the next observed value after each hour (NaT if none)
        next_obs = pd.Series(s.index.where(~na), index=s.index).bfill()
        safe = (run_len > 0) & (run_len <= short_gap) & (next_obs < cutoff)
        s = s.mask(safe, s.interpolate(method="time", limit_area="inside"))
        for k in range(1, max_weeks + 1):
            s = s.fillna(s.shift(WEEKLY * k))
        train_profile = s[in_train].groupby(how[in_train]).mean()
        out[col] = s.fillna(pd.Series(train_profile.reindex(how).to_numpy(), index=s.index))
    return out


def trim_to_complete_days(df):
    """Drop the partial first and last days so every day has 24 hours."""
    first, last = df.index[0], df.index[-1]
    start = first if first.hour == 0 else first.normalize() + pd.Timedelta(days=1)
    end = last if last.hour == 23 else last.normalize() - pd.Timedelta(hours=1)
    return df.loc[start:end]


# Resample and trim first, so the start of the test period is known before imputing
hourly_raw = trim_to_complete_days(resample_hourly(minute_df)).asfreq("h")
test_start = hourly_raw.index[-1].normalize() - pd.Timedelta(days=TEST_DAYS - 1)
hourly = impute_hourly(hourly_raw, cutoff=test_start)
print(len(hourly), "hours |", hourly["imputed"].sum(), "imputed",
      f"({100 * hourly['imputed'].mean():.2f}%) | NaN left:", hourly.isna().sum().sum(),
      "| imputed hours in the test period:", hourly.loc[test_start:, "imputed"].sum())
hourly.describe().T.to_csv(f"{TABLE_DIR}/p1_descriptive_stats.csv")
print(hourly.describe().T)

# Step 5b - Leakage test for the imputation: blank out everything from a forecast origin
# onwards, impute again, and check that every value BEFORE the origin is unchanged.
# If any filled value used later data, it would change and the assert would fail.
for o in [test_start, test_start + pd.Timedelta(days=7), hourly.index[-1].normalize()]:
    blanked = hourly_raw.copy()
    blanked.loc[o:, :] = np.nan
    refilled = impute_hourly(blanked, cutoff=test_start)
    before = hourly.index < o
    pd.testing.assert_frame_equal(hourly.loc[before], refilled.loc[before], check_freq=False)
    print(o.date(), "| imputed history before the origin unchanged: OK")

# Step 6 - Exploratory plots
y = hourly[TARGET]

# 6a. Whole series: hourly, daily mean, 30-day rolling mean (trend + annual cycle)
plt.figure(figsize=(11, 3.8))
plt.plot(y, color="#b9c9e0", lw=0.4, label="Hourly")
plt.plot(y.resample("D").mean(), color="#2a78d6", lw=0.9, label="Daily mean")
plt.plot(y.rolling("30D").mean(), color="black", lw=1.8, label="30-day mean")
plt.ylabel("Global active power (kW)"); plt.title("Household demand 2006-2010"); plt.legend()
savefig("p1_eda_overview")

# 6b. Last two weeks (daily cycle)
plt.figure(figsize=(11, 3.4))
plt.plot(y.iloc[-14 * 24:], color="#2a78d6")
plt.ylabel("kW"); plt.title("Last two weeks of hourly demand")
savefig("p1_eda_two_weeks")

# 6c. Average daily profile: weekday vs weekend
weekend = y.index.dayofweek >= 5
plt.figure(figsize=(7, 3.8))
for mask, label, col in [(~weekend, "Weekday", "#2a78d6"), (weekend, "Weekend", "#eb6834")]:
    prof = y[mask].groupby(y.index[mask].hour)
    plt.plot(prof.mean(), color=col, lw=2, label=label)
    plt.fill_between(range(24), prof.quantile(0.25), prof.quantile(0.75), color=col, alpha=0.15)
plt.xlabel("Hour of day"); plt.ylabel("kW"); plt.title("Daily profile (band = IQR)"); plt.legend()
savefig("p1_eda_daily_profile")

# 6d. Heatmap: day of week x hour (weekly seasonality)
table = y.groupby([y.index.dayofweek, y.index.hour]).mean().unstack()
plt.figure(figsize=(9, 3.2))
plt.imshow(table, aspect="auto", cmap="Blues"); plt.colorbar(label="Mean kW")
plt.yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
plt.xlabel("Hour of day"); plt.grid(False); plt.title("Mean demand by day and hour")
savefig("p1_eda_heatmap")

# 6e. Monthly boxplot of daily means (annual seasonality)
daily = y.resample("D").mean()
plt.figure(figsize=(8, 3.6))
plt.boxplot([daily[daily.index.month == m] for m in range(1, 13)])
plt.xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
plt.ylabel("Daily mean kW"); plt.title("Annual cycle")
savefig("p1_eda_monthly")

# 6f. Distribution (right-skewed)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].hist(y, bins=80, color="#2a78d6"); ax[0].set_xlabel("kW"); ax[0].set_ylabel("Hours")
ax[1].hist(np.log(y), bins=80, color="#2a78d6"); ax[1].set_xlabel("log(kW)")
fig.suptitle("Distribution of hourly demand")
savefig("p1_eda_distribution")

# 6g. Correlation between variables
cols = [TARGET] + EXOG + ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
                          "Sub_metering_rest"]
corr = hourly[cols].corr()
corr.to_csv(f"{TABLE_DIR}/p1_correlations.csv")
plt.figure(figsize=(6.5, 5.5))
plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1); plt.colorbar(label="Pearson r")
plt.xticks(range(len(cols)), cols, rotation=45, ha="right"); plt.yticks(range(len(cols)), cols)
for i in range(len(cols)):
    for j in range(len(cols)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.grid(False); plt.title("Correlation matrix")
savefig("p1_eda_correlation")

# Step 7 - Hold out the test period BEFORE any modelling decision.
# Stationarity tests and model selection use the training data only, so nothing about
# the test period influences the choices. (The full problem definition is in Part 2.)
test_start = hourly.index[-1].normalize() - pd.Timedelta(days=TEST_DAYS - 1)
train_end = test_start - pd.Timedelta(hours=1)
origins = pd.date_range(test_start, periods=TEST_DAYS, freq="D")   # 00:00 of each test day
train, test = hourly.loc[:train_end], hourly.loc[test_start:]
y_train = train[TARGET]
print("Train:", train.index[0], "->", train.index[-1], "| Test:", test.index[0], "->", test.index[-1])

# Step 8 - ADF and KPSS stationarity tests on the level and differenced series
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning


def adf_kpss(series):
    """ADF (H0: unit root) and KPSS (H0: stationary) on one series."""
    s = series.dropna()
    adf_stat, adf_p, *_ = adfuller(s, autolag="AIC")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        kpss_stat, kpss_p, *_ = kpss(s, regression="c", nlags="auto")
    if adf_p < 0.05 and kpss_p >= 0.05:
        verdict = "stationary"
    elif adf_p >= 0.05 and kpss_p < 0.05:
        verdict = "non-stationary"
    else:
        verdict = "conflicting - check ACF"
    return {"ADF stat": adf_stat, "ADF p": adf_p, "KPSS stat": kpss_stat,
            "KPSS p": kpss_p, "verdict": verdict}


versions = {
    "Level": y_train,
    "First difference (d=1)": y_train.diff(),
    "Seasonal difference (s=24)": y_train.diff(DAILY),
    "First + seasonal (d=1, D=1)": y_train.diff(DAILY).diff(),
    "Weekly difference (s=168)": y_train.diff(WEEKLY),
}
stat_table = pd.DataFrame({name: adf_kpss(s) for name, s in versions.items()}).T
stat_table.to_csv(f"{TABLE_DIR}/p1_stationarity_tests.csv")
print(stat_table)

# Step 9 - Rolling mean / standard deviation, before and after seasonal differencing
fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
for ax, (label, s) in zip(axes, [("Level", y_train),
                                 ("Seasonal difference (s=24)", y_train.diff(DAILY))]):
    ax.plot(s.rolling("30D").mean(), label="30-day rolling mean")
    ax.plot(s.rolling("30D").std(), label="30-day rolling std")
    ax.set_ylabel("kW"); ax.set_title(label, loc="left"); ax.legend(loc="upper right")
savefig("p1_rolling_stats")

# Step 10 - ACF and PACF of the level and differenced series
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

LAGS = 24 * 8   # 8 days: shows daily spikes (24, 48, ...) and the weekly spike (168)
series = {"Level": y_train,
          "First difference": y_train.diff(),
          "Seasonal difference (s=24)": y_train.diff(DAILY),
          "First + seasonal difference": y_train.diff(DAILY).diff()}
fig, axes = plt.subplots(len(series), 2, figsize=(11, 2.4 * len(series)))
for row, (name, s) in enumerate(series.items()):
    plot_acf(s.dropna(), lags=LAGS, ax=axes[row, 0], markersize=2)
    plot_pacf(s.dropna(), lags=LAGS, ax=axes[row, 1], method="ywm", markersize=2)
    axes[row, 0].set_title(f"ACF - {name}"); axes[row, 1].set_title(f"PACF - {name}")
    for a in axes[row]:
        a.set_ylim(-1.05, 1.05)
for a in axes[-1]:
    a.set_xlabel("Lag (hours)")
plt.tight_layout()
savefig("p1_acf_pacf")

# Step 11 - Components: MSTL decomposition into trend, daily and weekly seasonality, residual
from statsmodels.tsa.seasonal import MSTL

window = y_train.iloc[-8 * WEEKLY:]                 # last 8 weeks of training data
res_mstl = MSTL(window, periods=[DAILY, WEEKLY]).fit()
res_mstl.plot(); plt.gcf().set_size_inches(11, 9)
savefig("p1_mstl")

# Strength of each component (Wang, Smith & Hyndman, 2006): 0 = none, 1 = very strong
strength = {"Trend": 1 - res_mstl.resid.var() / (res_mstl.trend + res_mstl.resid).var()}
for col in res_mstl.seasonal.columns:
    strength[col] = 1 - res_mstl.resid.var() / (res_mstl.seasonal[col] + res_mstl.resid).var()
strength = pd.Series(strength).round(3)
strength.to_csv(f"{TABLE_DIR}/p1_component_strength.csv")
print(strength)


# ============================================================================================
# Part 2 — Forecasting problem definition
# ============================================================================================

# Step 12 - Target, horizon, split, evaluation design and metrics
import json

problem = {
    "target": f"{TARGET} (hourly mean, kW = kWh per hour)",
    "horizon_hours": HORIZON,
    "train": f"{train.index[0]} -> {train.index[-1]} ({len(train)} hours)",
    "test": f"{test.index[0]} -> {test.index[-1]} ({len(test)} hours, {TEST_DAYS} days)",
    "evaluation": ("rolling origin: a 24-hour forecast made at 00:00 on each test day using "
                   f"only data before that moment ({TEST_DAYS} origins x {HORIZON} h = "
                   f"{TEST_DAYS * HORIZON} scored hours)"),
    "metrics": ["MAE", "RMSE", "MAPE", "sMAPE", "MASE (scale: in-sample daily seasonal naive)",
                "95% interval coverage", "95% interval width"],
}
with open(f"{TABLE_DIR}/p2_problem_definition.json", "w") as f:
    json.dump(problem, f, indent=2)
for k, v in problem.items():
    print(f"{k:<14}: {v}")


# ============================================================================================
# Part 3 — Benchmark models (mean, naive, seasonal naive daily/weekly, drift)
# ============================================================================================

# Step 13 - Benchmark forecasting functions with 95% prediction intervals (FPP3, Table 5.2)
def _future_index(history, h):
    return pd.date_range(history.index[-1] + pd.Timedelta(hours=1), periods=h, freq="h")


def _package(index, mean, se, level=0.95):
    """Point forecast + normal-theory interval in one DataFrame."""
    z = norm.ppf(0.5 + level / 2)
    mean, se = np.asarray(mean, float), np.asarray(se, float)
    return pd.DataFrame({"mean": mean, "lower": mean - z * se, "upper": mean + z * se},
                        index=index)


def mean_forecast(history, h=24):
    yv = history[TARGET].to_numpy()
    se = np.full(h, yv.std(ddof=1) * np.sqrt(1 + 1 / len(yv)))
    return _package(_future_index(history, h), np.full(h, yv.mean()), se)


def naive_forecast(history, h=24):
    yv = history[TARGET].to_numpy()
    sigma = np.std(np.diff(yv), ddof=1)
    return _package(_future_index(history, h), np.full(h, yv[-1]),
                    sigma * np.sqrt(np.arange(1, h + 1)))


def seasonal_naive_forecast(history, h=24, period=DAILY):
    yv = history[TARGET].to_numpy()
    steps = np.arange(1, h + 1)
    mean = yv[len(yv) - period + (steps - 1) % period]      # same hour, one season ago
    sigma = np.std(yv[period:] - yv[:-period], ddof=1)
    k = (steps - 1) // period
    return _package(_future_index(history, h), mean, sigma * np.sqrt(k + 1))


def drift_forecast(history, h=24):
    yv = history[TARGET].to_numpy()
    T = len(yv)
    slope = (yv[-1] - yv[0]) / (T - 1)
    steps = np.arange(1, h + 1)
    sigma = np.std(np.diff(yv) - slope, ddof=1)
    return _package(_future_index(history, h), yv[-1] + slope * steps,
                    sigma * np.sqrt(steps * (1 + steps / (T - 1))))


BENCHMARKS = {
    "Mean": mean_forecast,
    "Naive": naive_forecast,
    "Seasonal naive (daily)": lambda hist, h: seasonal_naive_forecast(hist, h, DAILY),
    "Seasonal naive (weekly)": lambda hist, h: seasonal_naive_forecast(hist, h, WEEKLY),
    "Drift": drift_forecast,
}

# Step 14 - Rolling-origin evaluation, metrics, and the benchmark results
def rolling_origin(data, forecaster, origins, h=HORIZON, name=None):
    """At each origin, forecast the next h hours using only data before it.
    The run time is stored in RUNTIME[name] for the cost comparison."""
    t0 = time.time()
    pieces = []
    for origin in origins:
        history = data.loc[:origin - pd.Timedelta(hours=1)]
        fc = forecaster(history, h)
        fc["actual"] = data.loc[fc.index, TARGET].to_numpy()
        fc["origin"] = origin
        pieces.append(fc)
    if name:
        RUNTIME[name] = time.time() - t0
    return pd.concat(pieces)


def evaluate(bt, y_train, period=DAILY):
    """Accuracy and interval metrics for one backtest (columns actual, mean, lower, upper)."""
    err = bt["actual"] - bt["mean"]
    scale = np.mean(np.abs(y_train.values[period:] - y_train.values[:-period]))
    return {"MAE": err.abs().mean(),
            "RMSE": np.sqrt((err ** 2).mean()),
            "MAPE": 100 * (err.abs() / bt["actual"]).mean(),
            "sMAPE": 100 * (2 * err.abs() / (bt["actual"].abs() + bt["mean"].abs())).mean(),
            "MASE": err.abs().mean() / scale,
            "Coverage_95": ((bt["actual"] >= bt["lower"]) & (bt["actual"] <= bt["upper"])).mean(),
            "Interval_width": (bt["upper"] - bt["lower"]).mean()}


def metrics_table(results, y_train):
    """All models in one table, sorted by RMSE; conditional forecasts are labelled."""
    t = pd.DataFrame({n: evaluate(bt, y_train) for n, bt in results.items()}).T.astype(float)
    t["forecast type"] = ["CONDITIONAL (uses future values)" if "conditional" in n.lower()
                          else "true forecast" for n in t.index]
    return t.sort_values("RMSE")


results = {name: rolling_origin(hourly, f, origins, name=name) for name, f in BENCHMARKS.items()}
bench_table = metrics_table(results, y_train)
bench_table.to_csv(f"{TABLE_DIR}/p3_benchmark_metrics.csv")
STRONGEST = bench_table.index[0]          # the yardstick every later model is compared with
print("Strongest benchmark:", STRONGEST)
print(bench_table.round(3))

# Step 15 - Benchmark forecast plots
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
COLORS = {"Mean": "grey", "Naive": "#6250d6", "Seasonal naive (daily)": "#2a78d6",
          "Seasonal naive (weekly)": "#eb6834", "Drift": "#eda100"}


def color_for(name):
    """One fixed colour per model (or model family) in every figure."""
    if name in COLORS:
        return COLORS[name]
    for prefix, col in [("SARIMAX", "#2a78d6"), ("SARIMA", "#008300"),
                        ("LightGBM", "#e87ba4"), ("Chronos", "#6250d6")]:
        if name.startswith(prefix):
            return col
    return PALETTE[sum(map(ord, name)) % len(PALETTE)]


def final_fc(name):
    """Forecast made at the last origin (the final 24 hours of data)."""
    bt = results[name]
    return bt[bt["origin"] == last_origin]


last_origin = origins[-1]

# 15a. All benchmarks, final 24 hours
plt.figure(figsize=(10, 4.2))
plt.plot(y.loc[last_origin - pd.Timedelta(days=3):], color="black", lw=1.6, label="Actual")
for n in BENCHMARKS:
    plt.plot(final_fc(n)["mean"], color=color_for(n), lw=1.6, label=n)
plt.axvline(last_origin, color="grey", ls="--")
plt.ylabel("Global active power (kW)"); plt.title("Benchmark forecasts for the final 24 hours")
plt.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.15))
savefig("p3_benchmarks_final")

# 15b. One panel per benchmark with its 95% prediction interval
fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True, sharey=True)
for ax, n in zip(axes.flat, BENCHMARKS):
    fc = final_fc(n)
    ax.plot(y.loc[last_origin - pd.Timedelta(days=2):], color="black", lw=1.1)
    ax.fill_between(fc.index, fc["lower"], fc["upper"], color=color_for(n), alpha=0.2)
    ax.plot(fc["mean"], color=color_for(n), lw=1.6)
    ax.axvline(last_origin, color="grey", ls="--"); ax.set_title(n)
axes.flat[-1].set_visible(False)
for ax in axes[:, 0]:
    ax.set_ylabel("kW")
plt.tight_layout()
savefig("p3_benchmarks_panels")

# 15c. Seasonal naive forecasts across all 14 test days
plt.figure(figsize=(11, 4))
plt.plot(test[TARGET], color="black", lw=1.4, label="Actual")
for n in ["Seasonal naive (daily)", "Seasonal naive (weekly)"]:
    plt.plot(results[n]["mean"], color=color_for(n), lw=1.2, label=n)
plt.ylabel("kW"); plt.title("Rolling 24-hour forecasts over the 14-day test period"); plt.legend()
savefig("p3_benchmarks_backtest")


# ============================================================================================
# Part 4 — SARIMA
# ============================================================================================

# Step 16 - Imports and the grid-search window
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

GRID_WEEKS = 4
y_grid = y_train.iloc[-GRID_WEEKS * WEEKLY:].asfreq("h")
print(y_grid.index[0], "->", y_grid.index[-1], f"({len(y_grid)} hours)")


def order_str(o):
    return "(" + ",".join(str(int(v)) for v in o) + ")"

# Step 17 - Grid search over p = 0-6, d = 0-2, q = 0-6 (7 x 3 x 7 = 147 models) by AIC
SEASONAL = (1, 1, 1, DAILY)      # fixed during the (p, d, q) search


def fit_sarima(y, order, seasonal_order=SEASONAL, maxiter=50):
    """Fit one SARIMA model and return its AIC/BIC (NaN if fitting fails)."""
    p, d, q = order
    P, D, Q, s = seasonal_order
    row = {"p": p, "d": d, "q": q, "P": P, "D": D, "Q": Q, "aic": np.nan, "bic": np.nan,
           "converged": False}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = SARIMAX(y, order=order, seasonal_order=seasonal_order).fit(
                disp=False, maxiter=maxiter)
        row.update(aic=res.aic, bic=res.bic,
                   converged=bool(res.mle_retvals.get("converged", False)))
    except Exception:
        pass   # unstable / non-invertible combinations are recorded as NaN
    return row


# joblib warns when it restarts a worker whose memory has grown; results are not affected
warnings.filterwarnings("ignore", message="A worker stopped")

# The search takes ~30 minutes, so its results AND its run time are cached.
# Set RERUN_GRID = True to repeat it.
GRID_FILE = f"{TABLE_DIR}/p4_sarima_grid_search.csv"
GRID_TIME_FILE = f"{TABLE_DIR}/p4_sarima_grid_search_seconds.txt"
RERUN_GRID = ARGS.rerun_grid
if os.path.exists(GRID_FILE) and not RERUN_GRID:
    grid = pd.read_csv(GRID_FILE)
    if os.path.exists(GRID_TIME_FILE):
        with open(GRID_TIME_FILE) as f:
            RUNTIME["SARIMA grid search (147 fits)"] = float(f.read())
    print("Loaded cached grid search from", GRID_FILE)
    if "SARIMA grid search (147 fits)" in RUNTIME:
        print(f"Grid search took {RUNTIME['SARIMA grid search (147 fits)'] / 60:.1f} minutes "
              "(when it was run; loaded from cache now)")
else:
    orders = list(itertools.product(range(7), range(3), range(7)))
    t0 = time.time()
    grid = pd.DataFrame(Parallel(n_jobs=-1, verbose=5)(      # verbose=5 prints progress
        delayed(fit_sarima)(y_grid, o) for o in orders))
    grid = grid.sort_values("aic").reset_index(drop=True)
    grid.to_csv(GRID_FILE, index=False)
    RUNTIME["SARIMA grid search (147 fits)"] = time.time() - t0
    with open(GRID_TIME_FILE, "w") as f:
        f.write(str(RUNTIME["SARIMA grid search (147 fits)"]))
    print(f"Grid search took {(time.time() - t0) / 60:.1f} minutes")

print("Converged:", grid["converged"].sum(), "of", len(grid),
      "| failed:", grid["aic"].isna().sum())
print(grid.head(10))

# Step 18 - Choose (p, d, q)
# AIC is only comparable WITHIN the same d (differencing changes the data the likelihood
# is computed on), so d is set from the stationarity tests (Step 8): the seasonally
# differenced series is stationary and adding d=1 over-differences -> d = 0.
best_per_d = grid.loc[grid.dropna(subset=["aic"]).groupby("d")["aic"].idxmin()]
print(best_per_d, "\n")

CHOSEN_d = 0
best = grid[(grid["d"] == CHOSEN_d) & grid["converged"]].sort_values("aic").iloc[0]
best_order = (int(best.p), int(best.d), int(best.q))
print("Lowest-AIC converged model with d = 0:", best_order, "AIC =", round(best.aic, 1))

# Step 18b - Where did SARIMA(3,0,2) rank in this run? (it was selected in an earlier run)
print(grid[(grid["p"] == 3) & (grid["d"] == 0) & (grid["q"] == 2)])

# Step 19 - Robustness check: refit the best NON-converged model with more iterations.
# It replaces the chosen model only if it converges AND its AIC is lower by more than 2
# (an AIC difference below 2 is not meaningful, so the simpler model is kept).
top = grid[grid["d"] == CHOSEN_d].dropna(subset=["aic"]).sort_values("aic").iloc[0]
top_order = (int(top.p), int(top.d), int(top.q))
if not top["converged"]:
    check = fit_sarima(y_grid, top_order, maxiter=300)
    print("Refit of", top_order, "with maxiter=300:", check)
    if check["converged"] and check["aic"] < best.aic - 2:
        best_order = top_order
print("Chosen non-seasonal order:", best_order)

# Step 20 - Refine the seasonal part (P, Q) with D = 1 fixed (comparable AICs)
seasonal_options = [(P, 1, Q, DAILY) for P in range(3) for Q in range(3)]
seas = pd.DataFrame(Parallel(n_jobs=-1)(
    delayed(fit_sarima)(y_grid, best_order, so) for so in seasonal_options))
seas = seas.sort_values("aic").reset_index(drop=True)
seas.to_csv(f"{TABLE_DIR}/p4_seasonal_search.csv", index=False)

b = seas[seas["converged"]].iloc[0]
best_seasonal = (int(b.P), int(b.D), int(b.Q), DAILY)
SARIMA_AIC = "SARIMA" + order_str(best_order)          # e.g. "SARIMA(3,0,2)"
print("AIC-selected model: SARIMA", best_order, "x", best_seasonal)
print(seas)

# Step 21 - Fit the AIC-selected model and inspect its AR/MA roots
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    sarima_res = SARIMAX(y_grid, order=best_order,
                         seasonal_order=best_seasonal).fit(disp=False, maxiter=200)
print(sarima_res.summary())


def arma_roots(res):
    """Roots of the NON-seasonal AR and MA polynomials. Moduli close to 1 = near the
    stationarity/invertibility boundary; nearly equal AR and MA roots cancel out."""
    phi = res.params[res.params.index.str.match(r"ar\.L\d+$")].to_numpy()
    theta = res.params[res.params.index.str.match(r"ma\.L\d+$")].to_numpy()
    ar = np.polynomial.polynomial.polyroots(np.r_[1, -phi]) if len(phi) else np.array([])
    ma = np.polynomial.polynomial.polyroots(np.r_[1, theta]) if len(theta) else np.array([])
    return ar, ma


ar_r, ma_r = arma_roots(sarima_res)
roots = pd.DataFrame({"polynomial": ["AR"] * len(ar_r) + ["MA"] * len(ma_r),
                      "root": np.r_[ar_r, ma_r].round(3),
                      "modulus": np.abs(np.r_[ar_r, ma_r]).round(3)})
roots.to_csv(f"{TABLE_DIR}/p4_arma_roots.csv", index=False)

fig, ax = plt.subplots(figsize=(4.2, 4.2))
ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="grey"))
for r, lab, mk in [(ar_r, "AR", "o"), (ma_r, "MA", "x")]:
    if len(r):
        ax.scatter((1 / r).real, (1 / r).imag, marker=mk, s=60, label=f"{lab} inverse roots")
ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal"); ax.legend(fontsize=8)
ax.set_title("Inverse roots (inside circle = stationary/invertible)", fontsize=9)
savefig("p4_inverse_roots")
print(roots)

# Step 22 - Residual diagnostics: residual plot, distribution, Q-Q plot, ACF, Ljung-Box
def residual_diagnostics(res, order, seasonal, fig_name):
    """Plots and tests on the in-sample residuals of a fitted SARIMA(X) model."""
    burn = max(res.loglikelihood_burn, order[1] + seasonal[1] * seasonal[3])
    resid = res.resid.iloc[burn:]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(resid, lw=0.8); axes[0, 0].set_title("Residuals over time")
    axes[0, 0].set_ylabel("kW")
    axes[0, 1].hist(resid, bins=50, density=True, alpha=0.7)
    xs = np.linspace(resid.min(), resid.max(), 200)
    axes[0, 1].plot(xs, norm.pdf(xs, resid.mean(), resid.std()), color="black")
    axes[0, 1].set_title("Residual distribution vs normal")
    stats.probplot(resid, dist="norm", plot=axes[1, 0]); axes[1, 0].set_title("Normal Q-Q plot")
    plot_acf(resid, lags=WEEKLY, ax=axes[1, 1], markersize=2)
    axes[1, 1].set_title("ACF of residuals (to 1 week)"); axes[1, 1].set_xlabel("Lag (hours)")
    plt.tight_layout()
    savefig(fig_name)
    n_arma = order[0] + order[2] + seasonal[0] + seasonal[2]   # estimated ARMA parameters
    lb = acorr_ljungbox(resid, lags=[24, 48, 168], model_df=n_arma)
    shape = pd.Series({"skewness": stats.skew(resid), "excess kurtosis": stats.kurtosis(resid)})
    return lb, shape


lb_table, resid_shape = residual_diagnostics(sarima_res, best_order, best_seasonal,
                                             "p4_sarima_residuals")
lb_table.to_csv(f"{TABLE_DIR}/p4_ljung_box.csv")
print(lb_table, "\n", resid_shape.round(2))

# Step 23 - Parsimony check: is a simple SARIMA(1,0,0)x(1,1,1)24 as good?
# BIC penalises each parameter by ln(n) ~ 6.5 instead of 2, so it favours smaller models.
# The base model for Part 5 is chosen by BIC on TRAINING data only (not by test accuracy).
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    simple_res = SARIMAX(y_grid, order=(1, 0, 0),
                         seasonal_order=best_seasonal).fit(disp=False, maxiter=200)

parsimony = pd.DataFrame({
    SARIMA_AIC: {"n_params": len(sarima_res.params) - 1, "AIC": sarima_res.aic, "BIC": sarima_res.bic},
    "SARIMA(1,0,0)": {"n_params": len(simple_res.params) - 1, "AIC": simple_res.aic, "BIC": simple_res.bic},
}).T
parsimony.to_csv(f"{TABLE_DIR}/p4_parsimony.csv")

if simple_res.bic < sarima_res.bic:
    BASE_ORDER, base_res = (1, 0, 0), simple_res
else:
    BASE_ORDER, base_res = best_order, sarima_res
SARIMA_BASE = "SARIMA" + order_str(BASE_ORDER)
print("Base model for Part 5 (lowest BIC):", SARIMA_BASE, "x", best_seasonal)
print(parsimony.round(1))

# Step 23b - Extra residual checks
# (1) which residual autocorrelations (lags 1-30) of the AIC-selected model are significant?
from statsmodels.tsa.stattools import acf
r = sarima_res.resid.iloc[max(sarima_res.loglikelihood_burn, DAILY):]
resid_acf = pd.Series(acf(r, nlags=30)[1:], index=range(1, 31))
sig_lags = resid_acf[resid_acf.abs() > 1.96 / np.sqrt(len(r))].round(3)
sig_lags.to_csv(f"{TABLE_DIR}/p4_significant_residual_lags.csv")
print("Significant residual autocorrelations:\n", sig_lags)

# (2) the same diagnostics for the simple base model used in Parts 5-8
lb_base, shape_base = residual_diagnostics(simple_res, (1, 0, 0), best_seasonal,
                                           "p4_sarima_base_residuals")
lb_base.to_csv(f"{TABLE_DIR}/p4_ljung_box_base_model.csv")
print(lb_base, "\n", shape_base.round(2))

# Step 24 - Rolling-origin 24-hour forecasts with 95% confidence intervals.
# Parameters stay fixed (estimated on training data); at each origin the model state is
# updated with the latest 4 weeks of observations, then 24 hours are forecast.
def make_sarima_forecaster(res, n=len(y_grid)):
    def forecaster(history, h=HORIZON):
        y_recent = history[TARGET].iloc[-n:].asfreq("h")
        fc = res.apply(y_recent).get_forecast(h)
        ci = fc.conf_int(alpha=0.05)
        return pd.DataFrame({"mean": fc.predicted_mean.to_numpy(),
                             "lower": ci.iloc[:, 0].to_numpy(),
                             "upper": ci.iloc[:, 1].to_numpy()},
                            index=_future_index(history, h))
    return forecaster


results[SARIMA_AIC] = rolling_origin(hourly, make_sarima_forecaster(sarima_res), origins,
                                     name=SARIMA_AIC)
if SARIMA_BASE != SARIMA_AIC:
    results[SARIMA_BASE] = rolling_origin(hourly, make_sarima_forecaster(base_res), origins,
                                          name=SARIMA_BASE)

all_table = metrics_table(results, y_train)
all_table.to_csv(f"{TABLE_DIR}/p4_metrics.csv")
for n in dict.fromkeys([SARIMA_AIC, SARIMA_BASE]):
    gain = 100 * (1 - all_table.loc[n, "RMSE"] / all_table.loc[STRONGEST, "RMSE"])
    print(f"{n}: RMSE {gain:+.1f}% vs {STRONGEST}   (positive = SARIMA better)")
print(all_table.round(3))

# Step 25 - SARIMA forecast plots
COLORS[SARIMA_AIC] = "#1baf7a"
COLORS[SARIMA_BASE] = "#008300"
sarima_names = list(dict.fromkeys([SARIMA_AIC, SARIMA_BASE]))

# 25a. Final 24 hours with 95% intervals vs the strongest benchmark
fig, axes = plt.subplots(1, len(sarima_names), figsize=(6 * len(sarima_names), 4),
                         sharey=True, squeeze=False)
for ax, n in zip(axes.flat, sarima_names):
    fc = final_fc(n)
    ax.plot(y.loc[last_origin - pd.Timedelta(days=2):], color="black", lw=1.5, label="Actual")
    ax.fill_between(fc.index, fc["lower"], fc["upper"], color=color_for(n), alpha=0.2,
                    label="95% interval")
    ax.plot(fc["mean"], color=color_for(n), lw=1.8, label=f"{n}x(1,1,1)24")
    ax.plot(final_fc(STRONGEST)["mean"], color=color_for(STRONGEST), lw=1.3, ls="--",
            label=STRONGEST)
    ax.axvline(last_origin, color="grey", ls="--")
    ax.set_title(f"{n}x{order_str(best_seasonal[:3])}24", loc="left"); ax.legend(fontsize=8)
axes.flat[0].set_ylabel("Global active power (kW)")
plt.tight_layout()
savefig("p4_sarima_final")

# 25b. Whole 14-day test period
plt.figure(figsize=(11, 4))
plt.plot(test[TARGET], color="black", lw=1.4, label="Actual")
plt.plot(results[SARIMA_BASE]["mean"], color=color_for(SARIMA_BASE), lw=1.2, label=SARIMA_BASE)
plt.plot(results[STRONGEST]["mean"], color=color_for(STRONGEST), lw=1.0, alpha=0.8,
         label=STRONGEST)
plt.ylabel("kW"); plt.title("Rolling 24-hour forecasts over the 14-day test period")
plt.legend()
savefig("p4_sarima_backtest")


# ============================================================================================
# Part 5 — SARIMAX: other measured variables and time-based features
# ============================================================================================

# Step 26 - Build the exogenous features
def make_features(df, train_end):
    """Calendar features + measured variables (same hour and 24 h earlier).
    Measured variables are standardised with TRAINING statistics only."""
    f = pd.DataFrame(index=df.index)
    f["is_weekend"] = (df.index.dayofweek >= 5).astype(float)
    how = (df.index.dayofweek * 24 + df.index.hour).to_numpy()      # hour of week 0..167
    for k in (1, 2):                                                   # weekly Fourier terms
        f[f"week_sin{k}"] = np.sin(2 * np.pi * k * how / WEEKLY)
        f[f"week_cos{k}"] = np.cos(2 * np.pi * k * how / WEEKLY)
    mu, sd = df.loc[:train_end, EXOG].mean(), df.loc[:train_end, EXOG].std()
    z = (df[EXOG] - mu) / sd
    for c in EXOG:
        f[c] = z[c]                          # same hour: known only AFTER the hour
        f[f"{c}_lag24"] = z[c].shift(DAILY)  # 24 h earlier: known at the origin
    return f


features = make_features(hourly, train_end)
CAL = ["is_weekend", "week_sin1", "week_cos1", "week_sin2", "week_cos2"]
LAG24 = [f"{c}_lag24" for c in EXOG]
FEATURE_SETS = {
    "SARIMAX calendar":                         CAL,
    "SARIMAX calendar + lag-24 measured":       CAL + LAG24,
    "SARIMAX conditional (voltage, reactive)":  CAL + ["Voltage", "Global_reactive_power"],
    "SARIMAX conditional (all measured)":       CAL + EXOG,
}
SARIMAX_REP = "SARIMAX calendar + lag-24 measured"   # full TRUE-forecast feature set (a priori)
print(features.loc[y_grid.index].describe().T.round(2))

# Step 27 - SARIMAX fitting and forecasting functions
ORDER, SEAS = BASE_ORDER, best_seasonal     # base model chosen in Part 4 (by BIC)


def fit_sarimax(cols):
    """Fit SARIMAX on the same 4-week window used in Part 4."""
    X = features.loc[y_grid.index, cols]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(y_grid, exog=X, order=ORDER,
                       seasonal_order=SEAS).fit(disp=False, maxiter=200)


def make_sarimax_forecaster(res, cols, n=len(y_grid)):
    """Fixed parameters; state updated with the latest n hours; exog for the next h hours.
    Calendar and lag-24 values are known at the origin; same-hour measured values are
    NOT, so models using them give conditional forecasts."""
    def forecaster(history, h=HORIZON):
        y_recent = history[TARGET].iloc[-n:].asfreq("h")
        fut_idx = _future_index(history, h)
        fc = (res.apply(y_recent, exog=features.loc[y_recent.index, cols])
                 .get_forecast(h, exog=features.loc[fut_idx, cols]))
        ci = fc.conf_int(alpha=0.05)
        return pd.DataFrame({"mean": fc.predicted_mean.to_numpy(),
                             "lower": ci.iloc[:, 0].to_numpy(),
                             "upper": ci.iloc[:, 1].to_numpy()}, index=fut_idx)
    return forecaster

# Step 28 - Fit and backtest the four SARIMAX models; compare AIC/BIC with the base SARIMA
sarimax_fits, fit_info = {}, []
for name, cols in FEATURE_SETS.items():
    res = fit_sarimax(cols)
    sarimax_fits[name] = res
    results[name] = rolling_origin(hourly, make_sarimax_forecaster(res, cols), origins, name=name)
    fit_info.append({"model": name, "n_exog": len(cols), "AIC": res.aic, "BIC": res.bic,
                     "converged": res.mle_retvals.get("converged", None)})
# Same data, same orders -> AIC/BIC directly comparable with the no-exog SARIMA
fit_info.append({"model": f"{SARIMA_BASE} no exog", "n_exog": 0,
                 "AIC": base_res.aic, "BIC": base_res.bic, "converged": True})
fit_info = pd.DataFrame(fit_info).set_index("model")
fit_info.to_csv(f"{TABLE_DIR}/p5_sarimax_fit_info.csv")
print(fit_info.round(1))

# Step 29 - Coefficients and p-values (which features matter?)
coef_rows = []
for name, res in sarimax_fits.items():
    cols = FEATURE_SETS[name]
    coef_rows.append(pd.DataFrame({"model": name, "feature": cols,
                                   "coef": res.params[cols].to_numpy(),
                                   "p_value": res.pvalues[cols].to_numpy()}))
coef_table = pd.concat(coef_rows, ignore_index=True)
coef_table.to_csv(f"{TABLE_DIR}/p5_sarimax_coefficients.csv", index=False)
print(coef_table.round(3))

# Step 30 - Metrics, with true and conditional forecasts labelled
all_table = metrics_table(results, y_train)
all_table.to_csv(f"{TABLE_DIR}/p5_metrics.csv")
for n in FEATURE_SETS:
    change = 100 * (1 - all_table.loc[n, "RMSE"] / all_table.loc[SARIMA_BASE, "RMSE"])
    print(f"{n:<42s} RMSE {change:+.1f}% vs {SARIMA_BASE}   (positive = better)")
print(all_table.round(3))

# Step 31 - SARIMAX forecast plots
COLORS.update({"SARIMAX calendar": "#eda100",
               "SARIMAX calendar + lag-24 measured": "#2a78d6",
               "SARIMAX conditional (voltage, reactive)": "#1baf7a",
               "SARIMAX conditional (all measured)": "#e34948"})

# 31a. Final 24 hours: true forecasts
plt.figure(figsize=(10, 4.2))
plt.plot(y.loc[last_origin - pd.Timedelta(days=3):], color="black", lw=1.6, label="Actual")
for n in [SARIMA_BASE, "SARIMAX calendar", "SARIMAX calendar + lag-24 measured"]:
    plt.plot(final_fc(n)["mean"], color=color_for(n), lw=1.6, label=n)
plt.axvline(last_origin, color="grey", ls="--")
plt.ylabel("Global active power (kW)"); plt.title("True 24-hour forecasts: SARIMA vs SARIMAX")
plt.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
savefig("p5_sarimax_true_final")

# 31b. True vs conditional (shows the leakage effect)
plt.figure(figsize=(10, 4.2))
plt.plot(y.loc[last_origin - pd.Timedelta(days=1):], color="black", lw=1.6, label="Actual")
for n in ["SARIMAX calendar + lag-24 measured", "SARIMAX conditional (voltage, reactive)",
          "SARIMAX conditional (all measured)"]:
    fc = final_fc(n)
    plt.plot(fc["mean"], color=color_for(n), lw=1.6, label=n)
    plt.fill_between(fc.index, fc["lower"], fc["upper"], color=color_for(n), alpha=0.12)
plt.axvline(last_origin, color="grey", ls="--")
plt.ylabel("Global active power (kW)")
plt.title("True vs conditional forecasts (conditional models use observed future values)")
plt.legend(loc="upper left", bbox_to_anchor=(0, -0.12))
savefig("p5_sarimax_conditional_final")


# ============================================================================================
# Part 6 — Feature-based model (LightGBM)
# ============================================================================================

# Step 32 - Build the ML features
def make_ml_features(df):
    """Features for every hour, using ONLY information available at 00:00 that day.
    Same-hour measured values are also built, but only for the conditional comparison."""
    yy = df[TARGET]
    day = df.index.normalize()                      # forecast origin of each hour
    X = pd.DataFrame(index=df.index)
    # Calendar (known in advance)
    X["hour"] = df.index.hour
    X["dayofweek"] = df.index.dayofweek
    X["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    X["month"] = df.index.month
    doy = df.index.dayofyear.to_numpy()
    X["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    # Lags of the target (all >= 24 h)
    for L in (24, 48, 72, 168, 336):
        X[f"lag_{L}"] = yy.shift(L)
    X["same_hour_mean_7d"] = sum(yy.shift(24 * k) for k in range(1, 8)) / 7
    X["same_hour_mean_4w"] = sum(yy.shift(168 * k) for k in range(1, 5)) / 4

    # Rolling-window statistics of the PREVIOUS day / week
    def prev_day(daily_series):
        return daily_series.shift(1).reindex(day).to_numpy()
    d = yy.resample("D")
    X["prev_day_mean"] = prev_day(d.mean())
    X["prev_day_max"] = prev_day(d.max())
    X["prev_day_std"] = prev_day(d.std())
    X["prev_day_last"] = prev_day(d.last())          # value at 23:00 yesterday
    X["prev_week_mean"] = prev_day(d.mean().rolling(7).mean())
    # Other measured variables: yesterday's values only
    for c in EXOG:
        X[f"{c}_lag24"] = df[c].shift(24)
        X[f"{c}_prev_day_mean"] = prev_day(df[c].resample("D").mean())
    # Same-hour measured values: NOT known at the origin -> conditional only
    for c in EXOG:
        X[f"{c}_same_hour"] = df[c]
    return X


GROUPS = {
    "calendar": ["hour", "dayofweek", "is_weekend", "month", "doy_sin", "doy_cos"],
    "lags": ["lag_24", "lag_48", "lag_72", "lag_168", "lag_336",
             "same_hour_mean_7d", "same_hour_mean_4w"],
    "rolling": ["prev_day_mean", "prev_day_max", "prev_day_std", "prev_day_last",
                "prev_week_mean"],
    "measured (lagged)": [f"{c}_lag24" for c in EXOG] + [f"{c}_prev_day_mean" for c in EXOG],
    "measured (same hour)": [f"{c}_same_hour" for c in EXOG],
}
TRUE_COLS = [c for g, cols in GROUPS.items() if g != "measured (same hour)" for c in cols]

X_all = make_ml_features(hourly)
print(X_all.shape)
print(X_all.loc[origins[0]:origins[0] + pd.Timedelta(hours=2)].T)

# Step 33 - Leakage test: blank out everything from the origin onwards, rebuild the
# features, and check the true-forecast features for that day do not change.
for o in [origins[0], origins[len(origins) // 2], origins[-1]]:
    blanked = hourly.copy()
    blanked.loc[o:, [TARGET] + EXOG] = np.nan
    Xb = make_ml_features(blanked)
    day_idx = pd.date_range(o, periods=HORIZON, freq="h")
    pd.testing.assert_frame_equal(X_all.loc[day_idx, TRUE_COLS], Xb.loc[day_idx, TRUE_COLS])
    needs_future = Xb.loc[day_idx, GROUPS["measured (same hour)"]].isna().all().all()
    print(o.date(), "| true-forecast features unchanged: OK",
          "| same-hour features need future data:", needs_future)

# Step 34 - LightGBM training functions (point forecast + quantile interval models)
import lightgbm as lgb

VAL_DAYS = 28    # last 4 weeks of training used only to choose the number of trees
LGB_PARAMS = dict(n_estimators=3000, learning_rate=0.03, num_leaves=31,
                  min_child_samples=50, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1)

y_all = hourly[TARGET]
usable = X_all[TRUE_COLS].notna().all(axis=1) & ~hourly["imputed"]   # no imputed targets
train_mask = usable & (X_all.index <= train_end)
val_start = train_end - pd.Timedelta(days=VAL_DAYS) + pd.Timedelta(hours=1)
fit_mask = train_mask & (X_all.index < val_start)
val_mask = train_mask & (X_all.index >= val_start)
test_idx = hourly.loc[test_start:].index
print(f"train rows {train_mask.sum()} (fit {fit_mask.sum()} + early-stopping val "
      f"{val_mask.sum()}), test rows {len(test_idx)}")


def fit_lgb(cols, objective="regression", alpha=None):
    """1) fit on training minus validation weeks, early-stop on the validation weeks;
       2) refit on ALL training data with the chosen number of trees."""
    params = dict(LGB_PARAMS, objective=objective)
    if alpha is not None:
        params["alpha"] = alpha
    probe = lgb.LGBMRegressor(**params).fit(
        X_all.loc[fit_mask, cols], y_all[fit_mask],
        eval_set=[(X_all.loc[val_mask, cols], y_all[val_mask])],
        callbacks=[lgb.early_stopping(100, verbose=False)])
    best_n = max(probe.best_iteration_, 50)
    final = lgb.LGBMRegressor(**dict(params, n_estimators=best_n)).fit(
        X_all.loc[train_mask, cols], y_all[train_mask])
    return final, best_n


def lgb_backtest(cols, name):
    """Point forecast (squared error) + 2.5% / 97.5% quantile models for the 95% interval.
    All features are known at each midnight origin, so the whole test period is predicted
    in one call and each prediction is still a genuine 24-hour-ahead forecast."""
    t0 = time.time()
    m, n_trees = fit_lgb(cols)
    lo, _ = fit_lgb(cols, "quantile", 0.025)
    hi, _ = fit_lgb(cols, "quantile", 0.975)
    Xt = X_all.loc[test_idx, cols]
    mean, lower, upper = m.predict(Xt), lo.predict(Xt), hi.predict(Xt)
    lower, upper = np.minimum(lower, mean), np.maximum(upper, mean)   # no quantile crossing
    RUNTIME[name] = time.time() - t0
    bt = pd.DataFrame({"mean": mean, "lower": lower, "upper": upper,
                       "actual": y_all.loc[test_idx].to_numpy(),
                       "origin": test_idx.normalize()}, index=test_idx)
    return bt, m, n_trees

# Step 35 - Feature-group ablation: add one group at a time
ABLATION = {
    "LightGBM calendar": GROUPS["calendar"],
    "LightGBM + lags": GROUPS["calendar"] + GROUPS["lags"],
    "LightGBM + rolling": GROUPS["calendar"] + GROUPS["lags"] + GROUPS["rolling"],
    "LightGBM + measured (lagged)": TRUE_COLS,
    "LightGBM conditional (+ same-hour measured)": TRUE_COLS + GROUPS["measured (same hour)"],
}
FINAL_ML = "LightGBM + measured (lagged)"   # full TRUE-forecast feature set (a priori)
lgb_models, ablation_rows = {}, []
for name, cols in ABLATION.items():
    bt, model, n_trees = lgb_backtest(cols, name)
    results[name], lgb_models[name] = bt, model
    row = evaluate(bt, y_train)
    ablation_rows.append({"model": name, "n_features": len(cols), "n_trees": n_trees,
                          "RMSE": row["RMSE"], "MAE": row["MAE"],
                          "Coverage_95": row["Coverage_95"], "seconds": RUNTIME[name]})
    print(f"{name:<45s} RMSE {row['RMSE']:.3f}  ({RUNTIME[name]:.0f}s)")
ablation = pd.DataFrame(ablation_rows).set_index("model")
ablation.to_csv(f"{TABLE_DIR}/p6_lightgbm_ablation.csv")
print(ablation.round(3))

# Step 36 - Feature importance (gain) by feature and by feature group
model = lgb_models[FINAL_ML]
imp = pd.Series(model.booster_.feature_importance(importance_type="gain"), index=TRUE_COLS)
imp = 100 * imp / imp.sum()                     # % of total gain
group_of = {c: g for g, cols in GROUPS.items() for c in cols}
group_imp = imp.groupby(imp.index.map(group_of)).sum().sort_values()
group_imp.to_csv(f"{TABLE_DIR}/p6_group_importance.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [2, 1]})
imp.sort_values().tail(15).plot.barh(ax=axes[0], color="#e87ba4")
axes[0].set_xlabel("% of total gain"); axes[0].set_title("Top 15 features (gain)")
group_imp.plot.barh(ax=axes[1], color="#e87ba4")
axes[1].set_xlabel("% of total gain"); axes[1].set_title("Importance by feature group")
plt.tight_layout()
savefig("p6_lightgbm_importance")
print(group_imp.round(1))

# Step 37 - Metrics table including LightGBM
all_table = metrics_table(results, y_train)
all_table.to_csv(f"{TABLE_DIR}/p6_metrics.csv")
for n in [SARIMA_BASE, STRONGEST]:
    ch = 100 * (1 - all_table.loc[FINAL_ML, "RMSE"] / all_table.loc[n, "RMSE"])
    print(f"{FINAL_ML}: RMSE {ch:+.1f}% vs {n}   (positive = LightGBM better)")
print(all_table.round(3))

# Step 38 - LightGBM plots
# 38a. Final 24 hours with the quantile interval, vs SARIMA
fc_ml, fc_sar = final_fc(FINAL_ML), final_fc(SARIMA_BASE)
plt.figure(figsize=(10, 4.2))
plt.plot(y.loc[last_origin - pd.Timedelta(days=3):], color="black", lw=1.6, label="Actual")
plt.fill_between(fc_ml.index, fc_ml["lower"], fc_ml["upper"], color=color_for(FINAL_ML),
                 alpha=0.2, label="LightGBM 95% quantile interval")
plt.plot(fc_ml["mean"], color=color_for(FINAL_ML), lw=1.8, label="LightGBM")
plt.plot(fc_sar["mean"], color=color_for(SARIMA_BASE), lw=1.4, ls="--", label=SARIMA_BASE)
plt.axvline(last_origin, color="grey", ls="--")
plt.ylabel("Global active power (kW)"); plt.title("LightGBM: final 24-hour forecast")
plt.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
savefig("p6_lightgbm_final")

# 38b. Ablation: RMSE as feature groups are added
plt.figure(figsize=(7, 3.5))
plt.barh(ablation.index[::-1], ablation["RMSE"][::-1], color="#e87ba4")
plt.axvline(all_table.loc[SARIMA_BASE, "RMSE"], color=color_for(SARIMA_BASE), ls="--",
            label=SARIMA_BASE)
plt.axvline(all_table.loc[STRONGEST, "RMSE"], color=color_for(STRONGEST), ls=":",
            label=STRONGEST)
plt.xlabel("RMSE (kW)"); plt.title("LightGBM: adding feature groups"); plt.legend(fontsize=8)
savefig("p6_lightgbm_ablation")


# ============================================================================================
# Part 7 — Time-series foundation model (Chronos-2)
# ============================================================================================

# Step 39 - Load Chronos-2
import torch
from chronos import Chronos2Pipeline

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
chronos = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=DEVICE)
RUNTIME["Chronos-2 model loading"] = time.time() - t0
print("Chronos-2 loaded on", DEVICE)

CONTEXT_HOURS = 2048          # ~12 weeks of history given to the model at each origin
Q_LO, Q_HI = 0.025, 0.975     # 95% interval from the model's quantiles

# Step 40 - Chronos-2 forecasting functions
def calendar_frame(idx):
    """Known-future covariates: weekend flag and weekly Fourier terms."""
    how = idx.dayofweek * 24 + idx.hour
    return pd.DataFrame({"is_weekend": (idx.dayofweek >= 5).astype(float),
                         "week_sin": np.sin(2 * np.pi * how / WEEKLY),
                         "week_cos": np.cos(2 * np.pi * how / WEEKLY)})


def chronos_frames(origin, covariates=False):
    """Context (history up to the origin) and, optionally, future covariates.
    Measured variables are given as PAST-only covariates (in the context, not the future),
    so the forecast stays a true forecast. Calendar covariates are known in advance."""
    hist = hourly.loc[origin - pd.Timedelta(hours=CONTEXT_HOURS):origin - pd.Timedelta(hours=1)]
    ctx = pd.DataFrame({"id": "household", "timestamp": hist.index,
                        "target": hist[TARGET].to_numpy()})
    if not covariates:
        return ctx, None
    for c in EXOG:
        ctx[c] = hist[c].to_numpy()
    ctx = pd.concat([ctx, calendar_frame(hist.index)], axis=1)
    fut_idx = pd.date_range(origin, periods=HORIZON, freq="h")
    fut = pd.concat([pd.DataFrame({"id": "household", "timestamp": fut_idx}),
                     calendar_frame(fut_idx)], axis=1)
    return ctx, fut


def _quantile_col(pred, q):
    """Find the output column holding quantile q (columns are named like '0.025')."""
    for c in pred.columns:
        try:
            if abs(float(c) - q) < 1e-9:
                return c
        except (TypeError, ValueError):
            continue
    raise KeyError(f"quantile {q} not in {list(pred.columns)}")


def chronos_backtest(name, covariates=False):
    """One zero-shot 24-hour forecast per origin (separate calls -> no leakage)."""
    t0 = time.time()
    pieces = []
    for o in origins:
        ctx, fut = chronos_frames(o, covariates)
        pred = chronos.predict_df(ctx, future_df=fut, prediction_length=HORIZON,
                                  quantile_levels=[Q_LO, 0.5, Q_HI], id_column="id",
                                  timestamp_column="timestamp", target="target")
        idx = pd.DatetimeIndex(pred["timestamp"])
        pieces.append(pd.DataFrame({"mean": pred["predictions"].to_numpy(),
                                    "lower": pred[_quantile_col(pred, Q_LO)].to_numpy(),
                                    "upper": pred[_quantile_col(pred, Q_HI)].to_numpy(),
                                    "actual": hourly.loc[idx, TARGET].to_numpy(),
                                    "origin": o}, index=idx))
    RUNTIME[name] = time.time() - t0
    return pd.concat(pieces)

# Step 41 - Run Chronos-2 univariate and with covariates (both true forecasts)
CHRONOS_REP = "Chronos-2"                    # plain zero-shot use (a priori representative)
results["Chronos-2"] = chronos_backtest("Chronos-2", covariates=False)
results["Chronos-2 + covariates"] = chronos_backtest("Chronos-2 + covariates", covariates=True)
chronos_table = metrics_table({k: results[k] for k in ["Chronos-2", "Chronos-2 + covariates"]},
                              y_train)
chronos_table.to_csv(f"{TABLE_DIR}/p7_chronos_metrics.csv")
print(chronos_table.round(3))

# Step 42 - Chronos-2 plots
plt.figure(figsize=(10, 4.2))
plt.plot(y.loc[last_origin - pd.Timedelta(days=3):], color="black", lw=1.6, label="Actual")
fc = final_fc("Chronos-2")
plt.fill_between(fc.index, fc["lower"], fc["upper"], color=color_for("Chronos-2"), alpha=0.2,
                 label="Chronos-2 95% interval")
plt.plot(fc["mean"], color=color_for("Chronos-2"), lw=1.8, label="Chronos-2")
plt.plot(final_fc("Chronos-2 + covariates")["mean"], color="#e34948", lw=1.4,
         label="Chronos-2 + covariates")
plt.plot(final_fc(SARIMA_BASE)["mean"], color=color_for(SARIMA_BASE), lw=1.3, ls="--",
         label=SARIMA_BASE)
plt.axvline(last_origin, color="grey", ls="--")
plt.ylabel("Global active power (kW)"); plt.title("Chronos-2: final 24-hour forecast")
plt.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
savefig("p7_chronos_final")

plt.figure(figsize=(11, 4))
plt.plot(test[TARGET], color="black", lw=1.4, label="Actual")
plt.plot(results["Chronos-2"]["mean"], color=color_for("Chronos-2"), lw=1.2, label="Chronos-2")
plt.plot(results[SARIMA_BASE]["mean"], color=color_for(SARIMA_BASE), lw=1.0, alpha=0.8,
         label=SARIMA_BASE)
plt.ylabel("kW"); plt.title("Chronos-2 rolling 24-hour forecasts over the test period")
plt.legend()
savefig("p7_chronos_backtest")


# ============================================================================================
# Part 8 — Evaluation of all models
# ============================================================================================

# Step 43 - Final metrics table for every model, with skill vs the strongest benchmark
final_table = metrics_table(results, y_train)
final_table["RMSE skill vs benchmark (%)"] = 100 * (1 - final_table["RMSE"]
                                                    / final_table.loc[STRONGEST, "RMSE"])
final_table["MAE skill vs benchmark (%)"] = 100 * (1 - final_table["MAE"]
                                                   / final_table.loc[STRONGEST, "MAE"])
final_table["runtime (s)"] = pd.Series(RUNTIME)
final_table.to_csv(f"{TABLE_DIR}/p8_final_metrics_all_models.csv")

TRUE_MODELS = [n for n in final_table.index if "conditional" not in n.lower()]
# One representative per model family, chosen BEFORE looking at test results
# (the simplest justified SARIMA, the full true-forecast feature sets, plain zero-shot Chronos)
REPS = {"Benchmark": STRONGEST, "SARIMA": SARIMA_BASE, "SARIMAX": SARIMAX_REP,
        "LightGBM": FINAL_ML, "Foundation": CHRONOS_REP}
print("Strongest benchmark:", STRONGEST, "| representatives:", REPS)
print(final_table.round(3))

# Step 43b - Are the scores affected by imputed hours in the test period?
# Filled values are not real measurements, so the models are re-scored on observed hours only.
observed = ~hourly["imputed"]
n_imp = int(hourly.loc[test_start:, "imputed"].sum())
print(f"Imputed hours in the test period: {n_imp} of {len(test)}")
if n_imp:
    obs_only = pd.DataFrame({n: evaluate(bt[observed.reindex(bt.index).to_numpy()], y_train)
                             for n, bt in results.items()}).T
    imputed_check = pd.DataFrame({"RMSE (all hours)": final_table["RMSE"],
                                  "RMSE (observed hours only)": obs_only["RMSE"]})
    imputed_check["difference"] = imputed_check.iloc[:, 1] - imputed_check.iloc[:, 0]
    imputed_check.to_csv(f"{TABLE_DIR}/p8_metrics_observed_hours_only.csv")
    print(imputed_check.round(3).to_string())

# Step 44 - Diebold-Mariano tests: is the accuracy difference statistically significant?
def diebold_mariano(actual, f1, f2, h=HORIZON):
    """H0: equal expected squared error. Negative statistic -> model 1 more accurate.
    Multi-step errors are autocorrelated, so the variance uses Newey-West (Bartlett)
    weights up to lag h-1, plus the Harvey-Leybourne-Newbold small-sample correction."""
    d = np.asarray((actual - f1) ** 2 - (actual - f2) ** 2, float)
    n, dbar = len(d), d.mean()
    dc = d - dbar
    lrv = np.sum(dc * dc) / n
    for k in range(1, h):
        lrv += 2 * (1 - k / h) * np.sum(dc[k:] * dc[:-k]) / n
    dm = dbar / np.sqrt(lrv / n)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return dm, 2 * stats.t.sf(abs(dm), df=n - 1)


common = results[STRONGEST].index.sort_values()
actual = hourly.loc[common, TARGET].to_numpy()
dm_rows = []
for m in TRUE_MODELS:
    for ref in dict.fromkeys([STRONGEST, SARIMA_BASE]):
        if m == ref:
            continue
        stat, p = diebold_mariano(actual, results[m]["mean"].loc[common].to_numpy(),
                                  results[ref]["mean"].loc[common].to_numpy())
        dm_rows.append({"model": m, "compared with": ref, "DM stat": stat, "p-value": p,
                        "significantly better (5%)": bool(stat < 0 and p < 0.05),
                        "significantly worse (5%)": bool(stat > 0 and p < 0.05)})
dm_table = pd.DataFrame(dm_rows)
dm_table.to_csv(f"{TABLE_DIR}/p8_diebold_mariano.csv", index=False)
print(dm_table.round(3))

# Step 44b - Do the covariates significantly improve Chronos-2?
stat, p = diebold_mariano(actual,
                          results["Chronos-2 + covariates"]["mean"].loc[common].to_numpy(),
                          results["Chronos-2"]["mean"].loc[common].to_numpy())
pd.Series({"DM stat": stat, "p-value": p}).to_csv(f"{TABLE_DIR}/p8_dm_chronos_covariates.csv")
print(f"Chronos-2 + covariates vs Chronos-2: DM = {stat:.3f}, p = {p:.3f}")

# Step 45 - THE FINAL PLOT: every model's forecast for the final 24 hours
names = list(final_table.index)
ncols = 3
nrows = int(np.ceil(len(names) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.7 * nrows), sharex=True, sharey=True)
context = y.loc[last_origin - pd.Timedelta(days=1):]
for ax, n in zip(axes.flat, names):
    fc = final_fc(n)
    ax.plot(context, color="black", lw=1.1)
    ax.fill_between(fc.index, fc["lower"], fc["upper"], color=color_for(n), alpha=0.2)
    ax.plot(fc["mean"], color=color_for(n), lw=1.6)
    ax.axvline(last_origin, color="grey", ls="--", lw=0.8)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    tag = " [conditional]" if "conditional" in n.lower() else ""
    ax.set_title(f"{n}{tag}\nRMSE {final_table.loc[n, 'RMSE']:.3f}", fontsize=8, loc="left")
for ax in axes.flat[len(names):]:
    ax.set_visible(False)
for ax in axes[:, 0]:
    ax.set_ylabel("kW")
fig.suptitle("All models: forecast for the final 24 hours (black = actual, band = 95% interval;"
             " RMSE over all 14 test days)", x=0.01, ha="left")
plt.tight_layout()
savefig("p8_all_models_final_24h")

# Step 46 - One model per family: final 24 hours and the whole 14-day test period
rep_names = list(dict.fromkeys(REPS.values()))
fig, axes = plt.subplots(2, 1, figsize=(12, 8))
axes[0].plot(y.loc[last_origin - pd.Timedelta(days=2):], color="black", lw=1.6, label="Actual")
axes[1].plot(test[TARGET], color="black", lw=1.4, label="Actual")
for n in rep_names:
    axes[0].plot(final_fc(n)["mean"], color=color_for(n), lw=1.6, label=n)
    axes[1].plot(results[n]["mean"].sort_index(), color=color_for(n), lw=1.0, alpha=0.85,
                 label=n)
axes[0].axvline(last_origin, color="grey", ls="--")
axes[0].set_title("Final 24-hour forecast, one model per family", loc="left")
axes[1].set_title("Rolling 24-hour forecasts over the 14-day test period", loc="left")
for ax in axes:
    ax.set_ylabel("Global active power (kW)")
axes[1].legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.08))
plt.tight_layout()
savefig("p8_family_comparison")

# Step 47 - Where do errors occur? By hour ahead and by test day.
# Every origin is at 00:00, so "hours ahead" and "hour of day" are the same thing here.
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
by_day = {}
for n in rep_names:
    bt = results[n]
    err = (bt["actual"] - bt["mean"]).abs()
    axes[0].plot(range(1, 25), err.groupby(bt.index.hour).mean().to_numpy(),
                 color=color_for(n), lw=1.6, marker="o", ms=3, label=n)
    by_day[n] = np.sqrt(((bt["actual"] - bt["mean"]) ** 2).groupby(bt["origin"]).mean())
    axes[1].plot(by_day[n].index, by_day[n].to_numpy(), color=color_for(n), lw=1.4, marker="o",
                 ms=3, label=n)
axes[0].set_xlabel("Hours ahead (= hour of day + 1)"); axes[0].set_ylabel("MAE (kW)")
axes[0].set_title("Error by forecast step", loc="left")
axes[1].set_ylabel("RMSE (kW)"); axes[1].set_title("Error by test day", loc="left")
axes[1].tick_params(axis="x", rotation=45)
axes[1].legend(fontsize=8)
plt.tight_layout()
savefig("p8_error_by_step_and_day")
pd.DataFrame(by_day).round(3).to_csv(f"{TABLE_DIR}/p8_rmse_by_test_day.csv")
print(pd.DataFrame(by_day).round(3))

# Step 47b - Forecast error (RMSE) on each test day as a line graph, weekends shaded
day_table = pd.DataFrame(by_day)                      # rows = test days, columns = models
x = np.arange(len(day_table))

fig, ax = plt.subplots(figsize=(12, 4.5))
for j, d in enumerate(day_table.index):               # shade Saturdays and Sundays
    if d.dayofweek >= 5:
        ax.axvspan(j - 0.5, j + 0.5, color="#f1efe8", zorder=0)
for model in day_table.columns:
    ax.plot(x, day_table[model].to_numpy(), color=color_for(model), lw=1.8,
            marker="o", ms=4, label=model)
ax.set_xticks(x, [f"{d:%a %d %b}" for d in day_table.index], rotation=45, ha="right")
ax.set_xlim(-0.5, len(day_table) - 0.5)
ax.set_ylabel("RMSE of the 24-hour forecast (kW)")
ax.set_title("Forecast error on each test day (weekends shaded)", loc="left")
ax.legend(ncol=3, fontsize=8, loc="upper left")
plt.tight_layout()
savefig("p8_rmse_by_test_day_line")

# Step 48 - Error diagnostics for each family's model: errors over time, distribution, ACF
fig, axes = plt.subplots(len(rep_names), 3, figsize=(13, 2.6 * len(rep_names)))
diag_rows = []
for row, n in zip(axes, rep_names):
    bt = results[n].sort_index()
    e = bt["actual"] - bt["mean"]
    row[0].plot(e.index, e.to_numpy(), color=color_for(n), lw=0.8)
    row[0].axhline(0, color="grey", lw=0.8); row[0].set_title(f"{n}: errors", loc="left",
                                                              fontsize=9)
    row[1].hist(e, bins=40, color=color_for(n), alpha=0.8)
    row[1].set_title("Error distribution", loc="left", fontsize=9)
    ev = e.to_numpy() - e.mean()
    acf = [1.0] + [np.sum(ev[k:] * ev[:-k]) / np.sum(ev * ev) for k in range(1, 49)]
    row[2].bar(range(49), acf, color=color_for(n), width=0.8)
    row[2].axhline(1.96 / np.sqrt(len(ev)), color="grey", ls="--", lw=0.8)
    row[2].axhline(-1.96 / np.sqrt(len(ev)), color="grey", ls="--", lw=0.8)
    row[2].set_title("ACF of forecast errors", loc="left", fontsize=9)
    diag_rows.append({"model": n, "mean error (bias)": e.mean(), "median error": e.median(),
                      "skewness": stats.skew(e), "excess kurtosis": stats.kurtosis(e),
                      "share under-forecast": (e > 0).mean()})
axes[-1, 0].set_xlabel("Time"); axes[-1, 1].set_xlabel("Actual - forecast (kW)")
axes[-1, 2].set_xlabel("Lag (hours)")
plt.tight_layout()
savefig("p8_error_diagnostics")
diag_table = pd.DataFrame(diag_rows).set_index("model")
diag_table.to_csv(f"{TABLE_DIR}/p8_error_diagnostics.csv")
print(diag_table.round(3))

# Step 49 - Interval calibration: coverage of the 95% intervals (target 0.95) and width
cal = final_table.loc[TRUE_MODELS, ["Coverage_95", "Interval_width"]].sort_values("Coverage_95")
fig, axes = plt.subplots(1, 2, figsize=(12, 0.35 * len(cal) + 1.5), sharey=True)
axes[0].barh(cal.index, cal["Coverage_95"], color=[color_for(n) for n in cal.index])
axes[0].axvline(0.95, color="black", ls="--", label="target 0.95")
axes[0].set_xlim(min(0.5, cal["Coverage_95"].min() - 0.05), 1.0); axes[0].set_xlabel("Coverage of 95% interval"); axes[0].legend()
axes[1].barh(cal.index, cal["Interval_width"], color=[color_for(n) for n in cal.index])
axes[1].set_xlabel("Mean interval width (kW)")
plt.tight_layout()
savefig("p8_interval_calibration")

# Step 50 - Computational cost
cost = pd.Series(RUNTIME, name="seconds").sort_values(ascending=False)
cost.to_csv(f"{TABLE_DIR}/p8_runtime.csv")
print(cost.round(1))


# ============================================================================================
# Part 9 — Evidence for the six questions
# ============================================================================================

# Step 51 - Print the evidence behind each question
cols_main = ["MAE", "RMSE", "MASE", "Coverage_95", "Interval_width",
             "RMSE skill vs benchmark (%)", "forecast type"]


def section(title):
    print("\n" + "=" * 90 + f"\n{title}\n" + "=" * 90)


section("Q1  Strongest benchmark")
print(final_table.loc[list(BENCHMARKS), cols_main].sort_values("RMSE").round(3).to_string())

section("Q2  SARIMA / SARIMAX vs the strongest benchmark")
sar = [n for n in final_table.index if n.startswith("SARIMA")]
print(final_table.loc[sar + [STRONGEST], cols_main].round(3).to_string())
print("\nLjung-Box on SARIMA residuals:\n", lb_table.round(3).to_string())
print("\nDiebold-Mariano:\n", dm_table[dm_table["model"].isin(sar)].round(3).to_string())

section("Q3  LightGBM feature groups")
print(ablation.round(3).to_string())
print("\nImportance by group (% of gain):\n", group_imp.round(1).to_string())

section("Q4  Foundation model vs the others")
fam = list(dict.fromkeys(list(REPS.values()) + ["Chronos-2 + covariates"]))
print(final_table.loc[fam, cols_main + ["runtime (s)"]].round(3).to_string())
print("\nDiebold-Mariano:\n",
      dm_table[dm_table["model"].str.startswith("Chronos")].round(3).to_string())

section("Q5  Which variables are known at the forecast origin?")
availability = pd.DataFrame([
    ["Calendar (hour, day of week, weekend, season)", "yes", "fixed in advance"],
    ["Target lags >= 24 h, previous-day/week statistics", "yes", "observed before 00:00"],
    ["Voltage / intensity / reactive power, 24 h earlier", "yes", "observed before 00:00"],
    ["Voltage / intensity / reactive power, same hour", "NO", "observed only after the hour"],
    ["Target lag 1 h (for hours 2-24 of the day)", "NO", "not observed at 00:00"],
], columns=["variable", "known at origin?", "why"])
print(availability.to_string(index=False))
print("\n", final_table[cols_main].round(3).to_string())

section("Q6  Decision table (one model per family)")
decision = final_table.loc[rep_names, ["RMSE", "MAE", "Coverage_95", "Interval_width",
                                       "runtime (s)"]].copy()
decision["interval method"] = ["normal theory" if n in BENCHMARKS else
                               "state-space (normal)" if n.startswith("SARIMA") else
                               "quantile regression" if n.startswith("LightGBM") else
                               "model quantiles" for n in decision.index]
decision["trained on this data?"] = ["no (pretrained, 120M parameters)" if n.startswith("Chronos")
                                     else "yes" for n in decision.index]
# Cost of choosing the model (SARIMA/SARIMAX grid search) or loading it (Chronos-2)
decision["selection / loading time (s)"] = [
    RUNTIME.get("SARIMA grid search (147 fits)", np.nan) if n.startswith("SARIMA")
    else RUNTIME.get("Chronos-2 model loading", np.nan) if n.startswith("Chronos")
    else 0.0 for n in decision.index]
decision.to_csv(f"{TABLE_DIR}/p9_decision_table.csv")
print(decision.round(3).to_string())

# Step 51b - Pairwise comparisons between the main models (evidence for Q4 and Q6)
COMPARE = list(dict.fromkeys(list(REPS.values()) + ["Chronos-2 + covariates", "LightGBM calendar"]))
COMPARE = [m for m in COMPARE if m in results]
rmse_main = final_table.loc[COMPARE, "RMSE"]

# % RMSE reduction of the ROW model relative to the COLUMN model (positive = row is better)
reduction = pd.DataFrame({ref: 100 * (1 - rmse_main / rmse_main[ref]) for ref in COMPARE})

# Diebold-Mariano p-values for every pair (the test is symmetric, so the table is too)
dm_p = pd.DataFrame(np.nan, index=COMPARE, columns=COMPARE)
for a in COMPARE:
    for b in COMPARE:
        if a != b:
            dm_p.loc[a, b] = diebold_mariano(actual, results[a]["mean"].loc[common].to_numpy(),
                                             results[b]["mean"].loc[common].to_numpy())[1]

reduction.round(1).to_csv(f"{TABLE_DIR}/p9_pairwise_rmse_reduction.csv")
dm_p.round(3).to_csv(f"{TABLE_DIR}/p9_pairwise_dm_pvalues.csv")
print("% RMSE reduction (row vs column; positive = row model better):\n", reduction.round(1).to_string())
print("\nDiebold-Mariano p-values (below 0.05 = significant difference):\n", dm_p.round(3).to_string())


# ============================================================================================
# Part 10 — Export figures and tables for the report
# ============================================================================================

# Step 52 - Zip all figures and tables (and download them when running in Colab)
os.makedirs("report_outputs", exist_ok=True)
for d in (FIG_DIR, TABLE_DIR):
    shutil.copytree(d, f"report_outputs/{d}", dirs_exist_ok=True)
archive = shutil.make_archive("report_outputs", "zip", "report_outputs")
print(archive, "|", len(os.listdir(FIG_DIR)), "figures,", len(os.listdir(TABLE_DIR)), "tables")
try:
    from google.colab import files
    files.download(archive)
except Exception:      # not running inside a Colab notebook
    pass


# ============================================================================================
# Part 11 — Repository files
# ============================================================================================

# Step 53 - Write requirements.txt and a README.md for the GitHub repository.
# Edit the placeholders (<...>) before committing.
with open("requirements.txt", "w") as f:
    f.write("\n".join(["numpy", "pandas", "scipy", "matplotlib", "statsmodels>=0.14",
                       "joblib", "scikit-learn", "lightgbm", "torch", "chronos-forecasting>=2.0"]) + "\n")

readme = f"""# Household Electricity Demand Forecasting

Module 7PAM2032 - Assignment 2: Time Series Coding Case Study. Author: <your name>

24-hour-ahead forecasts of hourly household electricity demand with benchmark, SARIMA/SARIMAX,
LightGBM and Chronos-2 models.

## Data
[UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption):
one household in Sceaux (France), one-minute readings, Dec 2006 - Nov 2010.
The notebook downloads it automatically.

## How to run
**Option 1 - notebook (Colab):** open `forecasting_assignment.ipynb` in Google Colab and
choose *Runtime -> Run all*. The notebook shows every step with its output.

**Option 2 - pipeline script:** runs the same code end to end and saves all outputs.
```bash
git clone <repo-url>
cd <repo-folder>
pip install -r requirements.txt
python run_pipeline.py                # uses the cached SARIMA grid search if present
python run_pipeline.py --rerun-grid   # repeats the 147-model grid search (about 1 hour)
```
The SARIMA grid search is slow, so its results are cached in
`tables/p4_sarima_grid_search.csv` and `tables/p4_sarima_grid_search_seconds.txt` (in the notebook, set `RERUN_GRID = True` in Step 17 to
repeat it). A GPU makes the Chronos-2 step faster but is not required.

## Forecasting problem
| Item | Choice |
|---|---|
| Target | hourly mean `Global_active_power` (kW) |
| Horizon | {HORIZON} hours |
| Test period | last {TEST_DAYS} days, rolling origin at 00:00 each day |
| Metrics | MAE, RMSE, MAPE, sMAPE, MASE, 95% interval coverage and width |

## Notebook structure
| Part | Content |
|---|---|
| 1 | Data preparation, EDA, decomposition, stationarity tests |
| 2 | Problem definition |
| 3 | Benchmarks (mean, naive, seasonal naive daily/weekly, drift) |
| 4 | SARIMA with AIC grid search and residual diagnostics |
| 5 | SARIMAX with measured variables and calendar features |
| 6 | LightGBM with feature-group ablation |
| 7 | Chronos-2 foundation model |
| 8 | Evaluation of all models |
| 9 | Evidence for the assignment questions |
| 10-11 | Exported outputs and repository files |

## Outputs
- `figures/` - every figure used in the report
- `tables/` - every table and number used in the report

## Repository layout
```
forecasting_assignment.ipynb   # step-by-step analysis with outputs
run_pipeline.py                # the same analysis as one runnable script
requirements.txt
README.md
figures/
tables/
```
"""
with open("README.md", "w") as f:
    f.write(readme)
print(readme)

print("\nPipeline finished. Figures in figures/, tables in tables/.")
