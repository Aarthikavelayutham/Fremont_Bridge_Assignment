import nbformat as nbf
from pathlib import Path

ROOT = Path("/Users/aarthi/.gemini/antigravity/scratch/fremont_bridge_analysis")

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell("""# Fremont Bridge Daily Crossings Forecast (December 1–7, 2026)

**Task 2 Objective:** Forecast daily `Total` crossings for **December 1–7, 2026** from a **November 30, 2026** forecast origin using strictly univariate historical observations of the `Total` column (`<= 2026-11-30`), and benchmark candidate statistical models against a 7-day seasonal naive baseline (`Forecast(t) = Actual(t - 7)`).

**Strict Leakage & Feature Controls:**
- Only the `Total` column is retained (`West` and `East` sidewalk columns are excluded immediately at ingestion).
- All training, cleaning, parameter estimation, rolling-origin validation, and forecasting strictly use data at or before `2026-11-30 23:00:00`.
"""))

cells.append(nbf.v4.new_code_cell("""import warnings
warnings.filterwarnings("ignore")

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
})

ROOT = Path("/Users/aarthi/.gemini/antigravity/scratch/fremont_bridge_analysis")
DATA_PATH = ROOT / "data" / "Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter_20261214.csv"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"
FIG_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)
print("Environment initialized.")"""))

cells.append(nbf.v4.new_markdown_cell("""## 1. Data Preparation & Leakage Audit (`Total` Column Only)

We load only `Date` and `Fremont Bridge Sidewalks, south of N 34th St Total`, verify timestamp bounds (`<= 2026-11-30`), inspect timezone/DST behaviour (`America/Los_Angeles` local clock), and audit incomplete days, duplicates, and zero-count outages before daily aggregation."""))

cells.append(nbf.v4.new_code_cell("""TOTAL_COL = "Fremont Bridge Sidewalks, south of N 34th St Total"
raw = pd.read_csv(DATA_PATH, usecols=["Date", TOTAL_COL], dtype=str)

# Assert strictly univariate Total column only
assert list(raw.columns) == ["Date", TOTAL_COL]

raw["dt"] = pd.to_datetime(raw["Date"], format="%m/%d/%Y %I:%M:%S %p")
raw["total"] = pd.to_numeric(raw[TOTAL_COL].str.replace(",", "", regex=False), errors="coerce")

# Hard leakage guard: restrict strictly to <= 2026-11-30 23:59:59
assert raw["dt"].max() <= pd.Timestamp("2026-11-30 23:59:59"), "Post-Nov 2026 rows found!"
raw = raw[raw["dt"] <= "2026-11-30 23:59:59"].sort_values("dt").reset_index(drop=True)

print(f"Loaded rows: {len(raw):,} | Range: {raw['dt'].min()} to {raw['dt'].max()}")
print(f"Duplicate timestamps: {raw['dt'].duplicated().sum()}")

# Complete calendar days start 2012-10-03 (2012-10-02 has only 11 hours: 13:00-23:00)
hourly = raw[raw["dt"] >= "2012-10-03 00:00:00"].copy()
expected_grid = pd.date_range("2012-10-03 00:00:00", "2026-11-30 23:00:00", freq="h")
assert len(hourly) == len(expected_grid) and (hourly["dt"].values == expected_grid.values).all()
print(f"Complete calendar-day hourly grid (2012-10-03 to 2026-11-30): {len(hourly):,} hours, 0 missing timestamps.")

# Audit nulls, DST, zero-runs, and duplicate 24h vectors
hourly["date"] = hourly["dt"].dt.floor("D")
hourly["hour"] = hourly["dt"].dt.hour

null_by_day = hourly[hourly["total"].isna()].groupby("date").size()
dst_spring = null_by_day[null_by_day == 1]
non_dst_null_days = null_by_day[null_by_day > 1]
print(f"Spring-forward DST 02:00 NaN days (1 missing hr each): {len(dst_spring)}")
print("Non-DST incomplete days with >1 null hour:")
print(non_dst_null_days)

# Consecutive zero-total runs >= 6 hours
is_zero = hourly["total"] == 0
zero_grp = (is_zero != is_zero.shift()).cumsum()
zero_runs = hourly[is_zero].groupby(zero_grp).agg(
    start=("dt", "min"), end=("dt", "max"), hours=("dt", "size")
)
print("\\nConsecutive zero-total runs >= 6 hours:")
print(zero_runs[zero_runs["hours"] >= 6].to_string(index=False))

# Duplicate 24-hour Total profiles
piv = hourly.pivot(index="date", columns="hour", values="total")
nonzero_piv = piv[piv.sum(axis=1) > 0]
dup_days = nonzero_piv[nonzero_piv.duplicated(keep=False)]
print("\\nDuplicate non-zero 24h Total profiles:")
print(dup_days.sum(axis=1))

# Daily aggregation (sum valid hours without zero-filling DST single-hour NaNs)
daily = hourly.groupby("date")["total"].agg(
    total_raw="sum", n_valid="count", n_null=lambda s: s.isna().sum(), n_zero=lambda s: (s == 0).sum()
).asfreq("D")

# Mark corrupted/outage/duplicate days as NaN for modeling
outage_days = list(pd.date_range("2026-11-13", "2026-11-18", freq="D"))
incomplete_days = list(non_dst_null_days.index)
duplicate_days = [pd.Timestamp("2025-07-09")]  # duplicate of 2025-07-02
flagged_dates = sorted(set(outage_days + incomplete_days + duplicate_days))

daily["is_flagged"] = daily.index.isin(flagged_dates)
daily["total_clean"] = daily["total_raw"].where(~daily["is_flagged"], np.nan)

print(f"\\nTotal calendar days (2012-10-03 to 2026-11-30): {len(daily):,}")
print(f"Flagged/masked days for modeling: {int(daily['is_flagged'].sum())} -> {[d.strftime('%Y-%m-%d') for d in flagged_dates]}")
print("\\nLast 14 days before forecast origin (2026-11-17 to 2026-11-30):")
display(daily.loc["2026-11-17":"2026-11-30", ["total_raw", "n_valid", "n_zero", "is_flagged", "total_clean"]])"""))

cells.append(nbf.v4.new_markdown_cell("""## 2. Time-Series Exploration (Trend, Seasonality, Autocorrelation & Regime Context)

We inspect the multi-year trajectory (`2013–2026`), examine weekly and annual seasonality, evaluate autocorrelation (`ACF` and `PACF`), and identify the appropriate modeling window."""))

cells.append(nbf.v4.new_code_cell("""daily["year"] = daily.index.year
annual_stats = daily[~daily["is_flagged"]].groupby("year")["total_raw"].agg(["count", "mean", "median", "std"]).round(1)
print("Annual Clean Daily Total Summary (2012-2026):")
display(annual_stats)

# Focus modeling era: post-COVID expansion window (2023-01-01 to 2026-11-30, n = 1,430 days)
series_23 = daily.loc["2023-01-01":"2026-11-30", "total_clean"].copy()
series_23_raw = daily.loc["2023-01-01":"2026-11-30", "total_raw"].copy()

def causal_weekly_impute(s: pd.Series) -> pd.Series:
    \"\"\"Causal same-weekday lookback imputation (uses strictly past observations t-7k).\"\"\"
    arr = s.copy()
    for i in range(len(arr)):
        if pd.isna(arr.iloc[i]):
            k = 7
            while i - k >= 0 and pd.isna(arr.iloc[i - k]):
                k += 7
            if i - k >= 0:
                arr.iloc[i] = arr.iloc[i - k]
    return arr

s23_imp = causal_weekly_impute(series_23)
acf_vals = acf(s23_imp, nlags=365)
pacf_vals = pacf(s23_imp, nlags=21)

print("ACF (lags 1, 2, 7, 14, 21, 28, 365):", {k: round(float(acf_vals[k]), 3) for k in [1, 2, 7, 14, 21, 28, 365]})
print("PACF (lags 1, 2, 6, 7, 8, 14):", {k: round(float(pacf_vals[k]), 3) for k in [1, 2, 6, 7, 8, 14]})

# Weekday profile stability check by year (2023-2026)
dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
wk_by_yr = daily.loc["2023-01-01":"2026-11-30"].dropna(subset=["total_clean"]).copy()
wk_by_yr["dow"] = wk_by_yr.index.dayofweek
dow_means = wk_by_yr.groupby(["year", "dow"])["total_clean"].mean().unstack()
dow_means.columns = dow_names
print("\\nMean Daily Total by Day-of-Week & Year (2023-2026):")
display(dow_means.round(0))

# Figure 1: Daily Total series + ACF/PACF
fig = plt.figure(figsize=(10.2, 4.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.44, wspace=0.28)

ax1 = fig.add_subplot(gs[0, :])
ax1.plot(series_23_raw.index, series_23_raw.values, color="#94A3B8", lw=0.7, alpha=0.65, label="Daily Total (raw)")
ax1.plot(s23_imp.index, s23_imp.rolling(28, center=True).mean(), color="#0F172A", lw=1.8, label="28-day rolling mean (clean)")
ax1.axvspan(pd.Timestamp("2026-11-13"), pd.Timestamp("2026-11-18"), color="#DC2626", alpha=0.22, label="Nov 13–18, 2026 outage (133 zero hrs)")
ax1.set_title("A. Daily Total Crossings & 28-Day Rolling Trend (Jan 2023 – Nov 2026)")
ax1.set_ylabel("Daily Crossings")
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax1.legend(loc="upper left", frameon=True, fontsize=8, ncol=3)
ax1.grid(axis="y", ls="--", alpha=0.35)

ax2 = fig.add_subplot(gs[1, 0])
lags_a = np.arange(1, 29)
ax2.bar(lags_a, acf_vals[1:29], color=["#1D4ED8" if l % 7 == 0 else "#64748B" for l in lags_a], width=0.65)
ax2.axhline(1.96 / np.sqrt(len(s23_imp)), ls="--", color="#94A3B8", lw=0.9)
ax2.set_title("B. Autocorrelation (ACF, Lags 1–28)")
ax2.set_xlabel("Lag (Days)")
ax2.set_ylabel("ACF")
ax2.set_xticks([1, 7, 14, 21, 28])
ax2.grid(axis="y", ls="--", alpha=0.35)

ax3 = fig.add_subplot(gs[1, 1])
lags_p = np.arange(1, 22)
ax3.bar(lags_p, pacf_vals[1:22], color=["#1D4ED8" if l % 7 == 0 else "#64748B" for l in lags_p], width=0.65)
ax3.axhline(1.96 / np.sqrt(len(s23_imp)), ls="--", color="#94A3B8", lw=0.9)
ax3.axhline(-1.96 / np.sqrt(len(s23_imp)), ls="--", color="#94A3B8", lw=0.9)
ax3.set_title("C. Partial Autocorrelation (PACF, Lags 1–21)")
ax3.set_xlabel("Lag (Days)")
ax3.set_ylabel("PACF")
ax3.set_xticks([1, 7, 14, 21])
ax3.grid(axis="y", ls="--", alpha=0.35)

fig.savefig(FIG_DIR / "task2_fig1_series_and_acf.png", bbox_inches="tight", dpi=200)
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""## 3–5. Candidate Models & Rolling-Origin Time-Series Validation

We compare five strictly univariate models using expanding-window **rolling-origin backtesting** (`h = 7` days ahead, weekly origins from `2025-01-05` to `2026-11-01`, excluding windows whose target or `t - 7` baseline overlaps the `2025-07-09` duplicate or `2026-11-13..18` outage, yielding **94 chronological origins / 658 forecast days**):

1. **Seasonal Naive Baseline:** `Forecast(t) = Actual(t - 7)` (same weekday one week prior).
2. **ETS(A,N,A):** Additive Exponential Smoothing with level and 7-day seasonal component (causally imputed training gaps).
3. **ETS(A,Ad,A):** Additive Exponential Smoothing with damped trend and 7-day seasonal component.
4. **SARIMA(0,1,1)(0,1,1)[7]:** Airline-type seasonal ARIMA with first + weekly differencing (handles `NaN` gaps natively via Kalman filter).
5. **SARIMA(1,1,1)(1,1,1)[7]:** Seasonal ARIMA adding short-term AR(1) and weekly AR(1) persistence (`enforce_stationarity=True, enforce_invertibility=True`)."""))

cells.append(nbf.v4.new_code_cell("""all_origins = pd.date_range("2025-01-05", "2026-11-23", freq="7D")
valid_origins = [
    o for o in all_origins
    if not any(d in flagged_dates for d in pd.date_range(o + pd.Timedelta(days=1), o + pd.Timedelta(days=7), freq="D"))
    and not any(d in flagged_dates for d in pd.date_range(o - pd.Timedelta(days=6), o, freq="D"))
]
print(f"Rolling-origin validation windows: {len(valid_origins)} origins ({len(valid_origins)*7} forecast days)")
print(f"Origin span: {valid_origins[0].strftime('%Y-%m-%d')} to {valid_origins[-1].strftime('%Y-%m-%d')}")

records = []
sarima_cov80, sarima_cov95 = [], []

for o in valid_origins:
    tgt_idx = pd.date_range(o + pd.Timedelta(days=1), o + pd.Timedelta(days=7), freq="D")
    y_true = series_23_raw.loc[tgt_idx].values

    tr_raw = series_23.loc[:o]
    tr_imp = causal_weekly_impute(tr_raw)

    # 1. Seasonal Naive
    p_sn = series_23_raw.loc[o - pd.Timedelta(days=6):o].values

    # 2. ETS(A,N,A)
    m_ana = ExponentialSmoothing(tr_imp, trend=None, seasonal="add", seasonal_periods=7, initialization_method="estimated").fit(optimized=True)
    p_ana = m_ana.forecast(7).values

    # 3. ETS(A,Ad,A)
    m_ada = ExponentialSmoothing(tr_imp, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7, initialization_method="estimated").fit(optimized=True)
    p_ada = m_ada.forecast(7).values

    # 4. SARIMA(0,1,1)(0,1,1)[7]
    m_s011 = SARIMAX(tr_raw, order=(0,1,1), seasonal_order=(0,1,1,7), enforce_stationarity=True, enforce_invertibility=True).fit(disp=False, maxiter=200)
    p_s011 = m_s011.forecast(7).values

    # 5. SARIMA(1,1,1)(1,1,1)[7]
    m_s111 = SARIMAX(tr_raw, order=(1,1,1), seasonal_order=(1,1,1,7), enforce_stationarity=True, enforce_invertibility=True).fit(disp=False, maxiter=200)
    gf_s111 = m_s111.get_forecast(7)
    p_s111 = gf_s111.predicted_mean.values
    ci80 = gf_s111.conf_int(alpha=0.20).values
    ci95 = gf_s111.conf_int(alpha=0.05).values
    sarima_cov80.extend((y_true >= ci80[:, 0]) & (y_true <= ci80[:, 1]))
    sarima_cov95.extend((y_true >= ci95[:, 0]) & (y_true <= ci95[:, 1]))

    q_label = f"Q{(o.month - 1)//3 + 1}"
    for h_step in range(7):
        records.append({
            "origin": o,
            "target_date": tgt_idx[h_step],
            "horizon": h_step + 1,
            "quarter": q_label,
            "actual": float(y_true[h_step]),
            "Seasonal Naive": float(p_sn[h_step]),
            "ETS(A,N,A)": float(p_ana[h_step]),
            "ETS(A,Ad,A)": float(p_ada[h_step]),
            "SARIMA(0,1,1)(0,1,1)[7]": float(p_s011[h_step]),
            "SARIMA(1,1,1)(1,1,1)[7]": float(p_s111[h_step]),
        })

bt_df = pd.DataFrame(records)
model_cols = ["Seasonal Naive", "ETS(A,N,A)", "ETS(A,Ad,A)", "SARIMA(0,1,1)(0,1,1)[7]", "SARIMA(1,1,1)(1,1,1)[7]"]

summary_rows = []
base_mae = np.mean(np.abs(bt_df["actual"] - bt_df["Seasonal Naive"]))
base_rmse = np.sqrt(np.mean((bt_df["actual"] - bt_df["Seasonal Naive"])**2))

for m in model_cols:
    err = bt_df["actual"] - bt_df[m]
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err**2))
    q_maes = {q: np.mean(np.abs(bt_df.loc[bt_df["quarter"]==q, "actual"] - bt_df.loc[bt_df["quarter"]==q, m])) for q in ["Q1", "Q2", "Q3", "Q4"]}
    win_rate = np.mean(
        bt_df.groupby("origin").apply(lambda g: np.mean(np.abs(g["actual"] - g[m])) < np.mean(np.abs(g["actual"] - g["Seasonal Naive"])))
    ) * 100 if m != "Seasonal Naive" else np.nan
    summary_rows.append({
        "Model": m,
        "MAE": round(mae, 1),
        "RMSE": round(rmse, 1),
        "MAE_vs_Naive_pct": round((mae / base_mae - 1) * 100, 1),
        "RMSE_vs_Naive_pct": round((rmse / base_rmse - 1) * 100, 1),
        "Win_Windows_pct": round(win_rate, 1) if not np.isnan(win_rate) else None,
        "Q1_MAE": round(q_maes["Q1"], 1),
        "Q2_MAE": round(q_maes["Q2"], 1),
        "Q3_MAE": round(q_maes["Q3"], 1),
        "Q4_MAE": round(q_maes["Q4"], 1),
    })

comp_df = pd.DataFrame(summary_rows)
comp_df.to_csv(OUT_DIR / "task2_model_comparison.csv", index=False)
print("\\nRolling-Origin Validation Results (94 Windows / 658 Days):")
display(comp_df)
print(f"SARIMA(1,1,1)(1,1,1)[7] Empirical Coverage: 80% PI = {np.mean(sarima_cov80)*100:.1f}% | 95% PI = {np.mean(sarima_cov95)*100:.1f}%")

# Also check 2026-only subset (Jan-Nov 2026) consistency
bt_26 = bt_df[bt_df["origin"] >= "2026-01-01"]
print(f"\\n2026-only subset ({bt_26['origin'].nunique()} windows / {len(bt_26)} days):")
for m in ["Seasonal Naive", "ETS(A,N,A)", "SARIMA(1,1,1)(1,1,1)[7]"]:
    err = bt_26["actual"] - bt_26[m]
    print(f"  {m:25s}: MAE={np.mean(np.abs(err)):.1f}  RMSE={np.sqrt(np.mean(err**2)):.1f}")

# Figure 2: Rolling-origin model comparison (Overall MAE/RMSE + Quarterly consistency)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.3), gridspec_kw={"width_ratios": [1.05, 1.15]})

x = np.arange(len(model_cols))
w = 0.36
short_names = ["Seasonal\\nNaive", "ETS\\n(A,N,A)", "ETS\\n(A,Ad,A)", "SARIMA\\n(0,1,1)(0,1,1)", "SARIMA\\n(1,1,1)(1,1,1)"]
ax1.bar(x - w/2, comp_df["MAE"], width=w, color="#1E3A8A", label="MAE")
ax1.bar(x + w/2, comp_df["RMSE"], width=w, color="#64748B", label="RMSE")
for i, (m_v, r_v) in enumerate(zip(comp_df["MAE"], comp_df["RMSE"])):
    ax1.text(i - w/2, m_v + 15, f"{m_v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.text(i + w/2, r_v + 15, f"{r_v:.0f}", ha="center", va="bottom", fontsize=7.5)
ax1.set_xticks(x)
ax1.set_xticklabels(short_names, fontsize=8)
ax1.set_ylabel("Forecast Error (Crossings / Day)")
ax1.set_ylim(0, 1130)
ax1.set_title("A. Aggregate Backtest Error (94 Origins, 658 Days)")
ax1.legend(loc="upper right", fontsize=8)
ax1.grid(axis="y", ls="--", alpha=0.35)

quarters = ["Q1", "Q2", "Q3", "Q4"]
xq = np.arange(len(quarters))
wq = 0.25
for idx, (m_lbl, col) in enumerate([("Seasonal Naive", "#94A3B8"), ("ETS(A,N,A)", "#0D9488"), ("SARIMA(1,1,1)(1,1,1)[7]", "#1E3A8A")]):
    vals = [comp_df.loc[comp_df["Model"]==m_lbl, f"{q}_MAE"].iloc[0] for q in quarters]
    ax2.bar(xq + (idx - 1)*wq, vals, width=wq, color=col, label=m_lbl)
ax2.set_xticks(xq)
ax2.set_xticklabels(["Q1 (Jan–Mar)", "Q2 (Apr–Jun)", "Q3 (Jul–Sep)", "Q4 (Oct–Dec)"], fontsize=8.5)
ax2.set_ylabel("MAE (Crossings / Day)")
ax2.set_ylim(0, 1120)
ax2.set_title("B. Quarterly Consistency Across Validation Windows")
ax2.legend(loc="upper right", fontsize=7.8)
ax2.grid(axis="y", ls="--", alpha=0.35)

fig.tight_layout()
fig.savefig(FIG_DIR / "task2_fig2_backtest_comparison.png", bbox_inches="tight", dpi=200)
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""## 6. Refit Selected Model & Generate Forecasts for December 1–7, 2026

Based on lowest aggregate MAE (**583.7** vs. 722.1), lowest RMSE (**765.3** vs. 982.7), consistent improvement across all four quarters, and native handling of the `Nov 13–18` outage gap via the Kalman filter, we select **`SARIMA(1,1,1)(1,1,1)[7]`**, refit on valid data through **November 30, 2026**, inspect residual diagnostics, and forecast **December 1–7, 2026** alongside the seasonal naive baseline."""))

cells.append(nbf.v4.new_code_cell("""final_sarima = SARIMAX(series_23, order=(1,1,1), seasonal_order=(1,1,1,7), enforce_stationarity=True, enforce_invertibility=True).fit(disp=False, maxiter=200)
print(final_sarima.summary())

resid = final_sarima.resid.iloc[14:].dropna()
lb_res = acorr_ljungbox(resid, lags=[7, 14], return_df=True)
jb_stat, jb_p = stats.jarque_bera(resid)
winter_std = float(resid[resid.index.month.isin([12, 1, 2])].std())
summer_std = float(resid[resid.index.month.isin([6, 7, 8])].std())
print("\\nLjung-Box Residual Check:")
display(lb_res)
print(f"Jarque-Bera: stat={jb_stat:.1f}, p={jb_p:.2e}, skew={stats.skew(resid):.3f}")
print(f"Residual SD: Winter={winter_std:.1f} vs Summer={summer_std:.1f}")

# Generate 7-day forecast (Dec 1-7, 2026) + 80% prediction intervals
fc_obj = final_sarima.get_forecast(7)
fc_mean = fc_obj.predicted_mean
pi80 = fc_obj.conf_int(alpha=0.20)
pi95 = fc_obj.conf_int(alpha=0.05)

# Also compute ETS(A,N,A) for secondary reference
final_ets = ExponentialSmoothing(s23_imp, trend=None, seasonal="add", seasonal_periods=7, initialization_method="estimated").fit(optimized=True)
ets_fc = final_ets.forecast(7)

# Seasonal Naive baseline (Nov 24-30, 2026)
snaive_ref = series_23_raw.loc["2026-11-24":"2026-11-30"]
fc_dates = pd.date_range("2026-12-01", "2026-12-07", freq="D")

fc_table = pd.DataFrame({
    "Date": fc_dates.strftime("%Y-%m-%d"),
    "Weekday": fc_dates.strftime("%a"),
    "Baseline_Date": snaive_ref.index.strftime("%Y-%m-%d"),
    "Seasonal_Naive_Forecast": np.round(snaive_ref.values, 0).astype(int),
    "SARIMA_Forecast": np.round(fc_mean.values, 0).astype(int),
    "SARIMA_80_Lower": np.round(pi80.iloc[:, 0].values, 0).astype(int),
    "SARIMA_80_Upper": np.round(pi80.iloc[:, 1].values, 0).astype(int),
    "ETS_Reference": np.round(ets_fc.values, 0).astype(int),
})
fc_table.to_csv(OUT_DIR / "task2_forecast_dec1_7_2026.csv", index=False)
print("\\nFinal Seven-Day Forecast Table (December 1–7, 2026) [Forecasts Only]:")
display(fc_table)
print("7-Day Total Forecast -> Seasonal Naive:", int(fc_table["Seasonal_Naive_Forecast"].sum()),
      "| SARIMA:", int(fc_table["SARIMA_Forecast"].sum()),
      "| Dec 1-7 2025 Actual Mean/Day:", round(float(daily.loc["2025-12-01":"2025-12-07", "total_raw"].mean()), 0))

# Figure 3: History (Nov 01 - Nov 30, 2026) + Forecasts (Dec 1 - 7, 2026)
hist_win = series_23_raw.loc["2026-11-01":"2026-11-30"]
fig, ax = plt.subplots(figsize=(10.2, 3.6))
ax.plot(hist_win.index, hist_win.values, color="#334155", lw=1.7, marker="o", ms=3.5, label="Observed Daily Total (<= Nov 30, 2026)")
ax.axvspan(pd.Timestamp("2026-11-13"), pd.Timestamp("2026-11-18"), color="#DC2626", alpha=0.16, label="Nov 13–18 sensor outage (masked as NaN)")
ax.axvline(pd.Timestamp("2026-11-26"), color="#D97706", ls=":", lw=1.4, label="Nov 26 Thanksgiving (765)")
ax.axvline(pd.Timestamp("2026-11-30 12:00"), color="#0F172A", ls="--", lw=1.1)
ax.text(pd.Timestamp("2026-11-30 06:00"), 4150, "Forecast Origin\\n(Nov 30)", ha="right", va="top", fontsize=8, color="#0F172A", fontweight="bold")

ax.plot(fc_dates, fc_table["Seasonal_Naive_Forecast"], color="#64748B", ls="--", lw=1.6, marker="s", ms=4.2, label="Seasonal Naive Forecast (t − 7)")
ax.plot(fc_dates, fc_table["SARIMA_Forecast"], color="#1D4ED8", lw=2.1, marker="o", ms=4.8, label="Selected SARIMA(1,1,1)(1,1,1)[7] Forecast")
ax.fill_between(fc_dates, fc_table["SARIMA_80_Lower"], fc_table["SARIMA_80_Upper"], color="#1D4ED8", alpha=0.16, label="SARIMA 80% Prediction Interval")

offsets = [(-0.35, 190), (0.0, 310), (0.45, 170), (0.35, 140), (-0.45, -240), (0.0, -240), (0.0, 170)]
for (d, v), (dx, dy) in zip(zip(fc_dates, fc_table["SARIMA_Forecast"]), offsets):
    va = "bottom" if dy > 0 else "top"
    ax.text(d + pd.Timedelta(days=dx), v + dy, f"{v:,}", ha="center", va=va, fontsize=7.5, color="#1E3A8A", fontweight="bold")

ax.set_title("Historical Daily Total Crossings (Nov 1 – 30, 2026) & Seven-Day Forecasts (Dec 1 – 7, 2026)")
ax.set_ylabel("Daily Crossings (Total)")
ax.set_ylim(-150, 5200)
ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.legend(loc="upper left", fontsize=7.6, ncol=2, frameon=True)
ax.grid(axis="y", ls="--", alpha=0.35)
fig.tight_layout()
fig.savefig(FIG_DIR / "task2_fig3_forecast_dec2026.png", bbox_inches="tight", dpi=200)
plt.show()

# Export metrics summary JSON for report verification
payload = {
    "n_total_hourly": int(len(raw)),
    "n_grid_hourly": int(len(hourly)),
    "n_calendar_days": int(len(daily)),
    "n_modeling_days": int(len(series_23)),
    "n_flagged_total": int(len(flagged_dates)),
    "n_origins": int(len(valid_origins)),
    "n_forecast_days_eval": int(len(bt_df)),
    "acf": {str(k): round(float(acf_vals[k]), 3) for k in [1, 7, 14, 21, 365]},
    "model_comparison": summary_rows,
    "sarima_cov80_pct": round(float(np.mean(sarima_cov80)*100), 1),
    "sarima_cov95_pct": round(float(np.mean(sarima_cov95)*100), 1),
    "ljung_box": {"lag7_p": round(float(lb_res.loc[7, "lb_pvalue"]), 3), "lag14_p": round(float(lb_res.loc[14, "lb_pvalue"]), 3)},
    "jb_p": float(jb_p),
    "resid_skew": round(float(stats.skew(resid)), 3),
    "winter_resid_sd": round(winter_std, 1),
    "summer_resid_sd": round(summer_std, 1),
    "sarima_aic": round(float(final_sarima.aic), 1),
    "sarima_params": {k: round(float(v), 4) for k, v in final_sarima.params.items()},
    "dec_forecast_table": fc_table.to_dict(orient="records"),
}
(OUT_DIR / "task2_metrics_summary.json").write_text(json.dumps(payload, indent=2))
print("Saved task2_metrics_summary.json successfully.")"""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.14"},
}

nb_path = ROOT / "Fremont_Bridge_Forecasting_Task2.ipynb"
with open(nb_path, "w") as f:
    nbf.write(nb, f)
print("Wrote notebook:", nb_path)
