import json
from pathlib import Path

ROOT = Path("/Users/aarthi/.gemini/antigravity/scratch/fremont_bridge_analysis")
m = json.loads((ROOT / "outputs" / "task2_metrics_summary.json").read_text())

comp_rows_html = ""
for r in m["model_comparison"]:
    is_best = r["Model"] == "SARIMA(1,1,1)(1,1,1)[7]"
    b_open = "<strong>" if is_best else ""
    b_close = "</strong>" if is_best else ""
    win_str = f"{r['Win_Windows_pct']:.1f}%" if r["Win_Windows_pct"] is not None else "—"
    mae_diff = f"{r['MAE_vs_Naive_pct']:+.1f}%" if r["Model"] != "Seasonal Naive" else "Baseline"
    rmse_diff = f"{r['RMSE_vs_Naive_pct']:+.1f}%" if r["Model"] != "Seasonal Naive" else "Baseline"
    comp_rows_html += (
        f"      <tr>"
        f"<td>{b_open}{r['Model']}{b_close}</td>"
        f"<td>{b_open}{r['MAE']:.1f}{b_close}</td>"
        f"<td>{b_open}{r['RMSE']:.1f}{b_close}</td>"
        f"<td>{mae_diff}</td>"
        f"<td>{rmse_diff}</td>"
        f"<td>{win_str}</td>"
        f"<td>{r['Q1_MAE']:.1f} / {r['Q2_MAE']:.1f} / {r['Q3_MAE']:.1f} / {r['Q4_MAE']:.1f}</td>"
        f"</tr>\n"
    )

fc_rows_html = ""
sn_sum = 0
sa_sum = 0
for r in m["dec_forecast_table"]:
    sn_sum += r["Seasonal_Naive_Forecast"]
    sa_sum += r["SARIMA_Forecast"]
    note = " (Thanksgiving)" if r["Baseline_Date"] == "2026-11-26" else ""
    fc_rows_html += (
        f"      <tr>"
        f"<td>{r['Date']} ({r['Weekday']})</td>"
        f"<td>{r['Baseline_Date']}{note}</td>"
        f"<td>{r['Seasonal_Naive_Forecast']:,}</td>"
        f"<td><strong>{r['SARIMA_Forecast']:,}</strong></td>"
        f"<td>[{r['SARIMA_80_Lower']:,}, {r['SARIMA_80_Upper']:,}]</td>"
        f"</tr>\n"
    )
fc_rows_html += (
    f"      <tr>"
    f"<td><strong>7-Day Total (Forecast)</strong></td>"
    f"<td>2026-11-24..30</td>"
    f"<td><strong>{sn_sum:,}</strong></td>"
    f"<td><strong>{sa_sum:,}</strong></td>"
    f"<td>Mean: {sa_sum/7:,.0f}/day</td>"
    f"</tr>\n"
)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Fremont Bridge Task 2 Forecasting Report (Dec 1–7, 2026)</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 10mm 12.5mm 9.5mm 12.5mm;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 8.2pt;
    line-height: 1.32;
    color: #1F2937;
    background: #FFFFFF;
  }}
  .page {{
    width: 100%;
  }}
  .page-break {{
    page-break-before: always;
  }}
  header {{
    border-bottom: 1.5px solid #1E293B;
    padding-bottom: 5px;
    margin-bottom: 7px;
  }}
  header h1 {{
    font-size: 13.5pt;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.2px;
    margin-bottom: 2px;
  }}
  header .meta {{
    font-size: 7.8pt;
    color: #475569;
  }}
  h2 {{
    font-size: 9pt;
    font-weight: 700;
    color: #0F172A;
    border-bottom: 1px solid #CBD5E1;
    padding-bottom: 1.5px;
    margin: 7px 0 4px 0;
    letter-spacing: 0.15px;
  }}
  h2.first {{
    margin-top: 0;
  }}
  p {{
    margin-bottom: 4px;
  }}
  ul {{
    margin: 2px 0 4px 14px;
  }}
  li {{
    margin-bottom: 3px;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }}
  .two-col-uneven {{
    display: grid;
    grid-template-columns: 1.12fr 0.88fr;
    gap: 12px;
  }}
  figure {{
    margin: 4px 0 6px 0;
    text-align: center;
  }}
  figure img {{
    width: auto;
    max-width: 100%;
    max-height: 58mm;
    height: auto;
    display: block;
    margin: 0 auto;
    border: 1px solid #E2E8F0;
  }}
  figure.med img {{
    max-height: 31.5mm;
  }}
  figure.fc img {{
    max-height: 33.5mm;
  }}
  figcaption {{
    font-size: 7.35pt;
    line-height: 1.26;
    color: #475569;
    margin-top: 2px;
    text-align: left;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.45pt;
    line-height: 1.25;
    margin: 3px 0 6px 0;
  }}
  th {{
    text-align: left;
    font-weight: 700;
    color: #0F172A;
    border-top: 1.2px solid #334155;
    border-bottom: 1px solid #334155;
    padding: 3px 4.5px;
  }}
  td {{
    padding: 2.1px 4.5px;
    border-bottom: 1px solid #E2E8F0;
    vertical-align: top;
  }}
  tr:last-child td {{
    border-bottom: 1.2px solid #334155;
  }}
  .footer {{
    margin-top: 5px;
    padding-top: 3px;
    border-top: 1px solid #E2E8F0;
    font-size: 7.1pt;
    color: #64748B;
    display: flex;
    justify-content: space-between;
  }}
</style>
</head>
<body>

<!-- PAGE 1 -->
<div class="page">
  <header>
    <h1>Fremont Bridge Daily Crossings Forecast (December 1–7, 2026)</h1>
    <div class="meta">Task 2 Technical Report &nbsp;|&nbsp; Forecast Origin: November 30, 2026 &nbsp;|&nbsp; Horizon: 7 Days Ahead &nbsp;|&nbsp; Predictor: Univariate <code>Total</code> Only</div>
  </header>

  <h2 class="first">1. Objective, Forecast Horizon &amp; Leakage Control</h2>
  <p>This study forecasts daily bicycle and scooter crossings (<code>Total</code> column only) on Seattle's Fremont Bridge for <strong>December 1–7, 2026</strong> from a strict <strong>November 30, 2026</strong> forecast origin, benchmarked against a 7-day seasonal naive baseline. Sidewalk columns (<code>East</code>, <code>West</code>) were dropped at ingestion, and zero observations after <code>2026-11-30 23:00:00</code> exist or enter training, imputation, model selection, or backtesting.</p>

  <h2>2. Dataset &amp; Preprocessing</h2>
  <p>The source file contains 124,139 hourly observations (<code>Oct 2, 2012 13:00 – Nov 30, 2026 23:00</code>) recorded in local Seattle clock time (<code>America/Los_Angeles</code>). Excluding the 11-hour opening partial day (<code>2012-10-02</code>) leaves a continuous grid of <strong>124,128 hours</strong> across <strong>5,172 calendar days</strong> (0 missing or duplicate timestamps). Audit checks separated missingness from genuine low-volume zeros:</p>
  <ul>
    <li><strong>Daylight Saving Time (DST):</strong> 14 March spring-forward <code>02:00</code> rows are <code>NaN</code> (1 missing hour/day) and were retained without zero-filling when summing daily totals; November fall-back days combine the repeated <code>01:00</code> hour into a single row.</li>
    <li><strong>Incomplete, Duplicate &amp; Outage Days Masked:</strong> 10 days were masked as <code>NaN</code> for modeling—3 non-DST partial days (<code>2013-06-14</code>: 2 nulls; <code>2015-04-21</code>: 3 nulls; <code>2023-04-18</code>: 11 nulls), 1 exact duplicate vector (<code>2025-07-09</code> matching <code>2025-07-02</code>, total 4,509), and the <strong>133-hour zero-count sensor outage</strong> from <code>2026-11-13 00:00</code> to <code>2026-11-18 12:00</code> (5 zero days + partial day <code>Nov 18</code> at 1,693).</li>
    <li><strong>Modeling Window:</strong> Training and validation use the post-2022 expansion regime (<code>Jan 1, 2023 – Nov 30, 2026</code>; 1,430 calendar days, 8 masked days). SARIMA models absorb <code>NaN</code> gaps natively inside the Kalman filter without synthetic values, while ETS models apply causal prior-week lookback (<code>t &minus; 7k</code>) computed strictly within each origin's training slice (<code>&le; origin</code>).</li>
  </ul>

  <h2>3. Time-Series Characteristics</h2>
  <p>Daily <code>Total</code> crossings exhibit three dominant features: (1) a steady multi-year upward shift from 2023 (mean 2,477/day) through 2026 (Jan–Nov mean 3,601/day on clean days), (2) a large annual cycle peaking in summer (~4,300/day) and troughing in winter (~1,400–1,900/day, lag-365 ACF = 0.426), and (3) a stable, highly persistent 7-day cycle with Tuesday–Thursday peaks and lower weekends (ACF lag-1 = 0.767, lag-7 = 0.755, lag-14 = 0.738, lag-21 = 0.714). Two late-November events directly affect the forecast origin: the <code>Nov 13–18</code> sensor outage and <code>Nov 26</code> Thanksgiving Day (765 crossings).</p>

  <figure>
    <img src="figures/task2_fig1_series_and_acf.png" alt="Daily Total Series and Autocorrelation">
    <figcaption><strong>Figure 1.</strong> Daily <code>Total</code> crossings (Jan 2023–Nov 2026) with 28-day rolling clean mean and <code>Nov 13–18, 2026</code> outage shading (A), alongside weekly-lag persistence in the ACF (B) and PACF (C).</figcaption>
  </figure>

  <h2>4. Baseline &amp; Candidate Model Rationale</h2>
  <p>We benchmarked the <strong>Seasonal Naive baseline</strong> (<code>Forecast(t) = Actual(t &minus; 7)</code>; for Dec 1–7, this copies <code>Nov 24–30, 2026</code>) against four parsimonious univariate state-space alternatives: <strong>ETS(A,N,A)</strong>, <strong>ETS(A,Ad,A)</strong> (damped additive trend + weekly seasonality), <strong>SARIMA(0,1,1)(0,1,1)[7]</strong>, and <strong>SARIMA(1,1,1)(1,1,1)[7]</strong> (capturing both day-to-day AR(1) autoregressive persistence and weekly differencing/AR(1) structure without exogenous covariates).</p>

  <div class="footer">
    <span>Fremont Bridge Daily Crossings Forecast &nbsp;|&nbsp; Univariate Total Series</span>
    <span>Page 1 of 2</span>
  </div>
</div>

<!-- PAGE 2 -->
<div class="page page-break">
  <h2 class="first">5. Rolling-Origin Validation &amp; Model Comparison</h2>
  <p>Models were evaluated via chronological expanding-window <strong>rolling-origin backtesting</strong> with a 7-day horizon (weekly origins from <code>2025-01-05</code> to <code>2026-11-01</code>). Windows whose 7-day target or <code>t &minus; 7</code> baseline overlapped the <code>2025-07-09</code> duplicate or <code>2026-11-13..18</code> outage were excluded, yielding <strong>94 identical chronological windows (658 forecast days)</strong> across all four seasons with zero random shuffling.</p>

  <table>
    <thead>
      <tr>
        <th style="width:22%;">Model (Univariate Total)</th>
        <th style="width:8.5%;">MAE</th>
        <th style="width:8.5%;">RMSE</th>
        <th style="width:11.5%;">MAE vs. Naive</th>
        <th style="width:12%;">RMSE vs. Naive</th>
        <th style="width:10.5%;">Win Rate</th>
        <th style="width:27%;">Quarterly MAE (Q1 / Q2 / Q3 / Q4)</th>
      </tr>
    </thead>
    <tbody>
{comp_rows_html}    </tbody>
  </table>

  <p><strong>Validation Findings:</strong> All four ETS and SARIMA models outperform Seasonal Naive across every quarter. <strong><code>SARIMA(1,1,1)(1,1,1)[7]</code></strong> achieves the lowest overall MAE (<strong>583.7</strong>, &minus;19.2% vs. Naive 722.1), lowest RMSE (<strong>765.3</strong>, &minus;22.1% vs. Naive 982.7), highest window win rate (<strong>76.6%</strong> of 94 weeks), and lowest MAE in Q2–Q4 (while <code>ETS(A,N,A)</code> led slightly in Q1: 578.6 vs. 596.9). On the 2026-only subset (44 windows / 308 days), it cuts MAE from 808.5 to <strong>627.7</strong> (RMSE 1,085.2 &rarr; <strong>809.0</strong>). It was selected and refit through <code>2026-11-30</code> (AIC = 22,230.2; Ljung-Box lag-7 <em>p</em> = 0.951, lag-14 <em>p</em> = 0.763).</p>

  <figure class="med">
    <img src="figures/task2_fig2_backtest_comparison.png" alt="Rolling-Origin Model Comparison">
    <figcaption><strong>Figure 2.</strong> Aggregate MAE and RMSE across 94 rolling-origin validation windows (A) and quarterly MAE consistency comparing Seasonal Naive, ETS(A,N,A), and selected SARIMA(1,1,1)(1,1,1)[7] (B).</figcaption>
  </figure>

  <h2>6. Final Seven-Day Forecast (December 1–7, 2026 — Forecasts Only)</h2>
  <p>Because Seasonal Naive copies <code>Nov 24–30</code> verbatim, it projects the <code>Nov 26</code> Thanksgiving dip (<strong>765</strong>) onto Thursday <code>Dec 3</code> and <code>Nov 27</code> (<strong>1,047</strong>) onto Friday <code>Dec 4</code>, yielding a depressed 7-day forecast total of <strong>10,772</strong>. Without modelling holidays explicitly, <code>SARIMA(1,1,1)(1,1,1)[7]</code> smooths multi-week seasonal structure across prior weeks (seasonal MA parameter <code>ma.S.L7 = &minus;0.9727</code>) rather than repeating <code>t &minus; 7</code> directly, yielding <strong>14,062</strong> crossings (mean <strong>2,009/day</strong>). We report <strong>80% prediction intervals</strong> (all strictly positive; empirical backtest coverage = <strong>76.3%</strong> across 658 days) rather than raw 95% Gaussian intervals, whose additive homoscedastic lower bounds drop below zero on winter weekends.</p>

  <table>
    <thead>
      <tr>
        <th style="width:20%;">Forecast Date</th>
        <th style="width:23%;">Naive Reference (t &minus; 7)</th>
        <th style="width:18%;">Seasonal Naive Forecast</th>
        <th style="width:19%;">SARIMA Forecast</th>
        <th style="width:20%;">SARIMA 80% Interval</th>
      </tr>
    </thead>
    <tbody>
{fc_rows_html}    </tbody>
  </table>

  <figure class="fc">
    <img src="figures/task2_fig3_forecast_dec2026.png" alt="Historical Data and December 1-7 Forecasts">
    <figcaption><strong>Figure 3.</strong> Observed daily <code>Total</code> crossings (<code>Nov 1–30, 2026</code>, shading the <code>Nov 13–18</code> outage and marking <code>Nov 26</code> Thanksgiving) alongside Seasonal Naive and selected SARIMA(1,1,1)(1,1,1)[7] forecasts with 80% prediction intervals for <code>Dec 1–7, 2026</code>.</figcaption>
  </figure>

  <h2>7. Limitations &amp; Conclusion</h2>
  <div class="two-col-uneven">
    <div>
      <ul>
        <li><strong>Univariate scope:</strong> Without weather forecasts or holiday dummies, storm or holiday shocks can cause single-day errors.</li>
        <li><strong>Interval calibration:</strong> Mild left skew (&minus;0.497, JB <em>p</em> = 3.64&times;10<sup>&minus;47</sup>) and seasonal spread (Winter SD 519.6 vs. Summer 606.6) explain slight 80% PI undercoverage (76.3%).</li>
      </ul>
    </div>
    <div>
      <p><strong>Conclusion:</strong> Using strictly univariate <code>Total</code> history through Nov 30, 2026, <code>SARIMA(1,1,1)(1,1,1)[7]</code> lowers 7-day MAE by 19.2% and RMSE by 22.1% vs. seasonal naive across 94 windows while avoiding direct carry-over of the single-week Nov 26–27 drop into Dec 1–7, 2026.</p>
    </div>
  </div>

  <div class="footer">
    <span>Reproducible Notebook: <code>Fremont_Bridge_Forecasting_Task2.ipynb</code></span>
    <span>Page 2 of 2</span>
  </div>
</div>

</body>
</html>
"""

html_path = ROOT / "task2_report.html"
html_path.write_text(html)
print("Wrote Task 2 HTML:", html_path)
