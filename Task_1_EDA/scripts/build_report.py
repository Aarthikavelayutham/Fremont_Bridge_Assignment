import json
from pathlib import Path
import pandas as pd

ROOT = Path("/Users/aarthi/.gemini/antigravity/scratch/fremont_bridge_analysis")
metrics = json.loads((ROOT / "outputs/metrics_summary.json").read_text())
ev_df = pd.read_csv(ROOT / "outputs/evidence_table.csv")

# Keep clean markdown version of the evidence table in sync
md_lines = [
    "# Fremont Bridge Investigation — Selected Insights Evidence Table",
    "",
    "| # | Insight-Led Finding | Analytical Question | Analysis & Statistical Validation | Exact Numerical Evidence | Key Limitation |",
    "|---|---|---|---|---|---|",
]
for i, row in ev_df.iterrows():
    md_lines.append(
        f"| {i+1} | **{row['Finding'].split('. ', 1)[1]}** | {row['Question']} | {row['Method']} | {row['Exact_Evidence']} | {row['Limitation']} |"
    )
(ROOT / "Evidence_Table.md").write_text("\n".join(md_lines) + "\n")

html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Fremont Bridge Crossing Investigation (2023–2026)</title>
<style>
  @page {
    size: A4 portrait;
    margin: 10.5mm 13mm 10mm 13mm;
  }
  * {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 8.35pt;
    line-height: 1.34;
    color: #1F2937;
    background: #FFFFFF;
  }
  .page {
    width: 100%;
  }
  .page-break {
    page-break-before: always;
  }
  header {
    border-bottom: 1.5px solid #1E293B;
    padding-bottom: 5px;
    margin-bottom: 8px;
  }
  header h1 {
    font-size: 13.8pt;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.2px;
    margin-bottom: 2px;
  }
  header .meta {
    font-size: 7.9pt;
    color: #475569;
  }
  h2 {
    font-size: 9.2pt;
    font-weight: 700;
    color: #0F172A;
    border-bottom: 1px solid #CBD5E1;
    padding-bottom: 2px;
    margin: 8px 0 4.5px 0;
    letter-spacing: 0.15px;
  }
  h2.first {
    margin-top: 0;
  }
  p {
    margin-bottom: 4.5px;
  }
  ul {
    margin: 2px 0 4px 14px;
  }
  li {
    margin-bottom: 3.5px;
  }
  .finding-list {
    list-style: none;
    margin-left: 0;
  }
  .finding-list li {
    margin-bottom: 5px;
  }
  .finding-lead {
    font-weight: 700;
    color: #0F172A;
  }
  figure {
    margin: 4.5px 0 6px 0;
    text-align: center;
  }
  figure img {
    width: auto;
    max-width: 100%;
    max-height: 48mm;
    height: auto;
    display: block;
    margin: 0 auto;
    border: 1px solid #E2E8F0;
  }
  figure.compact img {
    max-height: 41.5mm;
  }
  figure.med img {
    max-height: 46mm;
  }
  figcaption {
    font-size: 7.45pt;
    line-height: 1.28;
    color: #475569;
    margin-top: 2.5px;
    text-align: left;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.55pt;
    line-height: 1.28;
    margin: 4px 0 7px 0;
  }
  th {
    text-align: left;
    font-weight: 700;
    color: #0F172A;
    border-top: 1.2px solid #334155;
    border-bottom: 1px solid #334155;
    padding: 3.5px 5px;
  }
  td {
    padding: 3px 5px;
    border-bottom: 1px solid #E2E8F0;
    vertical-align: top;
  }
  tr:last-child td {
    border-bottom: 1.2px solid #334155;
  }
  .two-col {
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 14px;
    margin-top: 2px;
  }
  .footer {
    margin-top: 6px;
    padding-top: 3.5px;
    border-top: 1px solid #E2E8F0;
    font-size: 7.2pt;
    color: #64748B;
    display: flex;
    justify-content: space-between;
  }
</style>
</head>
<body>

<!-- PAGE 1 -->
<div class="page">
  <header>
    <h1>Fremont Bridge Crossing Investigation (2023–2026)</h1>
    <div class="meta">Study Period: January 1, 2023 – November 30, 2026 &nbsp;|&nbsp; 34,320 Hourly Observations (1,422 Clean Days) &nbsp;|&nbsp; Seattle, WA</div>
  </header>

  <h2 class="first">Executive Summary</h2>
  <p>Across 47 months of Fremont Bridge bicycle and scooter counts, two abrupt transitions on <strong>July 1, 2025</strong> and <strong>January 17, 2026</strong> fundamentally reshaped sidewalk shares and overnight baselines. Separating daytime hours (05:00–23:00) from overnight shifts reveals +35.2% to +38.8% observed daytime growth across matched 2023–2026 windows. Across clean days, weekday crossings follow a sharp bimodal hourly profile anchored by a Tuesday–Thursday midweek pattern whose Monday deficit narrowed over time, while weekends show a midday plateau and larger seasonal swings. Without maintenance logs, daily weather data, or trip-purpose surveys, physical sensor causes and rider trip purposes cannot be confirmed.</p>

  <h2>Data Quality &amp; Cleaning Decisions</h2>
  <p>The study window covers 34,320 continuous hourly rows across 1,430 days with zero duplicate timestamps and exact <code>Total = West + East</code> accounting on all valid rows. Missing Daylight Saving Time hours (4 spring-forward 02:00 NaNs) were retained without zero-filling, and fall-back 01:00 double-hour totals were kept as recorded. We excluded <strong>7 outage days</strong> (<code>2023-04-18</code>, 11 null hours; <code>2026-11-13..18</code>, 133 consecutive zero hours) and <strong>1 duplicate day</strong> (<code>2025-07-09</code>, identical across all 48 sidewalk-hours to <code>2025-07-02</code>), retaining <strong>1,422 clean days (99.4%)</strong>.</p>

  <h2>Key Findings (Part I: Measurement Regimes &amp; Diurnal Structure)</h2>
  <ul class="finding-list">
    <li><span class="finding-lead">1. Two abrupt regime shifts inverted sidewalk shares and elevated overnight East counts.</span> In Regime 1 (Jan 2023–Jun 2025, <em>n</em> = 911 d), East share averaged <strong>37.4%</strong> (95% CI 37.1–37.6%). On Jul 1, 2025 (Regime 2, <em>n</em> = 199 d), East share jumped from 34.3% (Jun 30) to 69.4% (Jul 1), averaging <strong>71.2%</strong> (CI 70.4–72.0%; <em>p</em> = 3.85&times;10<sup>&minus;17</sup>), while matched Jul–Nov 17:00 West fell &minus;80% (341 &rarr; 69/hr) and 08:00 total rose +48% (362 &rarr; 535/hr). On Jan 17, 2026 (Regime 3, <em>n</em> = 312 d), East share settled at <strong>57.6%</strong> (CI 56.9–58.5%; <em>p</em> = 4.52&times;10<sup>&minus;13</sup>) and 01:00–04:00 East counts rose from <strong>1.76/hr</strong> (27.6% zeros) in R1 to <strong>15.69/hr</strong> (0.0% zeros across 1,248 hrs) vs. 3.83/hr on West.</li>
    <li><span class="finding-lead">2. Bimodal weekday peaks contrast with a weekend afternoon plateau and Saturday 21:00 pulse.</span> Weekdays peak at <strong>08:00</strong> (370/hr) and <strong>17:00</strong> (421/hr) around an 11:00–12:00 trough (109/hr; <strong>3.85&times;</strong> swing), whereas weekends form a 12:00–16:00 plateau (Sat 182–191/hr; Sun 169–190/hr). Peak sidewalk dominance shifted across regimes: R1 was West-dominant in both peaks (64.2% W at 08:00; 74.1% W at 17:00), R2 was East-dominant in both (56.0% E at 08:00; 78.8% E at 17:00), and R3 showed opposing sidewalk splits (<strong>75.2% W</strong> at 08:00; <strong>75.6% E</strong> at 17:00). On Saturdays, 21:00 counts (mean 80.1/hr, median 67.0) exceed 20:00 (mean 73.3/hr, median 55.0) across <strong>63.1%</strong> of 203 Saturdays (Wilcoxon <em>p</em> = 1.41&times;10<sup>&minus;5</sup>).</li>
  </ul>

  <figure>
    <img src="figures/fig1_regimes_and_anomalies.png" alt="Measurement Regimes and Overnight Shift">
    <figcaption><strong>Figure 1.</strong> Daily East sidewalk share (top) and 30-day rolling daily volume with 01:00–04:00 East hourly mean (bottom), highlighting the July 1, 2025 and January 17, 2026 transitions and November 13–18, 2026 outage.</figcaption>
  </figure>

  <figure class="compact">
    <img src="figures/fig2_hourly_profiles_by_regime.png" alt="Hourly Profiles by Regime">
    <figcaption><strong>Figure 2.</strong> Mean hourly crossing profiles by regime (Weekday Total/West/East vs. Weekend Total), showing R2 AM&gt;PM inversion, R3 opposing 08:00/17:00 sidewalk splits, and the R3 01:00–04:00 East baseline shift.</figcaption>
  </figure>

  <div class="footer">
    <span>Fremont Bridge Crossing Investigation (2023–2026)</span>
    <span>Page 1 of 2</span>
  </div>
</div>

<!-- PAGE 2 -->
<div class="page page-break">
  <h2 class="first">Key Findings (Part II: Weekly Dynamics, Seasonality &amp; Observed Growth)</h2>
  <ul class="finding-list">
    <li><span class="finding-lead">3. A Tuesday–Thursday midweek activity pattern persisted while the Monday deficit narrowed.</span> Weekdays average <strong>3,159/day</strong> vs. Saturday <strong>2,184</strong> and Sunday <strong>1,920</strong> (Weekday/Weekend ratio <strong>1.540</strong>; Sat/Sun <strong>1.137</strong>). Tuesday–Thursday averages <strong>3,432/day</strong> (Tue 3,515; Wed 3,434; Thu 3,349), exceeding Monday (2,795; &minus;18.6%) and Friday (2,706; &minus;21.2%). From 2023 to 2026, Monday's deficit relative to Tuesday–Thursday narrowed from <strong>&minus;28.3%</strong> to <strong>&minus;10.9%</strong> (<strong>+17.4 pp</strong>), whereas Friday remained flat (&minus;22.3% &rarr; &minus;19.2%; +3.1 pp), with lower Friday weekday peak periods (&minus;40.1% at 08:00; &minus;35.8% at 17:00) and higher midday (13:00–14:00: +13.7%/+12.2%) and late-evening (23:00: +61.6%) activity.</li>
    <li><span class="finding-lead">4. Observed seasonal differences are larger on weekends than on weekdays.</span> Monthly means peak in July (Weekday 4,406; Sat 3,439; Sun 2,861) and trough in December (Weekday 1,596; Sat 963; Sun 934). Observed Summer (Jun–Aug) to Winter (Dec–Feb) ratios are <strong>2.23&times;</strong> for Weekdays and <strong>2.86&times;</strong> for Weekends (Sat 2.76&times;, Sun 2.98&times;), a <strong>+0.64&times;</strong> difference.</li>
    <li><span class="finding-lead">5. Matched-calendar windows show +35.2% to +38.8% observed daytime growth.</span> From 2023 to 2026, total daily means rose +41.3% in Feb–Jun (2,463 &rarr; 3,480) and +37.8% in Jul–Nov (2,927 &rarr; 4,034); restricting to daytime hours (05:00–23:00) yields <strong>+38.8%</strong> (Feb–Jun) and <strong>+35.2%</strong> (Jul–Nov) observed daytime growth. Of the +510.9/day Feb–Jun 2025&rarr;2026 gain, <strong>86.7%</strong> (+443.1/day) occurred in daytime hours and <strong>13.3%</strong> (+67.8/day) in overnight hours (00:00–04:00).</li>
  </ul>

  <figure class="med">
    <img src="figures/fig4_seasonality_and_yoy_growth.png" alt="Monthly Seasonality and Matched-Window Growth">
    <figcaption><strong>Figure 3.</strong> Monthly crossing means by day type (A) and matched-calendar YoY daily means split into Daytime (05:00–23:00) and Overnight (00:00–04:00) with 95% week-block bootstrap CIs on totals (B).</figcaption>
  </figure>

  <h2>Statistical Validation Summary (Week-Block Bootstrap &amp; Non-Parametric Tests)</h2>
  <table>
    <thead>
      <tr>
        <th style="width:24%;">Analytical Dimension</th>
        <th style="width:28%;">Validation Method</th>
        <th style="width:48%;">Verified Estimate &amp; 95% Confidence Interval / Test Result</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Regime East Share Shifts</strong></td>
        <td>Weekly Mann–Whitney <em>U</em>; block bootstrap</td>
        <td>R1: 37.37% [37.12–37.62%]; R2: 71.25% [70.40–72.05%] (<em>p</em> = 3.85&times;10<sup>&minus;17</sup>); R3: 57.65% [56.90–58.53%] (<em>p</em> = 4.52&times;10<sup>&minus;13</sup>)</td>
      </tr>
      <tr>
        <td><strong>Saturday 21:00 vs. 20:00</strong></td>
        <td>Paired Wilcoxon signed-rank (<em>n</em> = 203)</td>
        <td>21:00 &gt; 20:00 on 63.1% of Saturdays (80.1 vs. 73.3 mean; <em>p</em> = 1.41&times;10<sup>&minus;5</sup>)</td>
      </tr>
      <tr>
        <td><strong>Day-Type &amp; Mon/Fri Gaps</strong></td>
        <td>Stratified week-block bootstrap (<em>r</em><sub>1</sub> = 0.768)</td>
        <td>WD/Wknd: 1.540 [1.488–1.597]; Sat/Sun: 1.137 [1.084–1.192]; Mon gap &Delta;: +17.4 pp [+9.4 to +25.0]; Fri &Delta;: +3.1 pp [&minus;4.6 to +11.1]</td>
      </tr>
      <tr>
        <td><strong>Summer / Winter Ratios</strong></td>
        <td>Stratified week-block bootstrap</td>
        <td>Weekday: 2.23&times; [2.03–2.46]; Weekend: 2.86&times; [2.54–3.23]; Difference: +0.637&times; [+0.376 to +0.923]</td>
      </tr>
      <tr>
        <td><strong>2023–2026 Matched Growth</strong></td>
        <td>Matched-window week-block bootstrap</td>
        <td>Feb–Jun Daytime: +38.8% [+15.0% to +68.2%]; Jul–Nov Daytime: +35.2% [+17.7% to +54.8%]</td>
      </tr>
    </tbody>
  </table>

  <h2>Limitations &amp; Conclusion</h2>
  <div class="two-col">
    <div>
      <ul>
        <li><strong>Unverified sensor causes &amp; directions:</strong> Without maintenance logs, the July 2025 and January 2026 shifts cannot be confirmed as recalibration, relabelling, or detection changes, and East/West labels do not confirm travel directions.</li>
        <li><strong>No trip-purpose or mode split:</strong> Aggregate counts mix bicycles and e-scooters across all bridge users without identifying trip purpose or employment status.</li>
        <li><strong>Growth &amp; weather attribution:</strong> Higher daytime counts do not isolate rider growth, e-scooter uptake, or counter sensitivity, and daily weather data was not incorporated.</li>
      </ul>
    </div>
    <div>
      <p><strong>Conclusion:</strong> Separating 2025–2026 measurement shifts and outage days from continuous counts is essential for interpreting Fremont Bridge trends, revealing consistent temporal patterns alongside substantial observed daytime count growth. Because counter records omit maintenance history, mode split, trip purpose, and daily weather covariates, causal attribution requires linking these counts with external city and weather datasets.</p>
    </div>
  </div>

  <div class="footer">
    <span>Source Analysis: <code>Fremont_Bridge_Analysis.ipynb</code></span>
    <span>Page 2 of 2</span>
  </div>
</div>

</body>
</html>
"""

html_path = ROOT / "report.html"
html_path.write_text(html)
print("Wrote redesigned HTML:", html_path)
print("Wrote Markdown evidence table:", ROOT / "Evidence_Table.md")
