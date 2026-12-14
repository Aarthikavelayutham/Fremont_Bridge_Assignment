# Fremont Bridge Crossing Investigation & Univariate Forecasting

Independent technical investigation and univariate 7-day demand forecasting of bicycle and scooter crossings on Seattle's Fremont Bridge, organised into two reproducible task workspaces:

- **Task 1 – Insights (`Task_1_EDA/`):** Exploratory Data Analysis & Measurement Regime Investigation (`Jan 1, 2023 – Nov 30, 2026`)
- **Task 2 – Forecasting (`Task_2_Forecasting/`):** Strictly Univariate `Total` Forecasting (`Dec 1–7, 2026` from `Nov 30, 2026` origin)

---

## Dataset

- **Source:** City of Seattle Open Data Portal — *Fremont Bridge - Combined Bicycle and Scooter Counter* ([data.seattle.gov](https://data.seattle.gov/)), maintained by the Seattle Department of Transportation (SDOT).
- **License:** Designated **Public Domain** under the City of Seattle Open Data Terms of Use (free to use, copy, and redistribute; provided as-is without warranties).
- **Coverage in this repository:** `124,139` hourly observations from `Oct 2, 2012 13:00` through `Nov 30, 2026 23:00` (local Seattle clock time, `America/Los_Angeles`).
- **Columns:** Hourly `Total`, `West` sidewalk, and `East` sidewalk counts (Task 2 strictly restricts ingestion to `Date` and `Total` only).

---

## Folder Structure

```text
Fremont_Bridge_Assignment/
├── README.md
├── .gitignore
├── Task_1_EDA/
│   ├── analysis.ipynb              # Executed Task 1 exploratory & statistical notebook
│   ├── technical_report.pdf        # 2-page A4 Task 1 technical report
│   ├── Evidence_Table.md           # Structured 5-finding evidence summary
│   ├── report.html                 # Source HTML for Task 1 report
│   ├── data/                       # Source counter CSV
│   ├── figures/                    # Task 1 publication figures (fig1–fig4)
│   ├── outputs/                    # evidence_table.csv, metrics_summary.json
│   └── scripts/                    # Exploratory & build scripts
└── Task_2_Forecasting/
    ├── forecasting.ipynb           # Executed Task 2 forecasting notebook (Total only)
    ├── technical_report.pdf        # 2-page A4 Task 2 technical report
    ├── task2_report.html           # Source HTML for Task 2 report
    ├── data/                       # Source counter CSV
    ├── figures/                    # Task 2 figures (task2_fig1–task2_fig3)
    ├── outputs/                    # Backtest comparison, forecasts CSV, metrics JSON
    └── scripts/                    # Notebook & report generator scripts
```

---

## Task 1 – Insights (`Task_1_EDA/`)

- **Study Window & Audit:** `34,320` hourly observations across `1,430` calendar days (`Jan 1, 2023 – Nov 30, 2026`). Retained `1,422` clean days (`99.4%`) after excluding `7` outage days (`2023-04-18` with 11 null hours; `2026-11-13` to `2026-11-18` with 133 consecutive zero hours) and `1` duplicate day (`2025-07-09`, identical to `2025-07-02`).
- **Key Findings:**
  1. **Abrupt Regime Shifts:** Two transitions on **July 1, 2025** and **January 17, 2026** altered East sidewalk share (`37.4%` → `71.2%`, `p = 3.85e-17` → `57.6%`, `p = 4.52e-13`) and elevated `01:00–04:00` East counts (`1.76/hr` → `15.69/hr`, `0.0%` zeros in Regime 3).
  2. **Diurnal Structure & Saturday 21:00 Pulse:** Weekdays exhibit sharp bimodal peaks at `08:00` (`370/hr`) and `17:00` (`421/hr`) vs. an `11:00–12:00` trough (`109/hr`; `3.85×` swing), whereas weekends form a `12:00–16:00` plateau (`Sat 182–191/hr`; `Sun 169–190/hr`). Saturday `21:00` (`80.1/hr`) exceeds `20:00` (`73.3/hr`) across `63.1%` of 203 Saturdays (Wilcoxon `p = 1.41e-05`).
  3. **Midweek Activity Pattern & Narrowing Monday Deficit:** Tuesday–Thursday averages `3,432/day` vs. Monday (`2,795`, `−18.6%`) and Friday (`2,706`, `−21.2%`). Between 2023 and 2026, Monday's deficit relative to Tuesday–Thursday narrowed from `−28.3%` to `−10.9%` (`+17.4 pp`, 95% week-block bootstrap CI `+9.4 to +25.0 pp`), while Friday stayed flat (`−22.3%` → `−19.2%`).
  4. **Observed Seasonal Differences:** Summer (`Jun–Aug`) vs. Winter (`Dec–Feb`) ratios are `2.23×` (CI `2.03–2.46`) on weekdays and `2.86×` (CI `2.54–3.23`) on weekends (`+0.64×` difference).
  5. **Observed Daytime Growth:** Matched-calendar daytime (`05:00–23:00`) crossings rose `+38.8%` (Feb–Jun, CI `+15.0% to +68.2%`) and `+35.2%` (Jul–Nov, CI `+17.7% to +54.8%`) from 2023 to 2026.

---

## Task 2 – Forecasting (`Task_2_Forecasting/`)

- **Objective & Leakage Control:** Forecast daily `Total` crossings for **December 1–7, 2026** from a **November 30, 2026** origin using strictly univariate `Total` counts (`<= 2026-11-30 23:00:00`).
- **Preprocessing:** Masked `10` incomplete, duplicate, or outage days as `NaN` (`2013-06-14`, `2015-04-21`, `2023-04-18`, `2025-07-09`, and `2026-11-13..18`), retained March DST `02:00` `NaN`s without zero-filling, and used the `Jan 1, 2023 – Nov 30, 2026` expansion regime (`1,430` days). SARIMA models absorb `NaN` gaps via the Kalman filter; ETS models use causal prior-week lookback (`t − 7k`) inside each training slice.
- **Rolling-Origin Validation (`94` weekly windows / `658` forecast days, `2025-01-05` to `2026-11-01`):**

| Model (Univariate `Total`) | MAE | RMSE | MAE vs. Naive | RMSE vs. Naive | Win Rate |
|---|---:|---:|---:|---:|---:|
| Seasonal Naive (`t − 7`) | 722.1 | 982.7 | Baseline | Baseline | — |
| `ETS(A,N,A)` | 598.2 | 770.7 | −17.2% | −21.6% | 75.5% |
| `ETS(A,Ad,A)` | 599.1 | 770.9 | −17.0% | −21.6% | 74.5% |
| `SARIMA(0,1,1)(0,1,1)[7]` | 602.4 | 773.0 | −16.6% | −21.3% | 74.5% |
| **`SARIMA(1,1,1)(1,1,1)[7]` (Selected)** | **583.7** | **765.3** | **−19.2%** | **−22.1%** | **76.6%** |

- **December 1–7, 2026 Forecast Summary:** `SARIMA(1,1,1)(1,1,1)[7]` forecasts **`14,062`** total crossings (`2,009/day` mean, strictly positive `80%` prediction intervals with `76.3%` empirical backtest coverage), compared with **`10,772`** from Seasonal Naive (`Nov 24–30` actuals, including `Nov 26` Thanksgiving at `765`).

---

## Tools & Reproducibility

- **Stack:** Python 3.14, `pandas`, `numpy`, `scipy`, `statsmodels`, `matplotlib`, `jupyter` / `nbconvert`.
- To re-run either notebook cleanly from its own directory:
  ```bash
  cd Task_1_EDA
  jupyter nbconvert --to notebook --execute analysis.ipynb

  cd ../Task_2_Forecasting
  jupyter nbconvert --to notebook --execute forecasting.ipynb
  ```

---

## Limitations

- **No sensor maintenance logs or mode/trip-purpose surveys:** Physical causes of the July 2025 and January 2026 shifts (recalibration, relabelling, firmware, or e-scooter capture), travel directions from East/West labels, bicycle vs. e-scooter splits, and rider trip purposes cannot be established from counter totals alone.
- **No daily weather or holiday covariates:** Observed seasonal differences and Task 2 univariate forecasts do not incorporate daily precipitation, temperature, or explicit holiday indicators; residuals show mild left skew (`−0.497`) and seasonal spread (`Winter SD 519.6` vs. `Summer SD 606.6`).
