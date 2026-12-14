import pandas as pd
import numpy as np

path = '/Users/aarthi/.gemini/antigravity/scratch/fremont_bridge_analysis/data/Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter_20261214.csv'
df = pd.read_csv(path, dtype=str)
df.columns = ['date_str', 'total_raw', 'west_raw', 'east_raw']
df['dt'] = pd.to_datetime(df['date_str'], format='%m/%d/%Y %I:%M:%S %p')
for raw, num in [('total_raw', 'total'), ('west_raw', 'west'), ('east_raw', 'east')]:
    df[num] = pd.to_numeric(df[raw].str.replace(',', '', regex=False), errors='coerce')

# Quick pre-2023 annual East share context
df['year'] = df['dt'].dt.year
pre_sp = df[df['year'] < 2023].groupby('year')[['total', 'west', 'east']].sum()
pre_sp['east_share'] = pre_sp['east'] / pre_sp['total']
print("=== PRE-2023 ANNUAL CONTEXT (East share) ===")
print(pre_sp.to_string())

# Study period
sp = df[(df['dt'] >= '2023-01-01') & (df['dt'] <= '2026-11-30 23:00:00')].copy()
sp = sp.sort_values('dt').reset_index(drop=True)
sp['date'] = sp['dt'].dt.date
sp['hour'] = sp['dt'].dt.hour
sp['dow'] = sp['dt'].dt.day_of_week
sp['dow_name'] = sp['dt'].dt.day_name()
sp['day_type'] = np.where(sp['dow'] < 5, 'Weekday', np.where(sp['dow'] == 5, 'Saturday', 'Sunday'))
sp['year'] = sp['dt'].dt.year
sp['month'] = sp['dt'].dt.month
sp['ym'] = sp['dt'].dt.to_period('M')

# Define regimes
def get_regime(dt):
    if dt < pd.Timestamp('2025-07-01'):
        return 'R1: 2023-01 to 2025-06'
    elif dt < pd.Timestamp('2026-01-17'):
        return 'R2: 2025-07 to 2026-01-16'
    else:
        return 'R3: 2026-01-17 to 2026-11'

sp['regime'] = sp['dt'].apply(get_regime)

# Exclude known outage days for daily analysis: 2023-04-18 (11 missing hrs) and 2026-11-13..18 (133 zero outage hrs)
outage_dates = {
    pd.Timestamp('2023-04-18').date(),
    pd.Timestamp('2026-11-13').date(),
    pd.Timestamp('2026-11-14').date(),
    pd.Timestamp('2026-11-15').date(),
    pd.Timestamp('2026-11-16').date(),
    pd.Timestamp('2026-11-17').date(),
    pd.Timestamp('2026-11-18').date(),
}
sp['is_outage_day'] = sp['date'].isin(outage_dates)

# Also check overnight (00:00-04:00) by month to see when overnight East jumped
overnight = sp[(~sp['is_outage_day']) & (sp['hour'].isin([0, 1, 2, 3, 4]))].groupby('ym')[['total', 'west', 'east']].mean()
overnight['east_share'] = overnight['east'] / overnight['total']
print("\n=== MONTHLY MEAN OVERNIGHT (00:00-04:00) HOURLY COUNTS ===")
print(overnight.to_string())

# Check daily-level stats on clean days
sp_clean_days = sp[~sp['is_outage_day']].copy()
daily = sp_clean_days.groupby(['date', 'year', 'month', 'dow', 'dow_name', 'day_type', 'regime']).agg(
    total=('total', 'sum'),
    west=('west', 'sum'),
    east=('east', 'sum')
).reset_index()
daily['east_share'] = daily['east'] / daily['total']

print("\n=== REGIME SUMMARY (DAILY) ===")
reg_sum = daily.groupby('regime').agg(
    n_days=('date', 'count'),
    mean_total=('total', 'mean'),
    median_total=('total', 'median'),
    mean_west=('west', 'mean'),
    mean_east=('east', 'mean'),
    mean_east_share=('east_share', 'mean'),
    sd_east_share=('east_share', 'std'),
    iqr_east_share=('east_share', lambda x: x.quantile(0.75) - x.quantile(0.25))
)
print(reg_sum.to_string())

print("\n=== REGIME x DAY_TYPE EAST SHARE & TOTAL ===")
reg_dt = daily.groupby(['regime', 'day_type']).agg(
    n_days=('date', 'count'),
    mean_total=('total', 'mean'),
    median_total=('total', 'median'),
    mean_west=('west', 'mean'),
    mean_east=('east', 'mean'),
    mean_east_share=('east_share', 'mean')
)
print(reg_dt.to_string())

print("\n=== 7-DAY WEEKLY PATTERNS (ALL CLEAN DAYS, AND BY YEAR) ===")
dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
wk_all = daily.groupby('dow_name')['total'].agg(['count', 'mean', 'median', 'std', lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)]).reindex(dow_order)
wk_all.columns = ['n', 'mean', 'median', 'std', 'q25', 'q75']
wk_all['iqr'] = wk_all['q75'] - wk_all['q25']
wk_all['cv'] = wk_all['std'] / wk_all['mean']
print(wk_all.to_string())

print("\n=== 7-DAY MEAN & MEDIAN BY YEAR ===")
wk_yr_mean = daily.pivot_table(index='dow_name', columns='year', values='total', aggfunc='mean').reindex(dow_order)
print("Mean by Year x DOW:")
print(wk_yr_mean.round(1).to_string())
wk_yr_med = daily.pivot_table(index='dow_name', columns='year', values='total', aggfunc='median').reindex(dow_order)
print("\nMedian by Year x DOW:")
print(wk_yr_med.round(1).to_string())

# Check hourly profiles by Regime x DayType
print("\n=== HOURLY PROFILES BY REGIME x DAY_TYPE (TOTAL, WEST, EAST) ===")
hr_prof = sp_clean_days.groupby(['regime', 'day_type', 'hour'])[['total', 'west', 'east']].mean().reset_index()
for reg in hr_prof['regime'].unique():
    print(f"\n--- {reg} ---")
    sub = hr_prof[hr_prof['regime'] == reg]
    piv = sub.pivot(index='hour', columns='day_type', values=['total', 'west', 'east'])
    print(piv.round(1).to_string())
