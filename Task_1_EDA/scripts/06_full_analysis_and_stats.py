import pandas as pd
import numpy as np
from scipy import stats

path = '/Users/aarthi/.gemini/antigravity/scratch/fremont_bridge_analysis/data/Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter_20261214.csv'
df = pd.read_csv(path, dtype=str)
df.columns = ['date_str', 'total_raw', 'west_raw', 'east_raw']
df['dt'] = pd.to_datetime(df['date_str'], format='%m/%d/%Y %I:%M:%S %p')
for raw, num in [('total_raw', 'total'), ('west_raw', 'west'), ('east_raw', 'east')]:
    df[num] = pd.to_numeric(df[raw].str.replace(',', '', regex=False), errors='coerce')

sp = df[(df['dt'] >= '2023-01-01') & (df['dt'] <= '2026-11-30 23:00:00')].copy()
sp = sp.sort_values('dt').reset_index(drop=True)
sp['date'] = sp['dt'].dt.date
sp['hour'] = sp['dt'].dt.hour
sp['dow'] = sp['dt'].dt.day_of_week
sp['dow_name'] = sp['dt'].dt.day_name()
sp['day_type'] = np.where(sp['dow'] < 5, 'Weekday', np.where(sp['dow'] == 5, 'Saturday', 'Sunday'))
sp['year'] = sp['dt'].dt.year
sp['month'] = sp['dt'].dt.month

def get_regime(dt):
    if dt < pd.Timestamp('2025-07-01'):
        return 'R1'
    elif dt < pd.Timestamp('2026-01-17'):
        return 'R2'
    else:
        return 'R3'
sp['regime'] = sp['dt'].apply(get_regime)

# Outage + duplicate date flags
outage_dates = {
    pd.Timestamp('2023-04-18').date(),
    pd.Timestamp('2026-11-13').date(), pd.Timestamp('2026-11-14').date(),
    pd.Timestamp('2026-11-15').date(), pd.Timestamp('2026-11-16').date(),
    pd.Timestamp('2026-11-17').date(), pd.Timestamp('2026-11-18').date(),
}
dup_dates = {pd.Timestamp('2025-07-09').date()}
exclude_dates = outage_dates | dup_dates

clean = sp[~sp['date'].isin(exclude_dates)].copy()

daily = clean.groupby(['date', 'year', 'month', 'dow', 'dow_name', 'day_type', 'regime']).agg(
    total=('total', 'sum'),
    west=('west', 'sum'),
    east=('east', 'sum'),
    n_valid=('total', lambda s: s.notna().sum())
).reset_index()
daily['east_share'] = daily['east'] / daily['total']
daily['date_dt'] = pd.to_datetime(daily['date'])

print("=== CLEAN DAILY COUNT ===", len(daily), "days (excluded 7 outage + 1 duplicate = 8 days out of 1430)")

# A. WEEKLY PATTERNS: Mon/Fri vs Tue-Thu across years
daily['wk_group'] = np.where(daily['dow'].isin([1,2,3]), 'Tue-Thu',
                    np.where(daily['dow'] == 0, 'Monday',
                    np.where(daily['dow'] == 4, 'Friday',
                    np.where(daily['dow'] == 5, 'Saturday', 'Sunday'))))

print("\n=== WEEKLY GROUP MEANS & MEDIANS BY YEAR ===")
wg_order = ['Monday', 'Tue-Thu', 'Friday', 'Saturday', 'Sunday']
print(daily.groupby(['year', 'wk_group'])['total'].agg(['count', 'mean', 'median', 'std']).unstack(0).reindex(wg_order).round(1).to_string())

# Tue-Thu vs Mon/Fri ratio and Sat vs Sun ratio by year
print("\n=== RATIOS BY YEAR ===")
for yr in [2023, 2024, 2025, 2026]:
    sub = daily[daily['year'] == yr]
    twt = sub[sub['dow'].isin([1,2,3])]['total'].mean()
    mf = sub[sub['dow'].isin([0,4])]['total'].mean()
    mon = sub[sub['dow'] == 0]['total'].mean()
    fri = sub[sub['dow'] == 4]['total'].mean()
    wd = sub[sub['dow'] < 5]['total'].mean()
    sat = sub[sub['dow'] == 5]['total'].mean()
    sun = sub[sub['dow'] == 6]['total'].mean()
    print(f"{yr}: Tue-Thu={twt:.1f}, Mon={mon:.1f} ({(mon/twt-1)*100:+.1f}%), Fri={fri:.1f} ({(fri/twt-1)*100:+.1f}%), Mon/Fri avg={mf:.1f} (Tue-Thu/MonFri={twt/mf:.3f}); Sat={sat:.1f}, Sun={sun:.1f} (Sat/Sun={sat/sun:.3f}); Wd/Wknd={wd/((sat+sun)/2):.3f}")

# B. WEEKDAY SUB-GROUP HOURLY PROFILES (Mon vs Tue-Thu vs Fri)
print("\n=== WEEKDAY SUB-GROUP HOURLY PROFILE (ALL CLEAN) ===")
clean['wd_sub'] = np.where(clean['dow'].isin([1,2,3]), 'Tue-Thu',
                  np.where(clean['dow'] == 0, 'Monday',
                  np.where(clean['dow'] == 4, 'Friday', 'Weekend')))
wd_hr = clean[clean['dow'] < 5].groupby(['wd_sub', 'hour'])['total'].mean().unstack(0)[['Monday', 'Tue-Thu', 'Friday']]
wd_hr['Mon_vs_TWT_%'] = (wd_hr['Monday']/wd_hr['Tue-Thu'] - 1)*100
wd_hr['Fri_vs_TWT_%'] = (wd_hr['Friday']/wd_hr['Tue-Thu'] - 1)*100
print(wd_hr.round(1).to_string())

# D. SEASONALITY: WEEKDAY vs WEEKEND BY MONTH (2023-2026)
print("\n=== SEASONALITY: MEAN DAILY BY MONTH x DAY_TYPE ===")
mo_dt = daily.groupby(['month', 'day_type'])['total'].agg(['mean', 'median']).unstack(1)
print(mo_dt.round(1).to_string())

# Summer (Jun-Aug) vs Winter (Dec-Feb) by day_type
daily['season'] = np.where(daily['month'].isin([6,7,8]), 'Summer (Jun-Aug)',
                  np.where(daily['month'].isin([12,1,2]), 'Winter (Dec-Feb)',
                  np.where(daily['month'].isin([3,4,5]), 'Spring (Mar-May)', 'Fall (Sep-Nov)')))
print("\n=== SEASONAL MEANS & MEDIANS BY DAY_TYPE ===")
seas = daily.groupby(['day_type', 'season'])['total'].agg(['count', 'mean', 'median', lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)])
seas.columns = ['n', 'mean', 'median', 'q25', 'q75']
print(seas.round(1).to_string())

for dt_grp in ['Weekday', 'Saturday', 'Sunday']:
    s_sum = daily[(daily['day_type']==dt_grp) & (daily['season']=='Summer (Jun-Aug)')]['total']
    s_win = daily[(daily['day_type']==dt_grp) & (daily['season']=='Winter (Dec-Feb)')]['total']
    print(f"{dt_grp}: Summer mean={s_sum.mean():.1f} (med={s_sum.median():.1f}) vs Winter mean={s_win.mean():.1f} (med={s_win.median():.1f}), ratio mean={s_sum.mean()/s_win.mean():.2f}x, med={s_sum.median()/s_win.median():.2f}x")

# D2. YEAR-OVER-YEAR COMPARISONS ON MATCHED CALENDAR WINDOWS (Feb-Jun and Jul-Nov, excluding 2023-04-18, 2025-07-09, 2026-11-13..18)
print("\n=== YOY MATCHED WINDOW: FEB-JUN (Months 2-6) ===")
fj = daily[daily['month'].isin([2,3,4,5,6])]
print(fj.groupby(['year', 'day_type'])['total'].agg(['count', 'mean', 'median']).round(1).to_string())
print("Feb-Jun overall by year:")
print(fj.groupby('year')[['total', 'west', 'east']].agg(['mean', 'median']).round(1).to_string())

print("\n=== YOY MATCHED WINDOW: JUL-NOV (Months 7-11) ===")
jn = daily[daily['month'].isin([7,8,9,10,11])]
print(jn.groupby(['year', 'day_type'])['total'].agg(['count', 'mean', 'median']).round(1).to_string())
print("Jul-Nov overall by year:")
print(jn.groupby('year')[['total', 'west', 'east']].agg(['mean', 'median']).round(1).to_string())

# E. REGIME 3 DAYTIME vs OVERNIGHT CONTRIBUTION TO 2026 GROWTH (Feb-Jun 2026 vs Feb-Jun 2025)
print("\n=== FEB-JUN 2025 vs 2026 DECOMPOSITION BY HOUR BAND ===")
fj_hr = clean[clean['month'].isin([2,3,4,5,6]) & clean['year'].isin([2025, 2026])].copy()
fj_hr['band'] = np.where(fj_hr['hour'].isin([0,1,2,3,4]), 'Overnight (00-04)',
                np.where(fj_hr['hour'].isin([7,8,9]), 'AM Peak (07-09)',
                np.where(fj_hr['hour'].isin([16,17,18]), 'PM Peak (16-18)', 'Other Daytime')))
band_sum = fj_hr.groupby(['year', 'band'])[['total', 'west', 'east']].mean().unstack(0)
print(band_sum.round(2).to_string())
# Daily sum contribution by band
fj_day_band = fj_hr.groupby(['date', 'year', 'band'])['total'].sum().unstack('band').fillna(0)
print("\nMean daily total by band (Feb-Jun 2025 vs 2026):")
print(fj_day_band.groupby('year').mean().round(1).to_string())
diff_band = fj_day_band.groupby('year').mean().loc[2026] - fj_day_band.groupby('year').mean().loc[2025]
print("2026 - 2025 daily diff by band:\n", diff_band.round(1))
print("Total daily diff:", diff_band.sum().round(1), "Overnight share of diff:", (diff_band['Overnight (00-04)']/diff_band.sum()*100).round(1), "%")
