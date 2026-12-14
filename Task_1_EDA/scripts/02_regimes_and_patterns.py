import pandas as pd
import numpy as np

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
sp['dow'] = sp['dt'].dt.dayofweek
sp['dow_name'] = sp['dt'].dt.day_name()
sp['ym'] = sp['dt'].dt.to_period('M')

# Flag outage days: 2023-04-18 (11 nulls), 2026-11-13..2026-11-18 (133 consecutive zeros)
# Let's inspect 2026-11-12 to 2026-11-20 hourly
print("=== NOV 2026 OUTAGE BOUNDARIES ===")
nov_sub = sp[(sp['dt'] >= '2026-11-12 18:00:00') & (sp['dt'] <= '2026-11-19 06:00:00')]
print(nov_sub[['dt', 'total', 'west', 'east']].to_string(index=False))

# Check around July 1, 2025 (June 15 to July 15, 2025)
print("\n=== DAILY AROUND JULY 1, 2025 (2025-06-20 to 2025-07-10) ===")
daily = sp.groupby('date').agg(
    total=('total', 'sum'),
    west=('west', 'sum'),
    east=('east', 'sum'),
    n_valid=('total', lambda s: s.notna().sum())
).reset_index()
daily['date_dt'] = pd.to_datetime(daily['date'])
daily['east_share'] = daily['east'] / daily['total']
daily['dow'] = daily['date_dt'].dt.day_name().str[:3]
print(daily[(daily['date_dt'] >= '2025-06-20') & (daily['date_dt'] <= '2025-07-10')][['date', 'dow', 'total', 'west', 'east', 'east_share']].to_string(index=False))

# Check around Jan 17, 2026 (Jan 05 to Jan 31, 2026)
print("\n=== DAILY AROUND JAN 17, 2026 (2026-01-05 to 2026-01-31) ===")
print(daily[(daily['date_dt'] >= '2026-01-05') & (daily['date_dt'] <= '2026-01-31')][['date', 'dow', 'total', 'west', 'east', 'east_share']].to_string(index=False))

# Check hourly around 2025-06-30 to 2025-07-02 and 2026-01-16 to 2026-01-18
print("\n=== HOURLY AROUND 2025-07-01 ===")
print(sp[(sp['dt'] >= '2025-06-30 12:00:00') & (sp['dt'] <= '2025-07-02 12:00:00')][['dt', 'total', 'west', 'east']].to_string(index=False))

print("\n=== HOURLY AROUND 2026-01-17 ===")
print(sp[(sp['dt'] >= '2026-01-16 12:00:00') & (sp['dt'] <= '2026-01-18 12:00:00')][['dt', 'total', 'west', 'east']].to_string(index=False))

# Monthly summary across 2023-01 to 2026-11 (excluding 2023-04-18 and 2026-11-13..18 for clean daily averages)
clean_daily = daily[~daily['date'].isin([
    pd.Timestamp('2023-04-18').date(),
    pd.Timestamp('2026-11-13').date(),
    pd.Timestamp('2026-11-14').date(),
    pd.Timestamp('2026-11-15').date(),
    pd.Timestamp('2026-11-16').date(),
    pd.Timestamp('2026-11-17').date(),
    pd.Timestamp('2026-11-18').date(),
])].copy()
clean_daily['ym'] = clean_daily['date_dt'].dt.to_period('M')
monthly = clean_daily.groupby('ym').agg(
    days=('date', 'count'),
    mean_total=('total', 'mean'),
    mean_west=('west', 'mean'),
    mean_east=('east', 'mean'),
    median_east_share=('east_share', 'median')
).reset_index()
monthly['east_share_agg'] = monthly['mean_east'] / monthly['mean_total']
print("\n=== MONTHLY SUMMARY (CLEAN COMPLETE-ISH DAYS) ===")
print(monthly.to_string(index=False))
