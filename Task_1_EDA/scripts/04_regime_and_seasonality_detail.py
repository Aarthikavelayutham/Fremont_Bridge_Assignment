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
sp['dow'] = sp['dt'].dt.day_of_week
sp['dow_name'] = sp['dt'].dt.day_name()
sp['day_type'] = np.where(sp['dow'] < 5, 'Weekday', np.where(sp['dow'] == 5, 'Saturday', 'Sunday'))
sp['year'] = sp['dt'].dt.year
sp['month'] = sp['dt'].dt.month

outage_dates = {
    pd.Timestamp('2023-04-18').date(),
    pd.Timestamp('2026-11-13').date(),
    pd.Timestamp('2026-11-14').date(),
    pd.Timestamp('2026-11-15').date(),
    pd.Timestamp('2026-11-16').date(),
    pd.Timestamp('2026-11-17').date(),
    pd.Timestamp('2026-11-18').date(),
}
clean = sp[~sp['date'].isin(outage_dates)].copy()

# 1. Exact daily change points in East share and overnight (00-04) East counts
daily = clean.groupby(['date', 'year', 'month', 'day_type', 'dow_name']).agg(
    total=('total', 'sum'),
    west=('west', 'sum'),
    east=('east', 'sum')
).reset_index()
daily['east_share'] = daily['east'] / daily['total']
daily['date_dt'] = pd.to_datetime(daily['date'])

overnight_d = clean[clean['hour'].isin([0,1,2,3,4])].groupby('date')[['total','west','east']].mean().reset_index()
overnight_d.columns = ['date', 'on_tot', 'on_west', 'on_east']
daily = daily.merge(overnight_d, on='date')

print("=== OVERNIGHT EAST JUMP: DAILY 2025-12-25 to 2026-02-15 ===")
sub_on = daily[(daily['date_dt'] >= '2025-12-25') & (daily['date_dt'] <= '2026-02-15')]
print(sub_on[['date', 'dow_name', 'total', 'west', 'east', 'east_share', 'on_west', 'on_east']].round(2).to_string(index=False))

print("\n=== OVERNIGHT EAST JUMP: DAILY 2025-06-25 to 2025-07-15 ===")
sub_on2 = daily[(daily['date_dt'] >= '2025-06-25') & (daily['date_dt'] <= '2025-07-15')]
print(sub_on2[['date', 'dow_name', 'total', 'west', 'east', 'east_share', 'on_west', 'on_east']].round(2).to_string(index=False))

# 2. Same-season comparison: Jul-Nov (months 7..11) across 2023, 2024, 2025 (R2!), 2026 (R3!)
print("\n=== SAME-SEASON JUL-NOV WEEKDAY HOURLY PROFILE BY YEAR ===")
jul_nov_wd = clean[(clean['month'].isin([7,8,9,10,11])) & (clean['day_type'] == 'Weekday')]
piv_jn = jul_nov_wd.groupby(['year', 'hour'])[['total', 'west', 'east']].mean().unstack(level=0)
print(piv_jn.round(1).to_string())

# 3. Same-season Feb-Jun (months 2..6) across 2023, 2024, 2025 (R1), 2026 (R3)
print("\n=== SAME-SEASON FEB-JUN WEEKDAY HOURLY PROFILE BY YEAR ===")
feb_jun_wd = clean[(clean['month'].isin([2,3,4,5,6])) & (clean['day_type'] == 'Weekday')]
piv_fj = feb_jun_wd.groupby(['year', 'hour'])[['total', 'west', 'east']].mean().unstack(level=0)
print(piv_fj.round(1).to_string())

# 4. Check Saturday evening spikes (hour 19, 21)
print("\n=== TOP 15 HIGHEST SATURDAY HOURS 19-22 ===")
sat_eve = clean[(clean['day_type'] == 'Saturday') & (clean['hour'].isin([19,20,21,22]))]
print(sat_eve.sort_values('total', ascending=False).head(15)[['dt', 'hour', 'total', 'west', 'east']].to_string(index=False))

# Check hourly medians on Saturday vs mean to see if spikes are outliers or consistent
print("\n=== SATURDAY HOURLY MEAN VS MEDIAN (ALL CLEAN) ===")
sat_hm = clean[clean['day_type'] == 'Saturday'].groupby('hour')['total'].agg(['mean', 'median', 'max'])
print(sat_hm.round(1).to_string())

# 5. Check top 15 single-hour anomalies overall
print("\n=== TOP 15 HIGHEST SINGLE HOURS OVERALL ===")
print(clean.sort_values('total', ascending=False).head(15)[['dt', 'dow_name', 'total', 'west', 'east']].to_string(index=False))

# 6. Check unusual low weekday totals (< 1000) and unusual high weekend totals (> 4500)
print("\n=== UNUSUALLY LOW WEEKDAYS (< 1000) ===")
print(daily[(daily['day_type'] == 'Weekday') & (daily['total'] < 1000)].sort_values('total')[['date', 'dow_name', 'total', 'west', 'east']].to_string(index=False))

print("\n=== UNUSUALLY HIGH WEEKENDS (> 4500) ===")
print(daily[(daily['day_type'] != 'Weekday') & (daily['total'] > 4500)].sort_values('total', ascending=False)[['date', 'dow_name', 'total', 'west', 'east']].to_string(index=False))
