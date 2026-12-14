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

def get_regime(dt):
    if dt < pd.Timestamp('2025-07-01'):
        return 'R1'
    elif dt < pd.Timestamp('2026-01-17'):
        return 'R2'
    else:
        return 'R3'
sp['regime'] = sp['dt'].apply(get_regime)

# 1. CHECK FOR DUPLICATE DAILY PROFILES (24-hour vectors)
piv_w = sp.pivot(index='date', columns='hour', values='west').fillna(-1)
piv_w.columns = [f'w_{c}' for c in piv_w.columns]
piv_e = sp.pivot(index='date', columns='hour', values='east').fillna(-1)
piv_e.columns = [f'e_{c}' for c in piv_e.columns]
combined_vec = pd.concat([piv_w, piv_e], axis=1)
# Ignore all-zero outage days
non_zero_days = combined_vec[combined_vec.sum(axis=1) > 0]
dup_mask = non_zero_days.duplicated(keep=False)
print("=== DUPLICATE 24-HOUR (WEST+EAST) DAY VECTORS ===")
print("Count of duplicate non-zero days:", dup_mask.sum())
if dup_mask.any():
    dups = non_zero_days[dup_mask]
    # group identical rows
    for _, grp in dups.groupby(list(dups.columns)):
        print("Identical days:", grp.index.tolist(), "Total:", sp[sp['date'].isin(grp.index)].groupby('date')['total'].sum().to_dict())

# Also check consecutive identical hours (flatlined non-zero readings >= 3 hours)
sp['we_pair'] = list(zip(sp['west'], sp['east']))
sp['pair_run'] = (sp['we_pair'] != sp['we_pair'].shift()).cumsum()
pair_runs = sp[sp['total'] > 0].groupby('pair_run').agg(
    start=('dt', 'min'), end=('dt', 'max'), hours=('dt', 'count'),
    west=('west', 'first'), east=('east', 'first')
).reset_index(drop=True)
print("\nConsecutive identical non-zero (west, east) runs >= 3 hours:")
print(pair_runs[pair_runs['hours'] >= 3].to_string(index=False))

# Check hourly profile of 2025-07-02 vs 2025-07-09
print("\n2025-07-02 vs 2025-07-09 side by side (hours 0..11):")
d1 = sp[sp['date'] == pd.Timestamp('2025-07-02').date()][['hour','total','west','east']].set_index('hour')
d2 = sp[sp['date'] == pd.Timestamp('2025-07-09').date()][['hour','total','west','east']].set_index('hour')
print(pd.concat([d1, d2], axis=1, keys=['2025-07-02', '2025-07-09']).head(12).to_string())

# 2. Check overnight East distribution by regime (hours 1..4)
print("\n=== OVERNIGHT (01:00-04:00) EAST DISTRIBUTION BY REGIME ===")
on_clean = sp[(sp['hour'].isin([1,2,3,4])) & (~sp['date'].isin([pd.Timestamp('2026-11-13').date(), pd.Timestamp('2026-11-14').date(), pd.Timestamp('2026-11-15').date(), pd.Timestamp('2026-11-16').date(), pd.Timestamp('2026-11-17').date(), pd.Timestamp('2026-11-18').date(), pd.Timestamp('2023-04-18').date()]))]
for r in ['R1', 'R2', 'R3']:
    sub = on_clean[on_clean['regime'] == r]
    print(f"{r} East (n={len(sub)}): zero%={(sub['east']==0).mean()*100:.1f}%, min={sub['east'].min()}, p10={sub['east'].quantile(0.1)}, med={sub['east'].median()}, mean={sub['east'].mean():.2f}, p90={sub['east'].quantile(0.9)}, max={sub['east'].max()}")
    print(f"{r} West (n={len(sub)}): zero%={(sub['west']==0).mean()*100:.1f}%, min={sub['west'].min()}, p10={sub['west'].quantile(0.1)}, med={sub['west'].median()}, mean={sub['west'].mean():.2f}, p90={sub['west'].quantile(0.9)}, max={sub['west'].max()}")

# 3. Check unusual spike days: 2026-02-11, 2026-01-16, 2025-04-05, 2026-07-04
print("\n=== HOURLY PROFILES OF NOTABLE ANOMALY DAYS ===")
for d_str in ['2026-01-16', '2026-02-11', '2025-04-05', '2026-07-04']:
    sub = sp[sp['date'] == pd.Timestamp(d_str).date()][['hour', 'total', 'west', 'east']]
    print(f"\n--- {d_str} ({pd.Timestamp(d_str).day_name()}) total={sub['total'].sum():.0f} ---")
    print(sub.set_index('hour').T.to_string())

# 4. Check Saturday 21:00 > 20:00 across months and years
outage_dates = {
    pd.Timestamp('2023-04-18').date(),
    pd.Timestamp('2026-11-13').date(), pd.Timestamp('2026-11-14').date(),
    pd.Timestamp('2026-11-15').date(), pd.Timestamp('2026-11-16').date(),
    pd.Timestamp('2026-11-17').date(), pd.Timestamp('2026-11-18').date(),
}
clean = sp[~sp['date'].isin(outage_dates)].copy()
sat_20_21 = clean[(clean['day_type'] == 'Saturday') & (clean['hour'].isin([19, 20, 21]))].pivot(index='date', columns='hour', values='total')
print("\n=== SATURDAY 21:00 > 20:00 CHECK ===")
print("Pct of Saturdays where h21 > h20:", (sat_20_21[21] > sat_20_21[20]).mean()*100)
sat_20_21['year'] = pd.to_datetime(sat_20_21.index).year
sat_20_21['month'] = pd.to_datetime(sat_20_21.index).month
print("By year mean h19, h20, h21:")
print(sat_20_21.groupby('year')[[19, 20, 21]].agg(['mean', 'median']).round(1).to_string())
print("By season (May-Sep vs Oct-Apr):")
sat_20_21['warm'] = sat_20_21['month'].isin([5,6,7,8,9])
print(sat_20_21.groupby('warm')[[19, 20, 21]].agg(['mean', 'median']).round(1).to_string())
