import pandas as pd
import numpy as np

path = '/Users/aarthi/.gemini/antigravity/scratch/fremont_bridge_analysis/data/Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter_20261214.csv'
df = pd.read_csv(path, dtype=str)
df.columns = ['date_str', 'total_raw', 'west_raw', 'east_raw']
df['dt'] = pd.to_datetime(df['date_str'], format='%m/%d/%Y %I:%M:%S %p')

print("=== RAW DATASET OVERVIEW ===")
print("Total rows:", len(df))
print("Date range:", df['dt'].min(), "to", df['dt'].max())
print("Duplicate timestamps:", df['dt'].duplicated().sum())

# Check non-digit values in numeric columns
for col in ['total_raw', 'west_raw', 'east_raw']:
    s = df[col].dropna()
    non_digits = s[~s.str.match(r'^\d+$')]
    print(f"{col}: nulls={df[col].isna().sum()}, non-pure-digits={len(non_digits)}")
    if len(non_digits) > 0:
        print("  Sample non-pure-digits:", non_digits.head(10).tolist())

# Parse properly (strip commas if any)
for raw, num in [('total_raw', 'total'), ('west_raw', 'west'), ('east_raw', 'east')]:
    df[num] = pd.to_numeric(df[raw].str.replace(',', '', regex=False), errors='coerce')
    # Check if coercion created new NaNs
    new_nan = df[raw].notna() & df[num].isna()
    if new_nan.any():
        print(f"New NaNs after parsing {raw}:", df.loc[new_nan, ['date_str', raw]])

# Check study period
sp = df[(df['dt'] >= '2023-01-01') & (df['dt'] <= '2026-11-30 23:00:00')].copy()
sp = sp.sort_values('dt').reset_index(drop=True)
print("\n=== STUDY PERIOD (2023-01-01 to 2026-11-30) ===")
print("Rows in SP:", len(sp))
full_grid = pd.date_range('2023-01-01 00:00:00', '2026-11-30 23:00:00', freq='h')
print("Expected naive hourly grid:", len(full_grid))
missing_ts = sorted(set(full_grid) - set(sp['dt']))
print("Missing timestamps in SP:", len(missing_ts))
for ts in missing_ts:
    print("  Missing:", ts)

# Check nulls in SP
null_rows = sp[sp[['total', 'west', 'east']].isna().any(axis=1)]
print("\nNull rows in SP:", len(null_rows))
print(null_rows[['date_str', 'total_raw', 'west_raw', 'east_raw']])

# Check negatives or non-integers
for col in ['total', 'west', 'east']:
    valid = sp[col].dropna()
    print(f"SP {col}: min={valid.min()}, max={valid.max()}, non-int={(valid % 1 != 0).sum()}")

# Check Total == West + East
both_valid = sp.dropna(subset=['total', 'west', 'east'])
mismatch = both_valid[both_valid['total'] != both_valid['west'] + both_valid['east']]
print("\nSP Total != West + East count:", len(mismatch))
if len(mismatch) > 0:
    print(mismatch[['date_str', 'total', 'west', 'east']].head(20))

# Also check full dataset Total != West + East
full_valid = df.dropna(subset=['total', 'west', 'east'])
full_mismatch = full_valid[full_valid['total'] != full_valid['west'] + full_valid['east']]
print("Full dataset Total != West + East count:", len(full_mismatch))

# Check DST dates in 2023-2026 (America/Los_Angeles)
# Spring forward: 2023-03-12, 2024-03-10, 2025-03-09, 2026-03-08
# Fall back: 2023-11-05, 2024-11-03, 2025-11-02, 2026-11-01
print("\n=== DST CHECK IN STUDY PERIOD ===")
dst_dates = ['2023-03-12', '2024-03-10', '2025-03-09', '2026-03-08',
             '2023-11-05', '2024-11-03', '2025-11-02', '2026-11-01']
for d in dst_dates:
    sub = sp[sp['dt'].dt.strftime('%Y-%m-%d') == d]
    hrs_0_4 = sub[sub['dt'].dt.hour <= 4][['date_str', 'total', 'west', 'east']]
    print(f"Date {d}: total rows={len(sub)}, hours 0-4:")
    print(hrs_0_4.to_string(index=False))

# Check incomplete days (days with != 24 valid rows)
sp['date'] = sp['dt'].dt.date
day_counts = sp.groupby('date').agg(
    n_rows=('dt', 'count'),
    n_valid=('total', lambda s: s.notna().sum()),
    total_sum=('total', 'sum')
).reset_index()
incomplete = day_counts[(day_counts['n_rows'] != 24) | (day_counts['n_valid'] != 24)]
print("\n=== INCOMPLETE DAYS IN SP ===")
print(incomplete.to_string(index=False))

# Check zero counts and consecutive zeros
sp['is_zero_total'] = (sp['total'] == 0)
sp['is_zero_west'] = (sp['west'] == 0)
sp['is_zero_east'] = (sp['east'] == 0)
print("\n=== ZERO COUNTS IN SP ===")
print("Zero total hours:", sp['is_zero_total'].sum(), f"({sp['is_zero_total'].mean()*100:.2f}%)")
print("Zero west hours:", sp['is_zero_west'].sum(), f"({sp['is_zero_west'].mean()*100:.2f}%)")
print("Zero east hours:", sp['is_zero_east'].sum(), f"({sp['is_zero_east'].mean()*100:.2f}%)")

# Find runs of consecutive zero total hours >= 3
sp['zero_run_id'] = (sp['is_zero_total'] != sp['is_zero_total'].shift()).cumsum()
zero_runs = sp[sp['is_zero_total']].groupby('zero_run_id').agg(
    start=('dt', 'min'),
    end=('dt', 'max'),
    hours=('dt', 'count')
).reset_index(drop=True)
print("Consecutive zero-total runs >= 3 hours:")
print(zero_runs[zero_runs['hours'] >= 3].sort_values('hours', ascending=False).to_string(index=False))

# Also check runs of consecutive zero WEST (while east > 0) and zero EAST (while west > 0)
for side, other in [('west', 'east'), ('east', 'west')]:
    cond = (sp[side] == 0) & (sp[other] > 0)
    run_id = (cond != cond.shift()).cumsum()
    runs = sp[cond].groupby(run_id).agg(
        start=('dt', 'min'),
        end=('dt', 'max'),
        hours=('dt', 'count'),
        other_sum=(other, 'sum')
    ).reset_index(drop=True)
    print(f"\nConsecutive {side}==0 while {other}>0 runs >= 4 hours:")
    print(runs[runs['hours'] >= 4].sort_values('hours', ascending=False).head(20).to_string(index=False))

# Also check daily zero-or-near-zero anomalies or single-side outages by day
daily = sp.groupby('date').agg(
    total=('total', 'sum'),
    west=('west', 'sum'),
    east=('east', 'sum'),
    n_valid=('total', lambda s: s.notna().sum()),
    n_zero_tot=('is_zero_total', 'sum'),
    n_zero_w=('is_zero_west', 'sum'),
    n_zero_e=('is_zero_east', 'sum')
).reset_index()
print("\nLowest 20 daily totals in SP:")
print(daily.sort_values('total').head(20).to_string(index=False))
print("\nHighest 20 daily totals in SP:")
print(daily.sort_values('total', ascending=False).head(20).to_string(index=False))
