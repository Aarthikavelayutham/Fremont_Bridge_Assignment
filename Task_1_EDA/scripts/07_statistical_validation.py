import pandas as pd
import numpy as np
from scipy import stats

rng = np.random.default_rng(42)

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
    east=('east', 'sum')
).reset_index()
daily['east_share'] = daily['east'] / daily['total']
daily['date_dt'] = pd.to_datetime(daily['date'])
daily['iso_year_week'] = daily['date_dt'].dt.strftime('%G-W%V')
daily['season'] = np.where(daily['month'].isin([6,7,8]), 'Summer',
                  np.where(daily['month'].isin([12,1,2]), 'Winter',
                  np.where(daily['month'].isin([3,4,5]), 'Spring', 'Fall')))

daytime_d = clean[clean['hour'] >= 5].groupby('date')['total'].sum().rename('daytime_total')
overnight_d = clean[clean['hour'] <= 4].groupby('date')['total'].sum().rename('overnight_total')
daily = daily.merge(daytime_d, on='date').merge(overnight_d, on='date')

# Fast numpy block-bootstrap helper (sums & counts per week block)
def fast_week_boot_sum_count(df_in, cond_masks, val_col='total', n_boot=5000):
    # Precompute block sums & counts for each mask
    wk_ids = df_in['iso_year_week'].unique()
    n_b = len(wk_ids)
    wk_map = {w: i for i, w in enumerate(wk_ids)}
    b_idx = df_in['iso_year_week'].map(wk_map).to_numpy()
    vals = df_in[val_col].to_numpy()
    sums_mat = np.zeros((n_b, len(cond_masks)))
    cnts_mat = np.zeros((n_b, len(cond_masks)))
    for j, m in enumerate(cond_masks):
        np.add.at(sums_mat[:, j], b_idx[m], vals[m])
        np.add.at(cnts_mat[:, j], b_idx[m], 1)
    # Draw boot indices (n_boot, n_b)
    draws = rng.integers(0, n_b, size=(n_boot, n_b))
    boot_sums = sums_mat[draws].sum(axis=1)  # (n_boot, k)
    boot_cnts = cnts_mat[draws].sum(axis=1)
    boot_means = boot_sums / np.where(boot_cnts > 0, boot_cnts, np.nan)
    pt_means = sums_mat.sum(axis=0) / cnts_mat.sum(axis=0)
    return pt_means, boot_means

# 1. Mon convergence 2023 vs 2026
d23 = daily[daily['year']==2023]
d26 = daily[daily['year']==2026]
pt23, b23 = fast_week_boot_sum_count(d23, [d23['dow']==0, d23['dow'].isin([1,2,3]), d23['dow']==4])
pt26, b26 = fast_week_boot_sum_count(d26, [d26['dow']==0, d26['dow'].isin([1,2,3]), d26['dow']==4])
mon_gap_23 = (pt23[0]/pt23[1] - 1)*100
mon_gap_26 = (pt26[0]/pt26[1] - 1)*100
boot_conv = ((b26[:,0]/b26[:,1] - 1) - (b23[:,0]/b23[:,1] - 1))*100
fri_conv = ((b26[:,2]/b26[:,1] - 1) - (b23[:,2]/b23[:,1] - 1))*100
print(f"Mon gap change (2026 - 2023): {mon_gap_26 - mon_gap_23:+.1f} pp (95% CI: {np.percentile(boot_conv,2.5):+.1f} to {np.percentile(boot_conv,97.5):+.1f} pp)")
print(f"Fri gap change (2026 - 2023): {(pt26[2]/pt26[1]-1)*100 - (pt23[2]/pt23[1]-1)*100:+.1f} pp (95% CI: {np.percentile(fri_conv,2.5):+.1f} to {np.percentile(fri_conv,97.5):+.1f} pp)")

# 2. Weekday vs Weekend & Sat vs Sun
pt_dt, b_dt = fast_week_boot_sum_count(daily, [daily['day_type']=='Weekday', daily['day_type']!='Weekday', daily['day_type']=='Saturday', daily['day_type']=='Sunday'])
r_ww = pt_dt[0]/pt_dt[1]
br_ww = b_dt[:,0]/b_dt[:,1]
r_ss = pt_dt[2]/pt_dt[3]
br_ss = b_dt[:,2]/b_dt[:,3]
print(f"\nWeekday/Weekend ratio: {r_ww:.3f} (95% CI: {np.percentile(br_ww,2.5):.3f} to {np.percentile(br_ww,97.5):.3f})")
print(f"Saturday/Sunday ratio: {r_ss:.3f} (95% CI: {np.percentile(br_ss,2.5):.3f} to {np.percentile(br_ss,97.5):.3f})")

# Saturday 21:00 > 20:00
sat_20_21 = clean[(clean['day_type'] == 'Saturday') & (clean['hour'].isin([20, 21]))].pivot(index='date', columns='hour', values='total').dropna()
w_stat, p_sat = stats.wilcoxon(sat_20_21[21], sat_20_21[20], alternative='greater')
print(f"Saturday 21:00 > 20:00 (n={len(sat_20_21)}): median diff={(sat_20_21[21]-sat_20_21[20]).median():.1f}, mean diff={(sat_20_21[21]-sat_20_21[20]).mean():.1f}, pct>0={(sat_20_21[21]>sat_20_21[20]).mean()*100:.1f}%, Wilcoxon p={p_sat:.2e}")
for side in ['west', 'east']:
    s_piv = clean[(clean['day_type'] == 'Saturday') & (clean['hour'].isin([20, 21]))].pivot(index='date', columns='hour', values=side).dropna()
    print(f"  Sat {side}: 20h mean={s_piv[20].mean():.1f} (med={s_piv[20].median():.1f}) vs 21h mean={s_piv[21].mean():.1f} (med={s_piv[21].median():.1f}), pct>0={(s_piv[21]>s_piv[20]).mean()*100:.1f}%")

# 3. Seasonality Summer / Winter ratios (stratified by Summer and Winter weeks)
d_sum = daily[daily['season']=='Summer']
d_win = daily[daily['season']=='Winter']
pt_s, b_s = fast_week_boot_sum_count(d_sum, [d_sum['day_type']=='Weekday', d_sum['day_type']!='Weekday', d_sum['day_type']=='Saturday', d_sum['day_type']=='Sunday'])
pt_w, b_w = fast_week_boot_sum_count(d_win, [d_win['day_type']=='Weekday', d_win['day_type']!='Weekday', d_win['day_type']=='Saturday', d_win['day_type']=='Sunday'])
print("\n=== SEASONAL AMPLITUDE SUMMER / WINTER (STRATIFIED WEEK-BLOCK BOOTSTRAP) ===")
labels = ['Weekday', 'Weekend (Sat+Sun)', 'Saturday', 'Sunday']
for idx, lbl in enumerate(labels):
    pt_r = pt_s[idx] / pt_w[idx]
    br = b_s[:, idx] / b_w[:, idx]
    print(f"  {lbl}: {pt_r:.3f}x (95% CI: {np.percentile(br,2.5):.3f} to {np.percentile(br,97.5):.3f})")
diff_amp = (pt_s[1]/pt_w[1]) - (pt_s[0]/pt_w[0])
b_diff_amp = (b_s[:,1]/b_w[:,1]) - (b_s[:,0]/b_w[:,0])
print(f"  Weekend - Weekday Summer/Winter ratio diff: {diff_amp:+.3f}x (95% CI: {np.percentile(b_diff_amp,2.5):+.3f} to {np.percentile(b_diff_amp,97.5):+.3f})")

# 4. Matched-Window YoY Growth (Feb-Jun and Jul-Nov): Total vs Daytime-Only (05-23)
print("\n=== YOY MATCHED WINDOW GROWTH (TOTAL vs DAYTIME 05-23) ===")
for name, months in [('Feb-Jun', [2,3,4,5,6]), ('Jul-Nov', [7,8,9,10,11])]:
    print(f"\nWindow: {name}")
    yr_res = {}
    for yr in [2023, 2024, 2025, 2026]:
        sub = daily[(daily['month'].isin(months)) & (daily['year']==yr)]
        pt_t, b_t = fast_week_boot_sum_count(sub, [np.ones(len(sub), dtype=bool)], val_col='total')
        pt_d, b_d = fast_week_boot_sum_count(sub, [np.ones(len(sub), dtype=bool)], val_col='daytime_total')
        pt_o, b_o = fast_week_boot_sum_count(sub, [np.ones(len(sub), dtype=bool)], val_col='overnight_total')
        yr_res[yr] = (pt_t[0], b_t[:,0], pt_d[0], b_d[:,0])
        print(f"  {yr} (n={len(sub)}d): Total={pt_t[0]:.1f} [{np.percentile(b_t,2.5):.1f}, {np.percentile(b_t,97.5):.1f}]; Daytime={pt_d[0]:.1f} [{np.percentile(b_d,2.5):.1f}, {np.percentile(b_d,97.5):.1f}]; Overnight={pt_o[0]:.1f} [{np.percentile(b_o,2.5):.1f}, {np.percentile(b_o,97.5):.1f}]")
    g_t = (yr_res[2026][0]/yr_res[2023][0] - 1)*100
    bg_t = (yr_res[2026][1]/yr_res[2023][1] - 1)*100
    g_d = (yr_res[2026][2]/yr_res[2023][2] - 1)*100
    bg_d = (yr_res[2026][3]/yr_res[2023][3] - 1)*100
    print(f"  2023->2026 Total growth: {g_t:+.1f}% [{np.percentile(bg_t,2.5):+.1f}%, {np.percentile(bg_t,97.5):+.1f}%]; Daytime-only growth: {g_d:+.1f}% [{np.percentile(bg_d,2.5):+.1f}%, {np.percentile(bg_d,97.5):+.1f}%]")
    # Also 2024->2026 for Jul-Nov (avoiding R2 in 2025)
    g_t24 = (yr_res[2026][0]/yr_res[2024][0] - 1)*100
    bg_t24 = (yr_res[2026][1]/yr_res[2024][1] - 1)*100
    g_d24 = (yr_res[2026][2]/yr_res[2024][2] - 1)*100
    bg_d24 = (yr_res[2026][3]/yr_res[2024][3] - 1)*100
    print(f"  2024->2026 Total growth: {g_t24:+.1f}% [{np.percentile(bg_t24,2.5):+.1f}%, {np.percentile(bg_t24,97.5):+.1f}%]; Daytime-only growth: {g_d24:+.1f}% [{np.percentile(bg_d24,2.5):+.1f}%, {np.percentile(bg_d24,97.5):+.1f}%]")
