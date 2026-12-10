# %% [markdown]
# # Lesson 3b: Is weekly reversal stronger when stocks move together?
#
# *nn-market-geometry · a test between lessons 3 and 4 · Nifty 500 stocks ranked 101–200 by liquidity · 2016–2023*
#
# Lesson 3 found, among the 100 most liquid stocks, that reversing a stock's move relative to its peers predicted
# next week's return (IC 0.018), and that this was concentrated on days when stocks were moving together more than
# usual (0.029 on such "compressed" days against 0.009 on the others). That second finding was a descriptive
# question, spotted by looking at those years' results. Testing it on the same stocks would be circular.
#
# **The test.** The same question on stocks that played no part in spotting it: the *next* hundred by liquidity
# (ranks 101–200), chosen by the same rule on the same dates, with their own peers and their own measure of
# compression. If reversal is again stronger on compressed days, the pattern is a property of the market, not of
# one group of stocks.
#
# **What this test cannot rule out.** It covers the same years. A market-wide event that hit every stock at once
# (March 2020 above all) would show up in both groups of stocks. So the test is independent in stocks but not in
# time, and one robustness check below drops the first half of 2020.
#
# **Why it matters.** Research on short-term reversal links it to the returns from supplying liquidity: when markets
# are stressed and everyone sells together, those who buy what others are forced to sell are paid more. If that is
# what lesson 3 saw, it should appear in any group of stocks, and it is a regime a model could learn to use.
#
# **Run time.** About 15 minutes on CPU. Dry run first.

# %% [markdown]
# ## Written down before running (pre-registration)
#
# **Universe.** On the first session of each January and July, the point-in-time Nifty 500 members ranked 101–200 by
# average traded value over the previous 126 sessions (the rule of lessons 1–3, one hundred places further down).
# Peers are drawn from this universe. Geometry exactly as in lesson 3 (`nmg.geometry`, unchanged).
#
# **Compression.** The average pairwise correlation of raw daily returns across this universe over the last 63
# sessions, measured at least every 5 sessions and whenever the universe changes (as in lesson 3), standardised against its own values over the trailing 500 sessions
# (`compression_z`). A day is **compressed** if `compression_z` > 0, otherwise **dispersed**. Everything uses data
# up to that day only.
#
# **Primary test.** Over the test years 2016–2023: mean daily IC (5-day return, entered at the close of t+1) of
# reversing 1-year dislocation (−`disloc_250`) on compressed days, minus the same on dispersed days. The interval is
# a circular block bootstrap over 60-day blocks that keeps each day's IC and its classification together. **The
# pattern replicates only if the lower end of the 95% interval is above zero.**
#
# **Robustness checks** (reported whatever they show; the verdict rests on the primary test):
#
# | | Check |
# |---|---|
# | R1 | Days classified by the *top 100's* compression (the measure under which the pattern was spotted) |
# | R2 | Excluding February–June 2020 |
# | R3 | Number of the 8 test years in which the difference is positive |
# | R4 | Overall IC of dislocation reversal in this universe: does lesson 3's main finding (IC > 0) replicate? |
# | R5 | The same compressed-minus-dispersed difference for the stock's own residual reversal (−`z5`): is it about peers, or reversal in general? |
#
# **My prior:** more likely than not to replicate in direction, given the liquidity-provision explanation; the size
# is uncertain, and these stocks are less liquid, so reversal itself may be larger here.
#
# **Dry runs.** Two synthetic markets with stressed spells lasting months: one where reversal is four times stronger
# when stressed (`DRY_VARIANT = 'sectors-stress'`: the primary test should find it), and one where it is the same
# throughout (`'sectors-stress-null'`: the primary test should *not* find anything).

# %%
# ---- settings ----
DRY_RUN = True
DRY_VARIANT = 'sectors-stress'          # or 'sectors-stress-null'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
H = 5
TRAIN_START = '2011-01-01'
SKIP, SIZE = 100, 100                    # ranks 101-200
OUT = None

# %%
import os, sys, subprocess
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    if not DRY_RUN:
        from google.colab import drive
        drive.mount('/content/drive')
    for repo in ('nn-market-geometry', 'india-ml-vs-factors'):
        path = f'/content/{repo}'
        if not os.path.isdir(path):
            subprocess.run(['git', 'clone', '-q', f'https://github.com/mriganksahi-beep/{repo}.git', path], check=True)
        subprocess.run(['git', '-C', path, 'pull', '-q'], check=True)
    ROOT, IMVF = '/content/nn-market-geometry', '/content/india-ml-vs-factors'
else:
    ROOT = os.path.abspath(os.path.join(os.getcwd(), '..')) if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
    IMVF = os.environ.get('IMVF_REPO', os.path.join(os.path.dirname(ROOT), 'india-ml-vs-factors'))
for p in (f'{ROOT}/src', f'{IMVF}/src'):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ['IMVF_DATA_ROOT'] = DATA
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
OUT = OUT or (f'{PROJECT_DIR}/lesson3b_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson3b')
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import time, hashlib, inspect, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from imvf.research.metrics import block_bootstrap_ci
from nmg import universe, tensors, train, evaluate, geometry, regimes

COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
SYNTH = DRY_VARIANT if DRY_RUN else 'basic'
pd.options.display.float_format = '{:.4f}'.format
print(f'dry run {DRY_RUN} ({DRY_VARIANT if DRY_RUN else "NSE data"}) | commit {COMMIT or "none"} | outputs → {OUT}')

# %% [markdown]
# ## 1. The two universes, their returns, and the geometry of ranks 101–200

# %%
t0 = time.time()
prices, spells, industry = universe.load_market(DRY_RUN, SYNTH)
panel = universe.load_or_build_panel(CACHE, DRY_RUN, start=TRAIN_START, top_n=SIZE, horizons=(H, 20), synthetic=SYNTH, skip=SKIP)
top100 = universe.load_or_build_panel(CACHE, DRY_RUN, start=TRAIN_START, top_n=100, horizons=(H, 20), synthetic=SYNTH)
both = panel[['date', 'stock_id']].merge(top100[['date', 'stock_id']], on=['date', 'stock_id'])
assert both.empty, 'the two universes share stocks on some day'
ret = geometry.build_returns(prices, spells, pd.Index(panel['stock_id'].unique()).union(top100['stock_id'].unique()))
del prices
print(f'ranks {SKIP + 1}-{SKIP + SIZE}: {len(panel):,} stock-days, {panel["stock_id"].nunique()} distinct stocks; '
      f'no stock is in both universes on any day; {time.time() - t0:.0f}s')

settings = {'windows': geometry.WINDOWS, 'k': geometry.K, 'every': geometry.EVERY, 'min_cover': geometry.MIN_COVER,
            'beta': geometry.BETA_WIN, 'vol': geometry.VOL_WIN, 'panel': [str(panel['date'].min()), str(panel['date'].max()), len(panel)],
            'stocks': len(ret.stocks), 'sessions': [str(ret.sessions[0]), str(ret.sessions[-1]), len(ret.sessions)]}
key = hashlib.sha1((json.dumps(settings, default=str) + inspect.getsource(geometry)).encode()).hexdigest()[:10]
gpath = f"{CACHE}/geometry_{'synthetic-' + SYNTH if DRY_RUN else 'nse'}_rank{SKIP + 1}-{SKIP + SIZE}_{key}.parquet"
if os.path.exists(gpath):
    geo = pd.read_parquet(gpath)
else:
    geo = geometry.build_geometry(panel, ret)
    geo.to_parquet(gpath, index=False)
assert (geo['date'].to_numpy() == panel['date'].to_numpy()).all() and (geo['stock_id'].to_numpy() == panel['stock_id'].to_numpy()).all()
for c in geometry.FEATURES:
    panel[c] = geo[c].to_numpy()
comp_own = regimes.compression_series(panel, ret)
comp_top = regimes.compression_series(top100, ret)
print(f'geometry and compression ready ({time.time() - t0:.0f}s)')

# %% [markdown]
# ## 2. Daily ICs and the day classification

# %%
x_cols = tensors.add_inputs_and_target(panel, label=f'fwd_{H}')
dd = tensors.pack_panel(panel, x_cols)
TEST = np.flatnonzero(dd.sessions.year.isin(train.TEST_YEARS))
scores = {'disloc_reversal': dd.pack(-panel['disloc_250'].to_numpy()), 'own_reversal': dd.pack(-panel['z5'].to_numpy())}
ic = {k: evaluate.ic_series(dd, v, TEST) for k, v in scores.items()}
days = ic['disloc_reversal'].index
cz_own = comp_own['compression_z'].reindex(days)
cz_top = comp_top['compression_z'].reindex(days)
compressed_own, compressed_top = cz_own > 0, cz_top > 0
valid_own, valid_top = cz_own.notna(), cz_top.notna()
print(f'test days {len(days)}; compressed by own measure {compressed_own[valid_own].mean():.0%}, by top-100 measure '
      f'{compressed_top[valid_top].mean():.0%}; the two classifications agree on {(compressed_own == compressed_top)[valid_own & valid_top].mean():.0%} of days')

# %% [markdown]
# ## 3. The primary test, and the robustness checks

# %%
def group_test(ic_series, compressed, valid):
    sel = valid & ic_series.notna()
    d, lo, hi = evaluate.block_bootstrap_group_diff(ic_series[sel], compressed[sel])
    m_c = ic_series[sel & compressed].mean(); m_d = ic_series[sel & ~compressed].mean()
    return {'ic_compressed': m_c, 'ic_dispersed': m_d, 'diff': d, 'ci_low': lo, 'ci_high': hi,
            'days_compressed': int((sel & compressed).sum()), 'days_dispersed': int((sel & ~compressed).sum())}

primary = group_test(ic['disloc_reversal'], compressed_own, valid_own)
r1 = group_test(ic['disloc_reversal'], compressed_top, valid_top)
covid = (days >= '2020-02-01') & (days <= '2020-06-30')
r2 = group_test(ic['disloc_reversal'], compressed_own, valid_own & ~covid)
by_year = pd.DataFrame({y: {'compressed': ic['disloc_reversal'][(days.year == y) & compressed_own & valid_own].mean(),
                            'dispersed': ic['disloc_reversal'][(days.year == y) & ~compressed_own & valid_own].mean()}
                        for y in train.TEST_YEARS}).T
by_year['difference'] = by_year['compressed'] - by_year['dispersed']
r3 = int((by_year['difference'] > 0).sum())
r4 = evaluate.summarize(dd, scores, 'disloc_reversal', TEST)
r5 = group_test(ic['own_reversal'], compressed_own, valid_own)
table = pd.DataFrame([dict(test='PRIMARY: dislocation reversal, own compression', **primary),
                      dict(test="R1: classified by the top 100's compression", **r1),
                      dict(test='R2: excluding Feb-Jun 2020', **r2),
                      dict(test='R5: own residual reversal, own compression', **r5)])
display(table)
print(f'R3: difference positive in {r3} of 8 test years'); display(by_year.round(4))
print(f"R4: overall IC of dislocation reversal {r4['mean_ic']:+.4f} [{r4['ci_low']:+.4f}, {r4['ci_high']:+.4f}]")

# %% [markdown]
# ## 4. The shape of the relationship
# Mean daily IC of dislocation reversal in five groups of days, from the most dispersed fifth to the most compressed
# fifth (by this universe's own measure). A steady rise would say the effect grows with compression, not just that
# it switches on above some level.

# %%
q = pd.qcut(cz_own[valid_own], 5, labels=['most dispersed', '2', '3', '4', 'most compressed'])
shape = ic['disloc_reversal'][valid_own].groupby(q, observed=True).agg(['mean', 'count'])
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(shape.index.astype(str), shape['mean'])
ax.axhline(0, color='grey', lw=0.5)
ax.set_ylabel('mean daily IC'); ax.set_title(f'Dislocation reversal by market compression, ranks {SKIP + 1}-{SKIP + SIZE}, 2016–2023')
fig.tight_layout(); fig.savefig(f'{OUT}/ic_by_compression_quintile.png', dpi=120); plt.show()
display(shape)

# %% [markdown]
# ## 5. Verdict, saving, logging

# %%
fmt = lambda r: f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
replicates = primary['ci_low'] > 0
lines = [f"PRIMARY  reversal stronger on compressed days, ranks {SKIP + 1}-{SKIP + SIZE}: "
         f"{'REPLICATES' if replicates else 'DOES NOT REPLICATE'}  {fmt(primary)}  "
         f"(compressed {primary['ic_compressed']:+.4f}, dispersed {primary['ic_dispersed']:+.4f})",
         f"R1  classified by the top 100's compression: {fmt(r1)}",
         f"R2  excluding Feb-Jun 2020: {fmt(r2)}",
         f"R3  difference positive in {r3} of 8 years",
         f"R4  overall dislocation reversal IC: {r4['mean_ic']:+.4f} [{r4['ci_low']:+.4f}, {r4['ci_high']:+.4f}]",
         f"R5  own residual reversal, compressed minus dispersed: {fmt(r5)}"]
if DRY_RUN:
    want = DRY_VARIANT == 'sectors-stress'
    lines.append(f"DRY RUN ({DRY_VARIANT})  the primary test {'finds' if replicates else 'does not find'} the effect; "
                 f"{'HOLDS' if replicates == want else 'FAILS'} (should {'' if want else 'not '}find it)")
print('\n'.join(lines))

table.to_csv(f'{OUT}/tests.csv', index=False)
by_year.to_csv(f'{OUT}/by_year.csv')
shape.to_csv(f'{OUT}/ic_by_compression_quintile.csv')
config = {'lesson': '3b', 'commit': COMMIT, 'dry_run': DRY_RUN, 'variant': SYNTH, 'universe': f'ranks {SKIP + 1}-{SKIP + SIZE}',
          'horizon': H, 'classification': 'compression_z > 0'}
log_rows = pd.DataFrame([{'signal': r['test'], 'mean_ic': r['diff'], 'ci_low': r['ci_low'], 'ci_high': r['ci_high'],
                          'days': r['days_compressed'] + r['days_dispersed']} for _, r in table.iterrows()]
                        + [{'signal': 'R4: dislocation reversal overall', **{k: r4[k] for k in ('mean_ic', 'ci_low', 'ci_high', 'days')}}])
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', '3b', log_rows, config, note=f'DRY RUN ({SYNTH})' if DRY_RUN else '')
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 3b results ({"dry run, " + SYNTH if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}. Universe: ranks {SKIP + 1}-{SKIP + SIZE} by liquidity.\n\n')
    fh.write('## Verdict\n\n```\n' + '\n'.join(lines) + '\n```\n\n## Tests\n\n' + table.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## By year\n\n' + by_year.round(4).to_markdown() + '\n\n## By compression quintile\n\n' + shape.round(4).to_markdown() + '\n')
print(f'\nSaved to {OUT}')
