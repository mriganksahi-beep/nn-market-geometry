# %% [markdown]
# # Lesson 4b: Combining two routes to the same skill, and trading less
#
# *nn-market-geometry · lesson 4b · top 200 · test years 2016–2023 · lesson 4's models reloaded, nothing retrained*
#
# Lesson 4 left two facts side by side. A GRU reading raw daily bars and a ridge on ten hand-made features reached
# the same IC (0.047 and 0.046) by completely different routes. And neither paid after costs when traded weekly: about
# 70% of the network's top decile changed every week.
#
# **Combining.** Two predictions with equal skill are worth more together only if their *errors* differ. If they rank
# stocks the same way, averaging changes nothing; if they disagree where each is wrong, the average is more accurate
# than either. So we measure how alike their rankings are, then test an equal-weight average (weights fixed in advance:
# fitting them would use the very years we test on).
#
# **Trading less.** Two textbook controls. *Smoothing*: a stock's score becomes the mean of its last five daily scores,
# so a prediction that flickers stops forcing trades. *A buffer*: a name enters when it ranks in the top tenth but,
# once held, stays while it remains in the top 30%. Most turnover comes from names hovering near the cut-off; the
# buffer stops paying to swap them back and forth. Both give up some freshness of signal for lower costs; whether
# that trade is worth it is the question.
#
# **Run time.** A few minutes, on CPU or GPU: every model is reloaded from lesson 4's checkpoints on Drive.

# %% [markdown]
# ## Written down before running (pre-registration; full text in `docs/PLAN.md`, 11 December 2026)
#
# Three primary tests, each with a 98.3% interval (Bonferroni over three), confirmed only if the interval is above zero:
#
# - **C1** combo − ridge-10 and **C2** combo − gru-seq (daily IC). *Combining adds* only if both are confirmed.
# - **T1** the combo's long-only excess return over the equal-weighted universe, net of costs, with smoothing and the
#   buffer, top 200, is above zero.
#
# Secondary, no verdicts: every combination of model × {raw, smoothed} × {no buffer, buffer} × {top 200, top 100}.
#
# **My prior.** C1 and C2: genuinely uncertain — two models built from different information often combine well, but
# both may be reading the same underlying signal. T1: unlikely; the lesson 4 cost gap (≈20% a year) is large to close.

# %%
# ---- settings ----
DRY_RUN = True
DRY_VARIANT = 'ohlc'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
NB_VERSION = '2026-12-11a'               # must match nmg.NOTEBOOK_VERSIONS['lesson4b']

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
    # forget any project code loaded earlier in this session, so the code just pulled is what runs
    for _m in [m for m in sys.modules if m == 'nmg' or m.startswith(('nmg.', 'imvf'))]:
        del sys.modules[_m]
    ROOT = '/content/nn-market-geometry'
else:
    ROOT = os.path.abspath(os.path.join(os.getcwd(), '..')) if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
    IMVF = os.environ.get('IMVF_REPO', os.path.join(os.path.dirname(ROOT), 'india-ml-vs-factors'))
for p in (f'{ROOT}/src', f'{os.path.dirname(ROOT)}/india-ml-vs-factors/src'):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ['IMVF_DATA_ROOT'] = DATA
import nmg
if nmg.NOTEBOOK_VERSIONS['lesson4b'] != NB_VERSION:
    raise RuntimeError('This copy of the notebook is out of date. Close it and open the latest from GitHub: '
                       'https://colab.research.google.com/github/mriganksahi-beep/nn-market-geometry/blob/main/notebooks/lesson4b_combine_and_trade.ipynb')
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
LESSON4_OUT = f'{PROJECT_DIR}/lesson4_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson4'
OUT = f'{PROJECT_DIR}/lesson4b_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson4b'
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import time, json
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import display
from imvf.research.metrics import block_bootstrap_ci
from nmg import pipeline4, trading, portfolio, evaluate
from nmg.metrics import daily_ic

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
SYNTH = DRY_VARIANT if DRY_RUN else 'basic'
ALPHA = 0.05 / 3
pd.options.display.float_format = '{:.4f}'.format
print(f'device {DEVICE} | dry run {DRY_RUN} | commit {COMMIT or "none"} | lesson 4 models from {LESSON4_OUT}/checkpoints_{pipeline4.fingerprint(DRY_RUN)}')

# %% [markdown]
# ## 1. Reload lesson 4's predictions
# This should take a few minutes at most (`reloaded in …s`). If it runs for an hour, lesson 4's checkpoints were not
# found and the GRU is retraining: still correct, just slow. The first printed line shows which folder it looks in.

# %%
t0 = time.time()
torch.set_num_threads(max(1, os.cpu_count() or 1))
L = pipeline4.load(CACHE, DRY_RUN, SYNTH, LESSON4_OUT, DEVICE)
dd, panel, TEST, top100 = L['dd'], L['panel'], L['test'], L['top100']
scores = dict(L['scores'])
scores['combo'] = trading.combine(dd, scores['ridge-10'], scores['gru-seq'])
NAMES = ['ridge-10', 'gru-seq', 'combo']
masks = {'top 200': None, 'top 100': top100}
print(f'reloaded in {time.time() - t0:.0f}s; GRU epochs {L["epochs"]}')

# %% [markdown]
# ## 2. How alike are the two models' rankings?
# The mean daily rank correlation between ridge-10's and the GRU's predictions. Near 1: the same ranking by two routes,
# and averaging can add little. Well below 1: they disagree often, and an average can beat both.

# %%
agree = daily_ic(scores['gru-seq'], np.nan_to_num(scores['ridge-10']), dd.exists & ~np.isnan(scores['ridge-10']),
                 dd.sessions, days=TEST)
agree_year = agree.groupby(agree.index.year).mean()
print(f'mean daily rank correlation, GRU vs ridge-10: {agree.mean():.3f} (by year: {", ".join(f"{y} {v:.2f}" for y, v in agree_year.items())})')

# %% [markdown]
# ## 3. Combining: the primary tests C1 and C2

# %%
primary = pd.DataFrame([dict(test=q, **evaluate.compare(dd, scores, 'combo', b, TEST, alpha=ALPHA))
                        for q, b in (('C1', 'ridge-10'), ('C2', 'gru-seq'))])
primary['confirmed'] = primary['ci_low'] > 0
display(primary)
ics = pd.concat([pd.DataFrame([dict(universe=u, **evaluate.summarize(dd, scores, n, TEST, mask=m)) for n in NAMES])
                 for u, m in masks.items()], ignore_index=True)
display(ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES])
years = evaluate.by_year(dd, scores, NAMES, TEST)
display(years)

# %% [markdown]
# ## 4. Trading less: smoothing and the buffer
# Every model × {raw, smoothed} × {no buffer, buffer} × universe. *Excess* is the top decile against the equal-weighted
# universe (long-only); *spread* is top minus bottom. **Cost multiple** = gross excess ÷ annual cost: above 1, the
# long-only portfolio pays for its trading; it is also how many times the assumed costs it could bear.

# %%
fwd = dd.pack(panel['fwd_5'].to_numpy())
cost = portfolio.liquidity_cost(dd, dd.pack(panel['tv126'].to_numpy()))
series, rows = {}, []
for u, m in masks.items():
    for n in NAMES:
        for sm in (False, True):
            sc = trading.smooth(dd, scores[n]) if sm else scores[n]
            for buf in (False, True):
                p = trading.buffered_portfolios(dd, sc, fwd, cost, TEST, mask=m, buffer=buf)
                series[(u, n, sm, buf)] = p
                r = portfolio.summarize_portfolio(p)
                rows.append(dict(universe=u, model=n, smoothed=sm, buffer=buf, **r,
                                 cost_multiple=r['excess_gross'] / r['cost_long_only'] if r['cost_long_only'] > 0 else np.nan))
trades = pd.DataFrame(rows)
cols = ['universe', 'model', 'smoothed', 'buffer', 'turnover', 'excess_gross', 'cost_long_only', 'excess_net',
        'excess_net_lo', 'excess_net_hi', 'cost_multiple', 'spread_gross', 'spread_net']
display(trades[cols].round(4))

p = series[('top 200', 'combo', True, True)]
net = (p['top'] - p['universe']) - p['cost_top'].fillna(0)
est, lo, hi = (v * portfolio.ANNUAL for v in block_bootstrap_ci(net, alpha=ALPHA))
t1 = dict(test='T1', comparison='combo, smoothed + buffer, long-only excess net, top 200', diff=est, ci_low=lo, ci_high=hi,
          days=int(net.notna().sum()), confirmed=lo > 0)
primary = pd.concat([primary, pd.DataFrame([t1])], ignore_index=True)

fig, ax = plt.subplots(figsize=(10, 4))
for key, label in (((('top 200', 'combo', False, False)), 'combo, weekly deciles'), ((('top 200', 'combo', True, True)), 'combo, smoothed + buffer'),
                   ((('top 200', 'ridge-10', True, True)), 'ridge-10, smoothed + buffer')):
    q = series[key]
    ax.plot(((q['top'] - q['universe']) - q['cost_top'].fillna(0)).div(portfolio.HOLD).cumsum(), label=label, lw=1)
ax.axhline(0, color='grey', lw=0.5); ax.set_ylabel('cumulative net excess return'); ax.legend()
ax.set_title('Long-only top decile minus the universe, after costs (top 200)')
fig.tight_layout(); fig.savefig(f'{OUT}/net_excess.png', dpi=120); plt.show()

# %% [markdown]
# ## 5. Verdict, saving, logging

# %%
fmt = lambda r: f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
lines = [f"{r['test']:3s} {r['comparison']:60s} {fmt(r)}  (98.3%)  {'CONFIRMED' if r['confirmed'] else 'not confirmed'}"
         for _, r in primary.iterrows()]
both = primary.set_index('test').loc[['C1', 'C2'], 'confirmed'].all()
lines.append(f"Combining adds: {'YES (C1 and C2 confirmed)' if both else 'NO (needs both C1 and C2)'}; "
             f"GRU vs ridge-10 rank correlation {agree.mean():.2f}")
print('\n'.join(lines))
primary.to_csv(f'{OUT}/primary_tests.csv', index=False)
ics.to_csv(f'{OUT}/ic_summary.csv', index=False)
years.to_csv(f'{OUT}/ic_by_year.csv')
trades.to_csv(f'{OUT}/trading_rules.csv', index=False)
config = {'lesson': '4b', 'commit': COMMIT, 'dry_run': DRY_RUN, 'variant': SYNTH, 'checkpoints': L['checkpoints']}
log_rows = pd.concat([ics.assign(signal=ics['signal'] + ' | ' + ics['universe'])[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']],
                      primary.rename(columns={'comparison': 'signal', 'diff': 'mean_ic'})[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']]])
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', '4b', log_rows, config, note=f'DRY RUN ({SYNTH})' if DRY_RUN else '')
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 4b results ({"dry run, " + SYNTH if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}. Lesson 4 models reloaded from `{L["checkpoints"]}`.\n\n')
    fh.write('## Verdict\n\n```\n' + '\n'.join(lines) + '\n```\n\n')
    fh.write(f'Mean daily rank correlation, GRU vs ridge-10: {agree.mean():.3f}; by year: '
             + ', '.join(f'{y} {v:.2f}' for y, v in agree_year.items()) + '\n\n')
    fh.write('## Mean IC\n\n' + ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES].round(4).to_markdown() + '\n\n')
    fh.write('## By year (top 200)\n\n' + years.round(4).to_markdown() + '\n\n')
    fh.write('## Trading rules (annualised)\n\n' + trades[cols].round(4).to_markdown(index=False) + '\n')
print(f'\nSaved to {OUT}')
