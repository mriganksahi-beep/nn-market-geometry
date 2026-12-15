# %% [markdown]
# # Lesson 4c: One network that reads the chart and the checklist together
#
# *nn-market-geometry · lesson 4c · top 200 · test years 2016–2023*
#
# Lesson 4b found that the GRU (reading 60 daily bars) and ridge-10 (the ten-feature checklist) rank stocks quite
# differently (rank correlation 0.46), and that their 50/50 average beat ridge-10. The GRU also has a blind spot:
# its 60-bar window cannot see the strongest slow signals (12-month momentum, the 52-week high, the 200-day average),
# which the checklist summarises in single numbers.
#
# **The hybrid** reads the bars exactly like the lesson 4 GRU, then joins its final 32-number memory with the ten
# checklist features and scores all 42 with one output layer:
#
# > score = (weights × memory) + (weights × checklist) + constant
#
# That last step *is* the additive combination, but with weights learned jointly. In principle the GRU can then
# specialise in what the checklist does not already explain. The risk is the opposite: one joint network often latches
# onto its easiest input and loses the diversity that made the 50/50 average work.
#
# **Run time.** About an hour on a T4 GPU (one GRU-sized training run; the lesson 4 models are reloaded, not retrained).
# Use a GPU runtime. Checkpointed: after a disconnect, rerun all cells and it continues.

# %% [markdown]
# ## Written down before running (pre-registration; full text in `docs/PLAN.md`, 14 December 2026)
#
# Two primary tests, each with a 97.5% interval (Bonferroni over two), confirmed only if the interval is above zero:
#
# - **H1** hybrid − combo: does learning the two jointly beat averaging separately trained models?
# - **H2** hybrid − gru-seq: does the checklist add to the chart reader?
#
# Secondary, no verdicts: hybrid − ridge-10; the hybrid's rank correlation with each model; top 100 and ranks
# 101–200; year by year; weekly and buffered portfolios after costs; how much IC the hybrid loses when its bars, or
# its ten features, are shuffled across stocks.
#
# **My prior.** H2 likely. H1 genuinely uncertain.

# %%
# ---- settings ----
DRY_RUN = False                          # the dry run needs lesson 4's synthetic models, which only exist where they were trained
DRY_VARIANT = 'ohlc'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
NB_VERSION = '2026-12-14a'               # must match nmg.NOTEBOOK_VERSIONS['lesson4c']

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
for p in (f'{ROOT}/src', f'{os.path.dirname(ROOT)}/india-ml-vs-factors/src'):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ['IMVF_DATA_ROOT'] = DATA
import nmg
if nmg.NOTEBOOK_VERSIONS['lesson4c'] != NB_VERSION:
    raise RuntimeError('This copy of the notebook is out of date. Close it and open the latest from GitHub: '
                       'https://colab.research.google.com/github/mriganksahi-beep/nn-market-geometry/blob/main/notebooks/lesson4c_hybrid.ipynb')
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
LESSON4_OUT = f'{PROJECT_DIR}/lesson4_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson4'
OUT = f'{PROJECT_DIR}/lesson4c_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson4c'
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import time, json, hashlib, inspect
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import display
from imvf.research.metrics import block_bootstrap_ci
from nmg import pipeline4, hybrid, trading, portfolio, evaluate, train
from nmg.metrics import daily_ic, zscore_days

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
SYNTH = DRY_VARIANT if DRY_RUN else 'basic'
ALPHA = 0.05 / 2
H, TRAIN_START = pipeline4.H, pipeline4.TRAIN_START
pd.options.display.float_format = '{:.4f}'.format
if DEVICE == 'cpu' and not DRY_RUN:
    print('No GPU: this will take several hours on CPU. Runtime → Change runtime type → T4 GPU is much faster.')
print(f'device {DEVICE} | dry run {DRY_RUN} | commit {COMMIT or "none"}')

# %% [markdown]
# ## 1. Reload lesson 4's predictions and inputs
# A few minutes. If this part runs for an hour, lesson 4's checkpoints were not found and the GRU is retraining.

# %%
t0 = time.time()
torch.set_num_threads(max(1, os.cpu_count() or 1))
L = pipeline4.load(CACHE, DRY_RUN, SYNTH, LESSON4_OUT, DEVICE)
dd, panel, TEST, top100, S = L['dd'], L['panel'], L['test'], L['top100'], L['settings']
scores = dict(L['scores'])
scores['combo'] = trading.combine(dd, scores['ridge-10'], scores['gru-seq'])
ddh = hybrid.hybrid_data(L['ddseq'], dd)
print(f'reloaded in {time.time() - t0:.0f}s from {L["checkpoints"]}')

# %% [markdown]
# ## 2. Train the hybrid
# Lesson 2's recipe, unchanged: epochs chosen per test year on three earlier validation blocks × two seeds, then five
# networks trained for that many epochs and averaged. Saved under a fingerprint of this code and its settings.

# %%
FP = hashlib.sha1(json.dumps([H, TRAIN_START, train.HP_LESSON1, S['max_epochs']['gru'], S['seeds_choose'], S['seeds']]).encode()
                  + inspect.getsource(hybrid).encode() + inspect.getsource(train).encode()).hexdigest()[:8]
CKPT = f'{OUT}/checkpoints_{FP}'
make = lambda: hybrid.HybridGRU(n_features=ddh.F)
t0 = time.time()
epochs = {}
for year in S['test_years']:
    epochs[year], _, _ = train.choose_epochs(make, ddh, year, H, TRAIN_START, S['seeds_choose'], train.HP_LESSON1, DEVICE,
                                             max_epochs=S['max_epochs']['gru'], checkpoint=CKPT)
    print(f'hybrid {year}: {epochs[year]} epochs ({time.time() - t0:.0f}s)')
wf = train.walk_forward_fixed(ddh, H, TRAIN_START, S['seeds'], epochs, train.HP_LESSON1, DEVICE, make_model=make,
                              test_years=S['test_years'], tag='hybrid ', checkpoint=CKPT, ridge=False)
scores['hybrid'] = wf.scores['mlp']
NAMES = ['ridge-10', 'gru-seq', 'combo', 'hybrid']
print(f'hybrid trained ({time.time() - t0:.0f}s); epochs {epochs}')

# %% [markdown]
# ## 3. The primary tests

# %%
primary = pd.DataFrame([dict(test=q, **evaluate.compare(dd, scores, 'hybrid', b, TEST, alpha=ALPHA))
                        for q, b in (('H1', 'combo'), ('H2', 'gru-seq'))])
primary['confirmed'] = primary['ci_low'] > 0
display(primary)
masks = {'top 200': None, 'top 100': top100, 'ranks 101-200': dd.exists & ~top100}
ics = pd.concat([pd.DataFrame([dict(universe=u, **evaluate.summarize(dd, scores, n, TEST, mask=m)) for n in NAMES])
                 for u, m in masks.items()], ignore_index=True)
display(ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES])

# %% [markdown]
# ## 4. Secondary: versus ridge-10, how alike the rankings are, year by year

# %%
secondary = pd.DataFrame([evaluate.compare(dd, scores, 'hybrid', 'ridge-10', TEST)])
display(secondary)
def rank_corr(a, b):
    return daily_ic(scores[a], np.nan_to_num(scores[b]), dd.exists & ~np.isnan(scores[b]), dd.sessions, days=TEST).mean()
alike = pd.Series({f'hybrid vs {b}': rank_corr('hybrid', b) for b in ('ridge-10', 'gru-seq', 'combo')}
                  | {'gru-seq vs ridge-10': rank_corr('gru-seq', 'ridge-10')}, name='mean daily rank correlation')
display(alike.to_frame())
years = evaluate.by_year(dd, scores, NAMES, TEST)
display(years)

# %% [markdown]
# ## 5. What the hybrid relies on (descriptive)
# Each day, give every stock another stock's bars (or another stock's ten features) and measure the IC lost.
# A large loss means the hybrid depends on that input. Every fifth test day, all five networks per year.

# %%
base = ddh.torch(DEVICE)[0]
SAMPLE = TEST[::5]
def hybrid_ic(view):
    s = np.full((dd.D, dd.nmax), np.nan, 'float32')
    for year in S['test_years']:
        te = np.intersect1d(SAMPLE, np.flatnonzero(dd.sessions.year == year))
        outs = []
        for seed in S['seeds']:
            m = wf.models[(year, seed)].eval()
            with torch.no_grad():
                outs.append(zscore_days(m(view[torch.as_tensor(te, device=DEVICE)]).cpu().numpy(), dd.exists[te]))
        s[te] = np.nanmean(outs, axis=0)
    return evaluate.ic_series(dd, s, SAMPLE).mean()
full = hybrid_ic(base)
reliance = pd.Series({f'shuffle {part}': full - hybrid_ic(hybrid.Shuffled(base, ddh.valid, part)) for part in ('bars', 'features')},
                     name='IC lost')
print(f'hybrid IC on the sampled days: {full:+.4f}')
display(reliance.to_frame())

# %% [markdown]
# ## 6. As portfolios, after costs (weekly deciles and the lesson 4b buffer)

# %%
fwd = dd.pack(panel[f'fwd_{H}'].to_numpy())
cost = portfolio.liquidity_cost(dd, dd.pack(panel['tv126'].to_numpy()))
rows = []
for u, m in (('top 200', None), ('top 100', top100)):
    for n in NAMES:
        for buf in (False, True):
            r = portfolio.summarize_portfolio(trading.buffered_portfolios(dd, scores[n], fwd, cost, TEST, mask=m, buffer=buf))
            rows.append(dict(universe=u, model=n, buffer=buf, **r))
trades = pd.DataFrame(rows)
cols = ['universe', 'model', 'buffer', 'turnover', 'excess_gross', 'cost_long_only', 'excess_net', 'excess_net_lo',
        'excess_net_hi', 'spread_gross', 'spread_net', 'spread_net_lo', 'spread_net_hi']
display(trades[cols].round(4))

# %% [markdown]
# ## 7. Verdict, saving, logging

# %%
fmt = lambda r: f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
lines = [f"{r['test']:3s} {r['comparison']:22s} {fmt(r)}  (97.5%)  {'CONFIRMED' if r['confirmed'] else 'not confirmed'}"
         for _, r in primary.iterrows()]
top = ics[ics['universe'] == 'top 200'].set_index('signal')['mean_ic']
lines.append('IC top 200: ' + ', '.join(f'{n} {top[n]:+.4f}' for n in NAMES))
print('\n'.join(lines))
primary.to_csv(f'{OUT}/primary_tests.csv', index=False)
ics.to_csv(f'{OUT}/ic_summary.csv', index=False)
years.to_csv(f'{OUT}/ic_by_year.csv')
trades.to_csv(f'{OUT}/portfolios.csv', index=False)
config = {'lesson': '4c', 'commit': COMMIT, 'dry_run': DRY_RUN, 'variant': SYNTH, 'epochs': epochs, 'checkpoints': CKPT}
log_rows = pd.concat([ics.assign(signal=ics['signal'] + ' | ' + ics['universe'])[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']],
                      primary.rename(columns={'comparison': 'signal', 'diff': 'mean_ic'})[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']]])
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', '4c', log_rows, config, note=f'DRY RUN ({SYNTH})' if DRY_RUN else '')
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 4c results ({"dry run, " + SYNTH if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}, device {DEVICE}. Epochs {epochs}.\n\n')
    fh.write('## Verdict\n\n```\n' + '\n'.join(lines) + '\n```\n\n')
    fh.write('## Mean IC\n\n' + ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES].round(4).to_markdown() + '\n\n')
    fh.write('## Hybrid vs ridge-10 (95%)\n\n' + secondary.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## How alike the rankings are\n\n' + alike.round(3).to_markdown() + '\n\n')
    fh.write('## By year (top 200)\n\n' + years.round(4).to_markdown() + '\n\n')
    fh.write(f'## What the hybrid relies on\n\nIC on sampled days {full:+.4f}\n\n' + reliance.round(4).to_markdown() + '\n\n')
    fh.write('## Portfolios (annualised)\n\n' + trades[cols].round(4).to_markdown(index=False) + '\n')
print(f'\nSaved to {OUT}')
