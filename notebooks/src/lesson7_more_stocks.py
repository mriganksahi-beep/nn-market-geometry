# %% [markdown]
# # Lesson 7: Learn from more stocks, then specialise
#
# *nn-market-geometry · lesson 7 · top 200 · test years 2016–2023*
#
# Six lessons point to the same two limits: **too little data** to learn subtle rules, and **trading costs**. This
# lesson attacks the first with data we already have.
#
# Our networks learn from about 200 stocks a day. The point-in-time Nifty 500 holds about 2.5 times as many. If the
# short-term patterns the hybrid reads (in the chart and in the checklist) are shared by smaller stocks, training on all
# of them gives the network 2.5 times as many examples of each pattern. This is **transfer learning**, the idea behind
# pre-trained models in computer vision; in finance, Jiang, Kelly and Xiu find that chart patterns learned in one market
# work in others.
#
# The risk: smaller, less liquid stocks behave differently (stronger reversal, more noise). So there are three arms:
#
# | arm | trained on | then |
# |---|---|---|
# | **base** | top 200 (the lesson 4c hybrids, reloaded) | — |
# | **wide** | all Nifty 500 members | scored on the top 200 |
# | **tuned** | all Nifty 500 members | fine-tuned briefly on the top 200 (a tenth of the learning rate, up to 5 epochs, kept only if the validation block improves) |
#
# All three are the same network (the lesson 4c hybrid), with three networks per test year (seeds 0–2).
#
# **Run time.** Use a T4 GPU if you can: about 1–2 hours. On CPU expect 10–14 hours (the wide networks see 2.5 times as
# many stocks), which is longer than one Colab session. Checkpointed: every network is saved as soon as it finishes, so
# after a disconnect just rerun all cells and it continues where it stopped.

# %% [markdown]
# ## Written down before running (pre-registration; full text in `docs/PLAN.md`, 15 December 2026)
#
# - **P1 (primary)** tuned − base, top-200 daily IC, 2016–2023. One of the week's four primary tests, so judged with a
#   **98.75% interval** (Bonferroni over four); confirmed only if the interval is above zero.
# - Secondary, no verdicts: wide − base; tuned − wide; the 5-network lesson 4c hybrid for reference; top 100 and ranks
#   101–200; year by year; rank correlation with base; buffered portfolios after costs.
#
# **My prior.** Modest odds.

# %%
# ---- settings ----
DRY_RUN = False                          # the dry run needs lesson 4's and 4c's synthetic models, which only exist where they were trained
DRY_VARIANT = 'ohlc'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
NB_VERSION = '2026-12-15a'               # must match nmg.NOTEBOOK_VERSIONS['lesson7']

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
if nmg.NOTEBOOK_VERSIONS['lesson7'] != NB_VERSION:
    raise RuntimeError('This copy of the notebook is out of date. Close it and open the latest from GitHub: '
                       'https://colab.research.google.com/github/mriganksahi-beep/nn-market-geometry/blob/main/notebooks/lesson7_more_stocks.ipynb')
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
LESSON4_OUT = f'{PROJECT_DIR}/lesson4_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson4'
LESSON4C_OUT = f'{PROJECT_DIR}/lesson4c_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson4c'
OUT = f'{PROJECT_DIR}/lesson7_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson7'
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import time
import numpy as np, pandas as pd, torch
from IPython.display import display
from nmg import pipeline4, wide, trading, portfolio, evaluate
from nmg.metrics import daily_ic

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
SYNTH = DRY_VARIANT if DRY_RUN else 'basic'
ALPHA = 0.05 / 4                         # Bonferroni over the week's four primary tests
H, TRAIN_START = pipeline4.H, pipeline4.TRAIN_START
pd.options.display.float_format = '{:.4f}'.format
if DEVICE == 'cpu' and not DRY_RUN:
    print('No GPU: expect 10–14 hours, probably over two sessions. It is checkpointed: if Colab disconnects, rerun all cells and it continues.')
print(f'device {DEVICE} | dry run {DRY_RUN} | commit {COMMIT or "none"}')

# %% [markdown]
# ## 1. Reload lesson 4's checklist and lesson 4c's hybrids
# A few minutes. Nothing here retrains; if this cell runs for an hour, an earlier lesson's checkpoints were not found.

# %%
t0 = time.time()
torch.set_num_threads(max(1, os.cpu_count() or 1))
L = pipeline4.load(CACHE, DRY_RUN, SYNTH, LESSON4_OUT, DEVICE)
dd, panel, TEST, top100, S = L['dd'], L['panel'], L['test'], L['top100'], L['settings']
ddh, wf_h, epochs, ckpt_h = pipeline4.load_hybrids(L, LESSON4C_OUT, DEVICE)
L['ddseq'].torch_cache.clear()          # lesson 4's GRU inputs are no longer needed on the device (memory)
SEEDS = tuple(S['seeds'][:3])            # three networks per year (run time); the baseline uses the same three seeds
scores = {'ridge-10': L['scores']['ridge-10'], 'hybrid (5 networks)': wf_h.scores['mlp'],
          'base': wide.ensemble(wf_h.seed_scores, SEEDS, TEST, (dd.D, dd.nmax))}
print(f'reloaded in {time.time() - t0:.0f}s; lesson 4c epochs {epochs}; seeds {SEEDS}')

# %% [markdown]
# ## 2. The wide universe
# Every point-in-time Nifty 500 member, chosen by the same rule with 500 places (so stocks join and leave only at the
# January and July reconstitutions, using traded value known the day before). Features, ranks and the target are computed
# within each day's wide cross-section. The first build reads more price data than earlier lessons and is cached.

# %%
t0 = time.time()
ddw, panel_w = wide.load_wide(CACHE, DRY_RUN, SYNTH, TRAIN_START, H, dd.sessions)
per_day = ddw.exists.sum(1)
print(f'wide universe: {panel_w["stock_id"].nunique()} distinct stocks, {per_day.mean():.0f} a day on average '
      f'(top 200: {dd.exists.sum(1).mean():.0f}); {len(panel_w):,} stock-days; built in {time.time() - t0:.0f}s')

# %% [markdown]
# ## 3. Train the wide networks, then fine-tune them on the top 200
# Each test year's wide networks train for the number of epochs lesson 4c chose for that year: the same number of
# training steps as the base hybrid, each step averaging over about 2.5 times as many stocks. This is the long part.

# %%
FP = wide.fingerprint(S, epochs, len(panel_w), SEEDS, wide.checksum(ddw, ddh))
CKPT = f'{OUT}/checkpoints_{FP}'
t0 = time.time()
R = wide.run(ddw, ddh, epochs, S['test_years'], SEEDS, H, TRAIN_START, DEVICE, checkpoint=CKPT)
scores['wide'], scores['tuned'] = R['wide'], R['tuned']
chosen = pd.DataFrame(R['chosen'])
n_wide = panel_w['stock_id'].nunique()
del panel_w; ddw.torch_cache.clear()     # the wide data are no longer needed (memory)
print(f'done in {time.time() - t0:.0f}s ({CKPT})')
display(chosen.groupby('test_year')[['fine_tune_epochs', 'val_ic_untuned', 'val_ic_tuned']].mean())
NAMES = ['ridge-10', 'hybrid (5 networks)', 'base', 'wide', 'tuned']

# %% [markdown]
# ## 4. The primary test

# %%
primary = pd.DataFrame([dict(test='P1', **evaluate.compare(dd, scores, 'tuned', 'base', TEST, alpha=ALPHA))])
primary['confirmed'] = primary['ci_low'] > 0
display(primary)
masks = {'top 200': None, 'top 100': top100, 'ranks 101-200': dd.exists & ~top100}
ics = pd.concat([pd.DataFrame([dict(universe=u, **evaluate.summarize(dd, scores, n, TEST, mask=m)) for n in NAMES])
                 for u, m in masks.items()], ignore_index=True)
display(ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES])

# %% [markdown]
# ## 5. Secondary: the other comparisons, sub-universes, years, and how alike the rankings are

# %%
pairs = [('wide', 'base'), ('tuned', 'wide'), ('tuned', 'hybrid (5 networks)')]
secondary = pd.DataFrame([dict(universe='top 200', **evaluate.compare(dd, scores, a, b, TEST)) for a, b in pairs]
                         + [dict(universe=u, **evaluate.compare(dd, scores, a, 'base', TEST, mask=m))
                            for u, m in masks.items() if m is not None for a in ('wide', 'tuned')])
display(secondary)
years = evaluate.by_year(dd, scores, NAMES, TEST)
display(years)
def rank_corr(a, b):
    return daily_ic(scores[a], np.nan_to_num(scores[b]), dd.exists & ~np.isnan(scores[b]), dd.sessions, days=TEST).mean()
alike = pd.Series({f'{a} vs base': rank_corr(a, 'base') for a in ('wide', 'tuned')} | {'tuned vs wide': rank_corr('tuned', 'wide')},
                  name='mean daily rank correlation')
display(alike.to_frame())

# %% [markdown]
# ## 6. As portfolios, after costs (weekly deciles and the lesson 4b buffer)

# %%
fwd = dd.pack(panel[f'fwd_{H}'].to_numpy())
cost = portfolio.liquidity_cost(dd, dd.pack(panel['tv126'].to_numpy()))
rows = []
for u, m in (('top 200', None), ('top 100', top100)):
    for n in ('base', 'wide', 'tuned'):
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
lines = [f"{r['test']:3s} {r['comparison']:16s} {fmt(r)}  (98.75%)  {'CONFIRMED' if r['confirmed'] else 'not confirmed'}"
         for _, r in primary.iterrows()]
top = ics[ics['universe'] == 'top 200'].set_index('signal')['mean_ic']
lines.append('IC top 200: ' + ', '.join(f'{n} {top[n]:+.4f}' for n in NAMES))
lines.append(f'wide universe: {n_wide} distinct stocks, {per_day.mean():.0f} a day; fine-tuning kept on average {chosen["fine_tune_epochs"].mean():.1f} epochs')
print('\n'.join(lines))
for name, obj in (('primary_tests', primary), ('ic_summary', ics), ('secondary', secondary), ('ic_by_year', years),
                  ('portfolios', trades), ('fine_tuning', chosen)):
    obj.to_csv(f'{OUT}/{name}.csv', index=name == 'ic_by_year')
config = {'lesson': 7, 'commit': COMMIT, 'dry_run': DRY_RUN, 'variant': SYNTH, 'seeds': list(SEEDS), 'epochs': epochs, 'checkpoints': CKPT}
new = ics[ics['signal'].isin(['wide', 'tuned'])]       # ridge-10, the hybrid and base are already in the log
log_rows = pd.concat([new.assign(signal=new['signal'] + ' | ' + new['universe'])[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']],
                      primary.rename(columns={'comparison': 'signal', 'diff': 'mean_ic'})[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']]])
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', 7, log_rows, config, note=f'DRY RUN ({SYNTH})' if DRY_RUN else '')
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 7 results ({"dry run, " + SYNTH if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}, device {DEVICE}. Seeds {list(SEEDS)}; epochs {epochs}.\n\n')
    fh.write('## Verdict\n\n```\n' + '\n'.join(lines) + '\n```\n\n')
    fh.write('## Mean IC\n\n' + ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES].round(4).to_markdown() + '\n\n')
    fh.write('## Secondary (95%)\n\n' + secondary.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## By year (top 200)\n\n' + years.round(4).to_markdown() + '\n\n')
    fh.write('## How alike the rankings are\n\n' + alike.round(3).to_markdown() + '\n\n')
    fh.write('## Fine-tuning (mean over seeds)\n\n' + chosen.groupby('test_year')[['fine_tune_epochs', 'val_ic_untuned', 'val_ic_tuned']].mean().round(4).to_markdown() + '\n\n')
    fh.write('## Portfolios (annualised)\n\n' + trades[cols].round(4).to_markdown(index=False) + '\n')
print(f'\nSaved to {OUT}')
