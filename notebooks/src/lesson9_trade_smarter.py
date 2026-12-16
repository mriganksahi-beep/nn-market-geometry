# %% [markdown]
# # Lesson 9: Trade smarter
#
# *nn-market-geometry · lesson 9 · top 200 · test years 2016–2023*
#
# The hybrid ranks stocks well (IC 0.055), yet almost none of that edge survives as money: its buffered portfolio
# earns about nothing over the universe after costs. The edge is short-lived and partly sits in expensive, less liquid
# names, so every trade pays a cost and many trades buy nothing. This lesson keeps the signal fixed and asks whether
# **trading it better** turns ranking skill into returns.
#
# **Fixed throughout:** the lesson 4c hybrid (5 networks) and the reference portfolio from lesson 4b (buy into the top
# 10%, hold while in the top 30%, weekly, five staggered books, costs by each stock's liquidity). Every test compares
# **annual return over the universe after costs**, day by day, against that reference.
#
# | test | idea | rule |
# |---|---|---|
# | **U1** | trade only when the models agree | the third of stocks where the five networks disagree most can't be bought that day |
# | **K1** | a smarter no-trade band | 72 rules (book size, how long to hold, stricter rules for the most expensive third); each year uses the rule that did best in earlier years only |
# | **K2** | teach the model about costs | the hybrid's final layer (43 weights) retrained to maximise a portfolio's return after costs; everything else frozen |
#
# **Run time:** about an hour on CPU, less on a T4 GPU (only K2's final layers are trained). K2's layers are
# saved as they finish: after a disconnect, rerun all cells and it continues.

# %% [markdown]
# ## Written down before running (pre-registration; full text in `docs/PLAN.md`, 15 December 2026)
#
# - **U1 (primary, 2016–2023)** and **K1 (primary, 2017–2023)**: two of the week's four primary tests, so judged with
#   **98.75% intervals** (Bonferroni over four); confirmed only if the interval is above zero.
# - **K2 (secondary, 2016–2023)**: 95%, Holm-corrected with the other secondaries at the freeze.
# - Descriptive: gross return, costs, turnover, long-short spread; IC by disagreement third; K2's IC.
#
# **My prior.** Modest: differences in net returns are hard to prove over seven or eight years.

# %%
# ---- settings ----
DRY_RUN = False                          # the dry run needs lesson 4's and 4c's synthetic models, which only exist where they were trained
DRY_VARIANT = 'ohlc'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
NB_VERSION = '2026-12-16a'               # must match nmg.NOTEBOOK_VERSIONS['lesson9']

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
if nmg.NOTEBOOK_VERSIONS['lesson9'] != NB_VERSION:
    raise RuntimeError('This copy of the notebook is out of date. Close it and open the latest from GitHub: '
                       'https://colab.research.google.com/github/mriganksahi-beep/nn-market-geometry/blob/main/notebooks/lesson9_trade_smarter.ipynb')
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
LESSON4_OUT = f'{PROJECT_DIR}/lesson4_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson4'
LESSON4C_OUT = f'{PROJECT_DIR}/lesson4c_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson4c'
OUT = f'{PROJECT_DIR}/lesson9_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson9'
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import time, json, hashlib, inspect
import numpy as np, pandas as pd, torch
from IPython.display import display
from nmg import pipeline4, attention, train, evaluate, portfolio, trading9 as t9
from nmg.metrics import zscore_days

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
SYNTH = DRY_VARIANT if DRY_RUN else 'basic'
ALPHA = 0.05 / 4                         # Bonferroni over the week's four primary tests
H, TRAIN_START = pipeline4.H, pipeline4.TRAIN_START
pd.options.display.float_format = '{:.4f}'.format
print(f'device {DEVICE} | dry run {DRY_RUN} | commit {COMMIT or "none"}')

# %% [markdown]
# ## 1. Reload lesson 4 and lesson 4c's hybrids, and set up the reference portfolio
# A few minutes. Nothing here retrains; if this cell runs for an hour, an earlier lesson's checkpoints were not found.

# %%
t0 = time.time()
torch.set_num_threads(max(1, os.cpu_count() or 1))
L = pipeline4.load(CACHE, DRY_RUN, SYNTH, LESSON4_OUT, DEVICE)
dd, panel, TEST, top100, S = L['dd'], L['panel'], L['test'], L['top100'], L['settings']
ddh, wf_h, epochs, ckpt_h = pipeline4.load_hybrids(L, LESSON4C_OUT, DEVICE)
L['ddseq'].torch_cache.clear()
signal = wf_h.scores['mlp']
fwd = dd.pack(panel[f'fwd_{H}'].to_numpy())
cost = portfolio.liquidity_cost(dd, dd.pack(panel['tv126'].to_numpy()))
YEARS = list(S['test_years'])
reference = t9.rule_portfolios(dd, signal, fwd, cost, TEST)
books = {'reference': reference}
print(f'reloaded and reference portfolio built in {time.time() - t0:.0f}s')

# %% [markdown]
# ## 2. U1: trade only when the five networks agree
# Disagreement of a stock-day = how far apart the five networks' standardised scores are. First, a check of the idea:
# is the signal really weaker where they disagree?

# %%
u = t9.disagreement({s: wf_h.seed_scores[s] for s in S['seeds']}, dd.exists)
ok = t9.confident(u, dd.exists)
third = pd.DataFrame(np.where(dd.exists, u, np.nan)).rank(axis=1, pct=True).to_numpy()
masks_u = {'most agreed third': third <= 1 / 3, 'middle third': (third > 1 / 3) & (third <= 2 / 3), 'most disputed third': third > 2 / 3}
ic_by_u = pd.DataFrame([dict(third=k, **evaluate.summarize(dd, {'hybrid': signal}, 'hybrid', TEST, mask=m & dd.exists))
                        for k, m in masks_u.items()])
display(ic_by_u[['third', 'mean_ic', 'ci_low', 'ci_high']])
books['U1 filtered'] = t9.rule_portfolios(dd, signal, fwd, cost, TEST, entry_ok=ok)

# %% [markdown]
# ## 3. K1: a smarter no-trade band
# All 72 rules are simulated once over 2016–2023 (a few minutes). Each year from 2017 uses the rule with the best
# return after costs over the earlier years only.

# %%
t0 = time.time()
runs = [t9.rule_portfolios(dd, signal, fwd, cost, TEST, rule) for rule in t9.GRID]
books['K1 learned band'], band_picks = t9.learn_band(runs, YEARS)
print(f'72 rules simulated in {time.time() - t0:.0f}s')
display(band_picks)
# descriptive only (in-sample, chosen with hindsight): how the rules compare over the whole period
grid = pd.DataFrame([dict(**rule, **{k: v for k, v in portfolio.summarize_portfolio(r).items()
                                      if k in ('turnover', 'excess_gross', 'cost_long_only', 'excess_net')})
                     for rule, r in zip(t9.GRID, runs)])
display(grid.sort_values('excess_net', ascending=False).head(10))

# %% [markdown]
# ## 4. K2: the final layer retrained on returns after costs
# For each test year and network: the frozen hybrid computes each stock-day's 42 internal numbers once; only the final
# layer is retrained on the training days to maximise a smooth top-tenth portfolio's return after costs, stopping on the
# validation block (the unchanged layer is a candidate). The longest part; each layer is saved as it finishes.

# %%
exc = t9.clipped_excess(dd, fwd)
prev = t9.previous_slots(dd)
FP = hashlib.sha1(json.dumps([t9.HP_K2, os.path.basename(ckpt_h), S['seeds'], YEARS, t9.checksum(exc, cost)]).encode()
                  + inspect.getsource(t9).encode() + inspect.getsource(attention.encode).encode()).hexdigest()[:8]
KDIR = f'{OUT}/k2_heads_{FP}'
os.makedirs(KDIR, exist_ok=True)
scores_k2 = np.full((dd.D, dd.nmax), np.nan, 'float32')
k2_log = []
t0 = time.time()
for year in YEARS:
    tr, va, te = train.fold_days(ddh, year, H, TRAIN_START)
    last = int(te.max()) + 1
    zs = []
    for s in S['seeds']:
        model = wf_h.models[(year, s)]
        path = f'{KDIR}/head_{year}_seed{s}.pt'
        _, prof = attention.encode(model, ddh, DEVICE, days=np.arange(max(0, int(tr.min()) - t9.HOLD), last))
        head = torch.nn.Linear(prof.shape[-1], 1)
        if os.path.exists(path):
            saved = torch.load(path, map_location='cpu', weights_only=False)
            head.load_state_dict(saved['state']); step, hist = saved['step'], saved['history']
        else:
            book = t9.SmoothBook(prof[:last], dd.exists[:last], exc[:last], cost[:last], prev[:last], device=DEVICE)
            head, step, hist = t9.fit_head(model.head, book, tr, va, seed=3000 + s)     # fit_head works on a copy
            head = head.cpu()
            torch.save({'state': head.state_dict(), 'step': step, 'history': hist}, path)
            del book
        with torch.no_grad():
            raw = head(torch.as_tensor(prof[te])).squeeze(-1).numpy()
        zs.append(zscore_days(raw, dd.exists[te]))
        k2_log.append(dict(test_year=year, seed=s, steps_kept=step, val_net_unchanged=hist[0][1],
                           val_net_best=max(v for _, v in hist)))
    scores_k2[te] = np.nanmean(zs, axis=0)
    print(f'K2 {year}: steps kept {[r["steps_kept"] for r in k2_log if r["test_year"] == year]} ({time.time() - t0:.0f}s)', flush=True)
k2_log = pd.DataFrame(k2_log)
books['K2 cost-aware layer'] = t9.rule_portfolios(dd, scores_k2, fwd, cost, TEST)

# %% [markdown]
# ## 5. The tests

# %%
k1_days = reference.index[reference.index.year >= YEARS[1]]
tests = pd.DataFrame([
    dict(test='U1', comparison='filtered − reference', **t9.compare(books['U1 filtered'], reference, alpha=ALPHA), level='98.75%'),
    dict(test='K1', comparison='learned band − reference', **t9.compare(books['K1 learned band'], reference, alpha=ALPHA, days=k1_days), level='98.75%'),
    dict(test='K2', comparison='cost-aware layer − reference', **t9.compare(books['K2 cost-aware layer'], reference), level='95%'),
])
tests['confirmed'] = np.where(tests['test'] == 'K2', None, tests['ci_low'] > 0)
display(tests)

# %% [markdown]
# ## 6. What changed: gross return, costs and turnover

# %%
summary = pd.DataFrame([dict(portfolio=k, **portfolio.summarize_portfolio(v), names=v['names'].mean()) for k, v in books.items()])
cols = ['portfolio', 'names', 'turnover', 'excess_gross', 'cost_long_only', 'excess_net', 'excess_net_lo', 'excess_net_hi',
        'spread_gross', 'spread_net', 'excess_net_sharpe_cohort']
display(summary[cols])
by_year = pd.DataFrame({k: t9.net_excess(v).groupby(v.index.year).mean() * portfolio.ANNUAL for k, v in books.items()})
display(by_year)
ics = pd.DataFrame([evaluate.summarize(dd, {'hybrid': signal, 'K2 cost-aware layer': scores_k2}, n, TEST)
                    for n in ('hybrid', 'K2 cost-aware layer')])
display(ics[['signal', 'mean_ic', 'ci_low', 'ci_high']])
display(k2_log.groupby('test_year')[['steps_kept', 'val_net_unchanged', 'val_net_best']].mean())

# %% [markdown]
# ## 7. Verdict, saving, logging

# %%
fmt = lambda r: f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
lines = [f"{r['test']:3s} {r['comparison']:30s} {fmt(r)}  ({r['level']})  "
         + ('' if r['test'] == 'K2' else ('CONFIRMED' if r['confirmed'] else 'not confirmed')) for _, r in tests.iterrows()]
lines.append('net excess a year: ' + ', '.join(f"{r.portfolio} {r.excess_net:+.4f}" for r in summary.itertuples()))
lines.append('IC: ' + ', '.join(f"{r.signal} {r.mean_ic:+.4f}" for r in ics.itertuples()))
print('\n'.join(lines))
for name, obj in (('tests', tests), ('portfolios', summary), ('net_by_year', by_year), ('band_choices', band_picks),
                  ('band_grid_in_sample', grid), ('ic_by_disagreement', ic_by_u), ('k2_layers', k2_log), ('ic', ics)):
    obj.to_csv(f'{OUT}/{name}.csv', index=name == 'net_by_year')
config = {'lesson': 9, 'commit': COMMIT, 'dry_run': DRY_RUN, 'variant': SYNTH, 'hp_k2': t9.HP_K2, 'k2_heads': KDIR}
log_rows = tests.assign(comparison='net excess a year: ' + tests['comparison']).rename(
    columns={'comparison': 'signal', 'diff': 'mean_ic'})[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']]
log_rows = pd.concat([log_rows, ics.loc[ics['signal'] == 'K2 cost-aware layer', ['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']]])
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', 9, log_rows, config, note=f'DRY RUN ({SYNTH})' if DRY_RUN else '')
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 9 results ({"dry run, " + SYNTH if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}, device {DEVICE}.\n\n')
    fh.write('Differences are in annualised long-only net excess return (a fraction: 0.01 = 1% a year).\n\n')
    fh.write('## Verdict\n\n```\n' + '\n'.join(lines) + '\n```\n\n')
    fh.write('## Portfolios (annualised)\n\n' + summary[cols].round(4).to_markdown(index=False) + '\n\n')
    fh.write('## Net excess by year\n\n' + by_year.round(4).to_markdown() + '\n\n')
    fh.write('## IC by disagreement third (hybrid)\n\n' + ic_by_u[['third', 'mean_ic', 'ci_low', 'ci_high']].round(4).to_markdown(index=False) + '\n\n')
    fh.write('## K1: rule chosen each year (from earlier years only)\n\n' + band_picks.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## K1: the ten best rules over the whole period (in-sample, descriptive only)\n\n'
             + grid.sort_values('excess_net', ascending=False).head(10).round(4).to_markdown(index=False) + '\n\n')
    fh.write('## K2: IC and the retrained layers\n\n' + ics[['signal', 'mean_ic', 'ci_low', 'ci_high']].round(4).to_markdown(index=False) + '\n\n'
             + k2_log.groupby('test_year')[['steps_kept', 'val_net_unchanged', 'val_net_best']].mean().round(5).to_markdown() + '\n')
print(f'\nSaved to {OUT}')
