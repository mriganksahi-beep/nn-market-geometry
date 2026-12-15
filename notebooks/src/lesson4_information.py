# %% [markdown]
# # Lesson 4: Information — a published feature library, trees, and a network that reads raw history
#
# *nn-market-geometry · lesson 4 · the 200 most liquid Nifty 500 stocks · test years 2016–2023*
#
# Lessons 1–3 gave every model the same ten hand-made summaries of closing prices, and every model landed in the
# same place (IC about 0.035–0.041). When different models agree on the same inputs, the likely limit is the
# inputs. This lesson changes the information, not the question.
#
# **Three kinds of input.**
# 1. *The ten canonical features* (momentum, reversal, volatility, liquidity, ...): the reference from lessons 1–3.
# 2. *Alpha158*, Microsoft Qlib's published library of 158 daily price-volume features: candle shape (where the close
#    sat in the day's range), trend fits, ranges, quantiles, price–volume correlations, up-day counts and more, each at
#    five horizons. It was built by other people for Chinese stocks, so it cannot have been shaped by anything we found.
# 3. *Raw sequences*, Alpha360-style: each stock's last 60 daily bars (close, open, high, low, VWAP, volume, relative
#    to today). Nobody decides what to compute from them; a recurrent network (GRU) reads the bars in order and learns
#    its own features.
#
# **Why this order of comparison.** On China's CSI 300, Qlib's benchmarks put LightGBM on Alpha158 at IC 0.045 and
# recurrent networks on raw sequences at about 0.05. A network has to beat the strongest *classical* model given the
# same or more information, otherwise there is no case for it. India's large caps may behave differently; that is
# what the test finds out.
#
# **Run time.** Dry run about 30–45 minutes on CPU. The NSE run is dominated by the GRU: roughly 3–4 hours on Colab's
# CPU, under 30 minutes on a GPU (Runtime → Change runtime type → T4 GPU, if available). Every trained network is
# checkpointed, so after a disconnect, rerun all cells and it continues where it stopped.

# %% [markdown]
# ## Written down before running (pre-registration; full text in `docs/PLAN.md`, 11 December 2026)
#
# **Universe.** Top 200 by liquidity (the lessons 1–3 rule, 200 instead of 100). Results also reported on the 100 most
# liquid and on ranks 101–200, from the same predictions.
#
# **Models** (fixed before running; published defaults or lesson 2's recipe; never tuned on test years):
#
# | name | input | model |
# |---|---|---|
# | ridge-10 | ten features | ridge (the lessons 1–3 reference) |
# | ridge-lib | Alpha158 | ridge |
# | lgbm-lib | Alpha158 | LightGBM, Qlib's published Alpha158 settings |
# | mlp-lib | Alpha158 | the lesson 1–2 MLP (32×32), lesson 2 recipe, 5 networks |
# | gru-seq | 60-day bars | GRU (32 units, 1 layer), lesson 2 recipe, 5 networks |
#
# **Primary tests** (5-day target, top 200, 2016–2023). Three comparisons, so each interval is widened to 98.3%
# (Bonferroni); each is **confirmed only if its interval is above zero**:
#
# - **Q1a** ridge-lib − ridge-10: does the library carry information a linear model can use?
# - **Q1b** lgbm-lib − ridge-10: ... that a nonlinear learner can use?
# - **Q2** gru-seq − lgbm-lib: does a network reading raw history beat the strongest published classical model?
#
# **Secondary, no verdicts:** mlp-lib − ridge-lib; gru-seq − ridge-10; every model on the top 100 and on ranks
# 101–200; year by year; portfolios after Indian costs; a 20-day target for the three non-network models;
# descriptive reading of what LightGBM and the GRU use.
#
# **My prior.** Q1b more likely than not (trees on a broad library are the most reliable result in this literature);
# Q1a uncertain (158 correlated inputs are hard for a linear model); Q2 unlikely to be confirmed at this sample size
# even if true — a 200-stock universe gives a noisy test, and India's large caps are less retail-driven than China's.
#
# **Dry runs.** `DRY_VARIANT = 'ohlc'`: a synthetic market in which next week's return depends on where each close
# sat within its day's range over the past ten days — invisible to the ten close-only features, partly visible to
# Alpha158 (today's bar only, about a third of the signal), fully visible to the GRU. Q1a, Q1b and Q2 should all be confirmed. `'ohlc-null'`:
# the same market with nothing planted; nothing should be confirmed. Dry runs use fewer test years, seeds and epochs
# (set below) to keep them short.

# %%
# ---- settings ----
DRY_RUN = True
DRY_VARIANT = 'ohlc'                     # or 'ohlc-null'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
H = 5
TRAIN_START = '2011-01-01'
TOP_N = 200
OUT = None
NB_VERSION = '2026-12-11c'               # must match nmg.NOTEBOOK_VERSIONS['lesson4']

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
    ROOT, IMVF = '/content/nn-market-geometry', '/content/india-ml-vs-factors'
else:
    ROOT = os.path.abspath(os.path.join(os.getcwd(), '..')) if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
    IMVF = os.environ.get('IMVF_REPO', os.path.join(os.path.dirname(ROOT), 'india-ml-vs-factors'))
for p in (f'{ROOT}/src', f'{IMVF}/src'):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ['IMVF_DATA_ROOT'] = DATA
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
OUT = OUT or (f'{PROJECT_DIR}/lesson4_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson4')
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import nmg
if nmg.NOTEBOOK_VERSIONS['lesson4'] != NB_VERSION:
    raise RuntimeError('This copy of the notebook is out of date. Close it and open the latest from GitHub: '
                       'https://colab.research.google.com/github/mriganksahi-beep/nn-market-geometry/blob/main/notebooks/lesson4_information.ipynb')
import time, hashlib, inspect, json, dataclasses
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import display
from imvf.research.features import FEATURES
from nmg import universe, tensors, train, evaluate, library, sequences, models, portfolio

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
SYNTH = DRY_VARIANT if DRY_RUN else 'basic'
pd.options.display.float_format = '{:.4f}'.format
HP = train.HP_LESSON1                     # lr 1e-3, weight decay 1e-3, 16 days per batch
if DRY_RUN:                               # shortened so a dry run takes well under an hour on CPU
    TEST_YEARS, SEEDS_CHOOSE, SEEDS = (2021, 2022, 2023), (0,), (0, 1)
    MAX_EPOCHS = {'mlp': 15, 'gru': 12}
else:                                     # as pre-registered
    TEST_YEARS, SEEDS_CHOOSE, SEEDS = train.TEST_YEARS, (0, 1), (0, 1, 2, 3, 4)
    MAX_EPOCHS = {'mlp': 30, 'gru': 20}
ALPHA_PRIMARY = 0.05 / 3                  # three primary comparisons
# Every trained model is saved under CKPT; rerunning skips finished ones. The folder name fingerprints the code and
# settings that train them, so a change to either starts afresh instead of silently reloading old models.
FINGERPRINT = hashlib.sha1(json.dumps([H, TRAIN_START, TOP_N, HP, train.LGBM_QLIB, MAX_EPOCHS, SEEDS_CHOOSE]).encode()
                           + ''.join(inspect.getsource(m) for m in (library, sequences, models, train, universe)).encode()).hexdigest()[:8]
CKPT = f'{OUT}/checkpoints_{FINGERPRINT}'
print(f'device {DEVICE} | dry run {DRY_RUN} ({DRY_VARIANT if DRY_RUN else "NSE data"}) | commit {COMMIT or "none"} | outputs → {OUT}')

# %% [markdown]
# ## 1. Universe, the three kinds of input
#
# The library is computed on each stock's own trading days from adjusted bars, then ranked across the day's 200
# stocks exactly like the ten features (rank in (0, 1], minus 0.5, missing → 0). Sequences are gathered on demand.

# %%
import gc
def memory():
    try:
        import psutil
        return f'{psutil.Process().memory_info().rss / 1e9:.1f} GB in use'
    except ImportError:
        return ''

t0 = time.time()
panel = universe.load_or_build_panel(CACHE, DRY_RUN, start=TRAIN_START, top_n=TOP_N, horizons=(H, 20), synthetic=SYNTH)
stocks = panel['stock_id'].unique()
gc.collect()
print(f'panel ready: {len(panel):,} stock-days ({time.time() - t0:.0f}s, {memory()})')
prices = universe.load_market(DRY_RUN, SYNTH, ohlcv=True, stock_ids=stocks)[0]   # bars of the universe's stocks only
key = hashlib.sha1((inspect.getsource(library) + SYNTH + str(DRY_RUN) + str(len(panel)) + ','.join(sorted(stocks))).encode()).hexdigest()[:10]
lpath = f"{CACHE}/alpha158_{'synthetic-' + SYNTH if DRY_RUN else 'nse'}_top{TOP_N}_{key}.parquet"
if os.path.exists(lpath):
    lib = pd.read_parquet(lpath)
else:
    lib = library.alpha158(prices, stocks, keep=panel[['stock_id', 'date']])
    lib.to_parquet(lpath, index=False)
print(f'{len(panel):,} stock-days, {len(stocks)} distinct stocks, library {lib.shape[1] - 2} features ({time.time() - t0:.0f}s, {memory()})')
_v = prices['turnover_inr'] / prices['volume'].where(prices['volume'] > 0)
print(f"VWAP (value / volume) outside the day's low-high range, so replaced by the close: "
      f"{(~_v.between(prices['low'] * 0.999, prices['high'] * 1.001)).mean():.2%} of stock-days (should be small)")
del _v

x10 = tensors.add_inputs_and_target(panel, label=f'fwd_{H}')
ranks, xlib = library.rank_library(panel, lib)
del lib
gc.collect()
dd10 = tensors.attach_ids(tensors.pack_panel(panel, x10), panel)
ddlib = tensors.attach_ids(tensors.pack_panel(panel, xlib, values=ranks), panel)
coverage = pd.Series((~np.isnan(ranks)).mean(0), index=xlib).groupby(lambda c: library.family(c[2:])).mean()
del ranks
gc.collect()
ddseq = sequences.build_sequences(prices, ddlib, panel)
del prices
gc.collect()
assert (dd10.day == ddlib.day).all() and (dd10.slot == ddlib.slot).all() and np.array_equal(dd10.Y, ddlib.Y)
TEST = np.flatnonzero(dd10.sessions.year.isin(TEST_YEARS))
top100 = dd10.pack(panel['sel_rank'].to_numpy() <= 100, fill=0).astype(bool)
masks = {'top 200': None, 'top 100': top100, 'ranks 101-200': dd10.exists & ~top100}
print(f'{dd10.D} days x {dd10.nmax} slots; inputs: 10 | {ddlib.F} | 60 bars x 6 fields '
      f'(full 60-bar history for {ddseq.valid[dd10.exists].mean():.1%} of stock-days); test days {len(TEST)}; {memory()}')
print('library coverage by family (share of stock-days with a value):')
print(coverage.sort_values().round(3).to_string())

# %% [markdown]
# ## 2. Classical models: ridge on the ten features, ridge on the library, LightGBM on the library
#
# LightGBM is a *gradient-boosted tree ensemble*: hundreds of small decision trees, each one fitted to the errors
# the previous trees still make. A tree splits the stocks on one input at a time ("RSV20 above its median? then
# ..."), so it handles interactions and thresholds natively — the nonlinear benchmark a network must beat.

# %%
t0 = time.time()
scores, info = {}, {}
blank = lambda: np.full((dd10.D, dd10.nmax), np.nan, 'float32')
for name, dd in (('ridge-10', dd10), ('ridge-lib', ddlib)):
    s = blank()
    for year in TEST_YEARS:
        tr, va, te = train.fold_days(dd, year, H, TRAIN_START)
        beta, alpha = train.ridge_fit(dd, tr, va, rel_alphas=train.RIDGE_REL_ALPHAS)
        s[te] = dd.X[te] @ beta
    scores[name] = s
scores['lgbm-lib'], lgbm_importance, info['lgbm'] = train.lgbm_walk_forward(ddlib, H, TRAIN_START, test_years=TEST_YEARS,
                                                                           checkpoint=f'{CKPT}/lgbm')
print(f'classical models done ({time.time() - t0:.0f}s)')
display(pd.DataFrame([evaluate.summarize(dd10, scores, n, TEST) for n in scores]))

# %% [markdown]
# ## 3. Networks: the MLP on the library, the GRU on raw sequences
#
# Both follow lesson 2's recipe: the number of training passes (epochs) for each test year is chosen by averaging
# validation curves over three earlier blocks and two seeds, then several networks are trained for that many epochs
# and averaged. Each inner block is trained once and shared by the test years that use it.
#
# **How the GRU reads a stock.** It walks through the 60 bars oldest first, keeping a 32-number running summary.
# At each bar, two learned *gates* decide how much of the summary to keep and how much to overwrite with what the new
# bar shows. After the last bar, the summary is turned into one score. The same weights read every stock, so what it
# learns are patterns of price paths, not facts about particular companies.

# %%
def run_network(kind, dd, make_model):
    t0 = time.time()
    epochs = {}
    for year in TEST_YEARS:
        epochs[year], _, _ = train.choose_epochs(make_model, dd, year, H, TRAIN_START, SEEDS_CHOOSE, HP, DEVICE,
                                                 max_epochs=MAX_EPOCHS[kind], checkpoint=f'{CKPT}/{kind}')
        print(f'{kind} {year}: {epochs[year]} epochs ({time.time() - t0:.0f}s)')
    wf = train.walk_forward_fixed(dd, H, TRAIN_START, SEEDS, epochs, HP, DEVICE, make_model=make_model,
                                  test_years=TEST_YEARS, tag=f'{kind} ', checkpoint=f'{CKPT}/{kind}', ridge=False)
    return wf, epochs

torch.set_num_threads(max(1, os.cpu_count() or 1))
wf_mlp, info['mlp_epochs'] = run_network('mlp', ddlib, lambda: models.MLP(ddlib.F, HP['hidden'], HP['dropout']))
scores['mlp-lib'] = wf_mlp.scores['mlp']
wf_gru, info['gru_epochs'] = run_network('gru', ddseq, lambda: models.SeqGRU(len(sequences.FIELDS), 32, 1, 0.2))
scores['gru-seq'] = wf_gru.scores['mlp']
NAMES = ['ridge-10', 'ridge-lib', 'lgbm-lib', 'mlp-lib', 'gru-seq']
print('epochs chosen:', {k: info[k] for k in ('mlp_epochs', 'gru_epochs')})

# %% [markdown]
# ## 4. The primary tests

# %%
PRIMARY = [('Q1a', 'ridge-lib', 'ridge-10'), ('Q1b', 'lgbm-lib', 'ridge-10'), ('Q2', 'gru-seq', 'lgbm-lib')]
primary = pd.DataFrame([dict(test=q, **evaluate.compare(dd10, scores, a, b, TEST, alpha=ALPHA_PRIMARY)) for q, a, b in PRIMARY])
primary['confirmed'] = primary['ci_low'] > 0
display(primary)
summary = pd.concat([pd.DataFrame([dict(universe=u, **evaluate.summarize(dd10, scores, n, TEST, mask=m)) for n in NAMES])
                     for u, m in masks.items()], ignore_index=True)
display(summary.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES])

# %% [markdown]
# ## 5. Secondary comparisons, sub-universes, years
# 95% intervals, no verdicts. The sub-universe rows reuse the same predictions: the question is where in the
# liquidity range each model's skill sits.

# %%
SECONDARY = [('mlp-lib', 'ridge-lib'), ('gru-seq', 'ridge-10')] + [(a, b) for _, a, b in PRIMARY]
secondary = pd.DataFrame([dict(universe=u, **evaluate.compare(dd10, scores, a, b, TEST, mask=m))
                          for u, m in masks.items() for a, b in SECONDARY
                          if not (u == 'top 200' and (a, b) in [(x, y) for _, x, y in PRIMARY])])
display(secondary)
years = pd.concat({u: evaluate.by_year(dd10, scores, NAMES, TEST, mask=m) for u, m in masks.items()})
display(years)
fig, ax = plt.subplots(figsize=(10, 4))
for n in NAMES:
    ax.plot(evaluate.ic_series(dd10, scores[n], TEST).fillna(0).cumsum(), label=n, lw=1)
ax.set_ylabel('cumulative daily IC'); ax.legend(); ax.set_title(f'Cumulative IC, top {TOP_N}')
fig.tight_layout(); fig.savefig(f'{OUT}/cumulative_ic.png', dpi=120); plt.show()

# %% [markdown]
# ## 6. As portfolios, after Indian trading costs
#
# Deciles formed daily, held five sessions. *Spread* is top minus bottom decile (shorting via stock futures);
# *excess* is top decile minus the equal-weighted universe (long-only). Net figures charge the cost of every name
# that enters or leaves, by liquidity tercile. An IC that does not survive here is not useful, however significant.

# %%
fwd = dd10.pack(panel[f'fwd_{H}'].to_numpy())
cost = portfolio.liquidity_cost(dd10, dd10.pack(panel['tv126'].to_numpy()))
ports = pd.DataFrame([dict(universe=u, model=n, **portfolio.summarize_portfolio(
                          portfolio.decile_portfolios(dd10, scores[n], fwd, cost, TEST, mask=m)))
                      for u, m in (('top 200', None), ('top 100', top100)) for n in NAMES])
display(ports.round(4))

# %% [markdown]
# ## 7. Secondary: a 20-day target for the classical models
# Slower signals (momentum, trend) mostly pay over weeks, not days. Same models, same settings, labels purged for 20 days.

# %%
y20 = tensors.gaussian_rank(panel['fwd_20'], panel['date']).to_numpy()
def with_target(dd, y):
    Y = dd.pack(y); lab = dd.exists & ~np.isnan(Y)
    return dataclasses.replace(dd, Y=np.nan_to_num(Y), labelled=lab, torch_cache={})
d10_20, dlib_20 = with_target(dd10, y20), with_target(ddlib, y20)
TEST20 = np.flatnonzero(d10_20.sessions.year.isin(TEST_YEARS))
scores20 = {}
for name, dd in (('ridge-10', d10_20), ('ridge-lib', dlib_20)):
    s = blank()
    for year in TEST_YEARS:
        tr, va, te = train.fold_days(dd, year, 20, TRAIN_START)
        s[te] = dd.X[te] @ train.ridge_fit(dd, tr, va, rel_alphas=train.RIDGE_REL_ALPHAS)[0]
    scores20[name] = s
scores20['lgbm-lib'], _, _ = train.lgbm_walk_forward(dlib_20, 20, TRAIN_START, test_years=TEST_YEARS, tag='20', checkpoint=f'{CKPT}/lgbm')
h20 = pd.DataFrame([evaluate.summarize(d10_20, scores20, n, TEST20) for n in scores20]
                   + [{'signal': r['comparison'], 'mean_ic': r['diff'], 'ci_low': r['ci_low'], 'ci_high': r['ci_high'], 'days': r['days']}
                      for r in (evaluate.compare(d10_20, scores20, a, 'ridge-10', TEST20) for a in ('ridge-lib', 'lgbm-lib'))])
display(h20)

# %% [markdown]
# ## 8. What the models use (descriptive only)
#
# **LightGBM:** share of total gain by Alpha158 family, averaged over the test years. **GRU:** how much IC falls when
# one input field, or one band of past days, is shuffled across stocks (each day, every stock gets another stock's
# values for that part of its history). A large fall means the network relies on it. These describe the models;
# no pattern is being looked for.

# %%
fam = lgbm_importance.div(lgbm_importance.sum()).groupby(lambda c: library.family(c[2:])).sum().mean(axis=1).sort_values(ascending=False)
display(fam.head(15).to_frame('share of gain'))

class Shuffled:
    """Wraps a SeqX; within each day, gives every stock another stock's values for lags l0:l1 and fields f0:f1."""
    def __init__(self, base, valid, lags, fields, seed=0):
        self.base, self.valid, self.lags, self.fields = base, valid, lags, fields
        self.g = torch.Generator().manual_seed(seed)
    def __getitem__(self, days):
        x = self.base[days]
        (l0, l1), (f0, f1) = self.lags, self.fields
        for b, d in enumerate(np.asarray(days.cpu())):
            idx = torch.as_tensor(np.flatnonzero(self.valid[d]), device=x.device)
            perm = idx[torch.randperm(len(idx), generator=self.g).to(x.device)]
            x[b, idx, l0:l1, f0:f1] = x[b, perm, l0:l1, f0:f1]
        return x

def gru_ic(view, days):
    s = blank()
    for year in TEST_YEARS:
        te = np.intersect1d(days, np.flatnonzero(ddseq.sessions.year == year))
        outs = []
        for seed in SEEDS:
            m = wf_gru.models[(year, seed)].eval()
            with torch.no_grad():
                outs.append(tensors_z(m(view[torch.as_tensor(te, device=DEVICE)]).cpu().numpy(), ddseq.exists[te]))
        s[te] = np.nanmean(outs, axis=0)
    return evaluate.ic_series(dd10, s, days).mean()

from nmg.metrics import zscore_days as tensors_z
base_view = ddseq.torch(DEVICE)[0]
SAMPLE = TEST[::5]                       # every fifth test day keeps this quick
L = sequences.LOOKBACK
groups = {f'field: {f}': ((0, L), (i, i + 1)) for i, f in enumerate(sequences.FIELDS)}
groups |= {'days back 0-4': ((L - 5, L), (0, 6)), 'days back 5-19': ((L - 20, L - 5), (0, 6)), 'days back 20-59': ((0, L - 20), (0, 6))}
ic_full = gru_ic(base_view, SAMPLE)
gru_use = pd.Series({g: ic_full - gru_ic(Shuffled(base_view, ddseq.valid, *v), SAMPLE) for g, v in groups.items()},
                    name='IC lost when shuffled')
print(f'GRU IC on the sampled days: {ic_full:+.4f}'); display(gru_use.to_frame())

# %% [markdown]
# ## 9. Verdict, saving, logging

# %%
fmt = lambda r: f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
lines = [f"{r['test']:4s} {r['comparison']:22s} {fmt(r)}  (98.3% interval)  {'CONFIRMED' if r['confirmed'] else 'not confirmed'}"
         for _, r in primary.iterrows()]
ics = summary[summary['universe'] == 'top 200'].set_index('signal')
lines += [f"IC top {TOP_N}: " + ', '.join(f"{n} {ics.loc[n, 'mean_ic']:+.4f}" for n in NAMES)]
if DRY_RUN:
    if DRY_VARIANT == 'ohlc-null':
        ok = not primary['confirmed'].any()
        lines.append(f"DRY RUN (null): {int(primary['confirmed'].sum())} of 3 confirmed; {'HOLDS' if ok else 'FAILS'} (should be none)")
    else:
        lines.append("DRY RUN (planted): each test should be confirmed where its true edge is large; see docs/PLAN.md, "
                     "11 December 2026, for what the two planted markets showed")
print('\n'.join(lines))

primary.to_csv(f'{OUT}/primary_tests.csv', index=False)
secondary.to_csv(f'{OUT}/secondary_comparisons.csv', index=False)
summary.to_csv(f'{OUT}/ic_summary.csv', index=False)
years.to_csv(f'{OUT}/ic_by_year.csv')
ports.to_csv(f'{OUT}/portfolios.csv', index=False)
h20.to_csv(f'{OUT}/horizon_20d.csv', index=False)
fam.to_csv(f'{OUT}/lgbm_importance_by_family.csv')
gru_use.to_csv(f'{OUT}/gru_shuffle_importance.csv')
config = {'lesson': 4, 'commit': COMMIT, 'dry_run': DRY_RUN, 'variant': SYNTH, 'universe': f'top {TOP_N}', 'horizon': H,
          'test_years': list(TEST_YEARS), 'seeds': list(SEEDS), 'epochs': {k: info[k] for k in ('mlp_epochs', 'gru_epochs')}}
log_rows = summary.assign(signal=summary['signal'] + ' | ' + summary['universe'])[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']]
log_rows = pd.concat([log_rows, primary.rename(columns={'comparison': 'signal', 'diff': 'mean_ic'})[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']],
                      h20.assign(signal=h20['signal'] + ' | 20d')[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']]])
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', 4, log_rows, config, note=f'DRY RUN ({SYNTH})' if DRY_RUN else '')
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 4 results ({"dry run, " + SYNTH if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}, device {DEVICE}. Universe: top {TOP_N}. '
             f'Test years {TEST_YEARS[0]}–{TEST_YEARS[-1]}.\n\n')
    fh.write('## Verdict\n\n```\n' + '\n'.join(lines) + '\n```\n\n')
    fh.write('## Mean IC by universe\n\n' + summary.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES].round(4).to_markdown() + '\n\n')
    fh.write('## Secondary comparisons (95%)\n\n' + secondary.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## By year\n\n' + years.round(4).to_markdown() + '\n\n')
    fh.write('## Portfolios (annualised)\n\n' + ports.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## 20-day target\n\n' + h20.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## LightGBM gain by family\n\n' + fam.head(15).round(3).to_markdown() + '\n\n')
    fh.write('## GRU: IC lost when shuffled\n\n' + gru_use.round(4).to_markdown() + '\n\n')
    fh.write(f"Epochs chosen: {json.dumps({k: info[k] for k in ('mlp_epochs', 'gru_epochs')}, default=str)}\n")
print(f'\nSaved to {OUT}')
