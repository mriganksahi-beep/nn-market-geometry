# %% [markdown]
# # Lesson 1: Your first neural network on Indian stocks
#
# *nn-market-geometry · lesson 1 of 7 · the 100 most liquid Nifty 500 stocks · 2011–2023 (2024+ sealed)*
#
# **What this notebook does.** It trains a small neural network (a multilayer perceptron, MLP) to rank
# the 100 most liquid Nifty 500 stocks each day by their return over the next 5 trading days, compares it
# with ridge and the classic factors, then opens the network up to see what it learned. The concepts are
# explained in [`docs/lessons/01_neural_network_basics.md`](../docs/lessons/01_neural_network_basics.md).
#
# **How to run.** Runtime → Run all.
# - `DRY_RUN = True`: synthetic data with a signal we planted ourselves. No Drive needed, about 10 minutes.
# - `DRY_RUN = False`: your adjusted NSE prices on Drive (built by `india-ml-vs-factors`), about 15–25
#   minutes on CPU; Runtime → Change runtime type → GPU is faster.
#
# Run the dry run first. A model that cannot find a signal we planted cannot be trusted to find one we didn't.

# %% [markdown]
# ## Written down before running (pre-registration)
#
# The design is in [`docs/PLAN.md`](../docs/PLAN.md): top-100 universe by traded value (re-selected every
# January and July), the 10 canonical features as daily ranks, Gaussian-rank 5-day target, correlation loss,
# expanding walk-forward 2016–2023 with purged validation blocks, training from 2011.
#
# Network settings (fixed, not tuned): 2 hidden layers of 32, ReLU, dropout 0.2, AdamW (lr 1e-3, weight
# decay 1e-3), 16 days per batch, up to 60 epochs, early stopping after 8 epochs without a better
# validation IC, 5 seeds averaged.
#
# Expectations:
# 1. **E1 (real data).** The MLP ranks about as well as ridge: the CI of their difference includes zero.
# 2. **E2.** ICs are lower than in the 500-stock paper: the edge there sat in illiquid stocks.
# 3. **E3.** Training IC keeps rising after validation IC has peaked: overfitting is visible.
# 4. **E4.** The network's response to each feature is roughly monotone and close to ridge's straight line.
# 5. **E5 (dry run).** Where reversal works only in less liquid stocks, the MLP beats ridge and its
#    interaction map shows the planted effect.
# 6. **E6.** Training from 2014 instead of 2011 does not change the sign of MLP − ridge.

# %%
# ---- settings ----
DRY_RUN = True
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'    # where india-ml-vs-factors keeps the data
H = 5                                                        # forecast horizon (sessions)
TOP_N = 100
TRAIN_START, ROBUSTNESS_START = '2011-01-01', '2014-01-01'
SEEDS = [0, 1, 2, 3, 4]
OUT = None                                                   # None = default location (printed below)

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
else:   # local: this repo and india-ml-vs-factors side by side
    ROOT = os.path.abspath(os.path.join(os.getcwd(), '..')) if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
    IMVF = os.environ.get('IMVF_REPO', os.path.join(os.path.dirname(ROOT), 'india-ml-vs-factors'))
for p in (f'{ROOT}/src', f'{IMVF}/src'):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ['IMVF_DATA_ROOT'] = DATA
if OUT is None:
    OUT = f'{ROOT}/results/lesson1_dry_run' if DRY_RUN else f'{DATA}/nn-market-geometry/lesson1'
os.makedirs(OUT, exist_ok=True)

import time, inspect
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from imvf.research.features import FEATURES
from imvf.research.panel import DEV_END
from nmg import universe, tensors, metrics, models, train, evaluate, probe

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
pd.options.display.float_format = '{:.4f}'.format
print(f'device {DEVICE} | dry run {DRY_RUN} | commit {COMMIT or "none"} | outputs → {OUT}')

# %% [markdown]
# ## 1. Data: the 100 most liquid stocks, without looking ahead
#
# Features, labels and membership come from `imvf`, so the paper's protections carry over. `nmg.universe`
# adds the top-100 selection, made each January and July from traded value known the session before.
# The panel stops at the end of 2023 and every label needing a 2024 price is removed: the holdout stays sealed.

# %%
t0 = time.time()
prices, spells = universe.make_synthetic() if DRY_RUN else universe.load_prices()
panel = universe.build_top_n_panel(prices, spells, start='2011-01-01', end=DEV_END, top_n=TOP_N, horizons=(H, 20))
del prices
print(f'panel: {panel["date"].nunique()} days, {len(panel):,} stock-days, {panel["stock_id"].nunique()} distinct stocks, '
      f'median {panel.groupby("date").size().median():.0f} a day, {panel["date"].min().date()} → {panel["date"].max().date()} '
      f'({time.time() - t0:.0f}s)')
print(f'label coverage fwd_{H}: {panel[f"fwd_{H}"].notna().mean():.1%}')

# %% [markdown]
# ### Inputs and target, as the network sees them
#
# Each feature becomes its daily rank minus one half (−0.5 to +0.5, missing = 0, the middle): networks
# train best on inputs centred at zero and on similar scales. The target is the Gaussian rank of the
# 5-day return. Then everything is packed into one block, **days × stocks × features**: one day, the
# whole cross-section, is one training example.

# %%
x_cols = tensors.add_inputs_and_target(panel, label=f'fwd_{H}')
dd = tensors.pack_panel(panel, x_cols)
print(f'X: {dd.X.shape} (days, stock slots, features) | Y: {dd.Y.shape} | labelled share {dd.labelled[dd.exists].mean():.1%}')

# %% [markdown]
# ## 2. The three pieces that make a neural network
#
# They live in the `nmg` package so later lessons reuse them; printed here so you can read them in place.
#
# **The loss** (`metrics.ic_loss`): minus the daily correlation between scores and target. Pearson on a
# ranked target is almost Spearman, but smooth, so gradients exist.

# %%
print(inspect.getsource(metrics.ic_loss))

# %% [markdown]
# **The network** (`models.MLP`): 10 inputs → 32 neurons → 32 neurons → 1 score. `nn.Linear` acts on the
# last axis, so the same network scores every stock on every day.

# %%
print(inspect.getsource(models.MLP))

# %% [markdown]
# **The training loop** (`train.train_network`): shuffle days → batch → score → loss → `backward()` → `step()`;
# after each epoch, measure validation IC and keep the best epoch.

# %%
print(inspect.getsource(train.train_network))

# %% [markdown]
# ## 3. Walk-forward: one model per test year
#
# For each test year 2016–2023, imvf's `make_window` sets the boundaries and `split_masks` asserts the purge.
# Ridge and 5 networks (one per seed) are trained on identical days; the 5 network scores are averaged.

# %%
t0 = time.time()
wf = train.walk_forward(dd, H, TRAIN_START, SEEDS, device=DEVICE)
print(f'headline run: {time.time() - t0:.0f}s')
scores = wf.scores
for name in ['momentum', 'reversal', 'low_vol', 'illiquidity', 'reversal_1w', 'blend']:
    scores[name] = dd.pack(panel[f'b_{name}'].to_numpy())
TEST = wf.test_days

# %% [markdown]
# ## 4. Results: does the network rank better than ridge?

# %%
SIGNALS = ['mlp', 'ridge', 'momentum', 'reversal', 'reversal_1w', 'low_vol', 'illiquidity', 'blend']
summary = pd.DataFrame([evaluate.summarize(dd, scores, s, TEST) for s in SIGNALS])
diffs = pd.DataFrame([evaluate.compare(dd, scores, a, b, TEST)
                      for a, b in [('mlp', 'ridge'), ('mlp', 'momentum'), ('mlp', 'blend'), ('ridge', 'blend')]])
years = evaluate.by_year(dd, scores, ['mlp', 'ridge', 'momentum', 'reversal_1w', 'blend'], TEST)
print(f'Daily {H}-day IC, test years 2016–2023, top {TOP_N} by liquidity')
display(summary); display(diffs); display(years.round(3))

# %% [markdown]
# ## 5. Learning curves: watching the network overfit
#
# Blue: IC on days the model trained on. Orange: IC on the validation block it never trained on. Blue
# climbing while orange flattens or falls is overfitting: the network has started memorising noise.

# %%
probe.learning_curves(wf.histories, train.TEST_YEARS, path=f'{OUT}/learning_curves.png'); plt.show()

# %% [markdown]
# ## 6. Opening the box
#
# The models examined are those that scored the last test year (2023).
#
# ### 6a. Response curves
# A stock with every feature at the day's median; move one feature from bottom rank to top. Ridge can only
# draw straight lines; the network can bend them.

# %%
LAST = train.TEST_YEARS[-1]
last_days = np.flatnonzero(dd.sessions.year == LAST)
f_net = probe.Ensemble([wf.models[(LAST, s)] for s in SEEDS], dd, last_days, DEVICE)
f_lin = probe.Linear(wf.ridge[LAST], dd, last_days)
probe.response_curves(f_net, f_lin, FEATURES, path=f'{OUT}/response_curves.png',
                      title=f'Response to one feature, all others at the median (models for {LAST})'); plt.show()

# %% [markdown]
# ### 6b. Interactions: does one feature's effect depend on another?
# The map shows f(a, b) − f(a, mid) − f(mid, b) + f(mid, mid): what is left after each feature's own effect.
# For ridge it is zero everywhere by construction. A pattern means the network learned an "only when" rule.

# %%
PAIRS = [('rev_1w', 'adv_60'), ('mom_12_1', 'vol_60'), ('rev_1m', 'adv_60')]
_, maps = probe.interaction_maps(f_net, FEATURES, PAIRS, path=f'{OUT}/interactions.png'); plt.show()

# %% [markdown]
# ### 6c. The neurons: which "factors" did the network invent?
# For each first-layer neuron (seed 0): how often it fires, which input it tracks most, and its own IC.
# Read the labels as hypotheses to check against the interaction maps, not as conclusions.

# %%
neurons, _ = probe.neuron_table(wf.models[(LAST, 0)], dd, last_days, FEATURES, DEVICE, path=f'{OUT}/neurons.png'); plt.show()
print(f'dead neurons (active on <1% of rows): {(neurons["active_share"] < 0.01).sum()} of {len(neurons)}')
display(neurons.reindex(neurons['neuron_ic'].abs().sort_values(ascending=False).index).head(10).round(3))

# %% [markdown]
# ## 7. Declared robustness check: training from 2014 instead of 2011

# %%
t0 = time.time()
wf14 = train.walk_forward(dd, H, ROBUSTNESS_START, SEEDS, device=DEVICE, tag='[2014 start] ')
print(f'robustness run: {time.time() - t0:.0f}s')
scores['mlp_2014'], scores['ridge_2014'] = wf14.scores['mlp'], wf14.scores['ridge']
robust = pd.DataFrame([evaluate.summarize(dd, scores, s, TEST) for s in ('mlp_2014', 'ridge_2014')])
robust_diffs = pd.DataFrame([evaluate.compare(dd, scores, a, b, TEST)
                             for a, b in [('mlp_2014', 'ridge_2014'), ('mlp_2014', 'mlp'), ('ridge_2014', 'ridge')]])
display(robust); display(robust_diffs)

# %% [markdown]
# ## 8. Checking the expectations, saving, logging

# %%
mr = diffs.set_index('comparison').loc['mlp − ridge']
r14 = robust_diffs.set_index('comparison').loc['mlp_2014 − ridge_2014']
fmt = lambda r: f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
checks = []
if not DRY_RUN:   # on synthetic data the planted interaction makes E1 false by design; E5 replaces it
    checks.append(('E1 MLP ≈ ridge (CI of difference includes 0)', mr['ci_low'] <= 0 <= mr['ci_high'], fmt(mr)))
after_peak = wf.histories.groupby(['test_year', 'seed']).apply(
    lambda h: h['train_ic'].iloc[-1] > h.loc[h['val_ic'].idxmax(), 'train_ic'], include_groups=False)
checks.append(('E3 training IC still rising after the best validation epoch (majority of models)',
               after_peak.mean() > 0.5, f'{after_peak.mean():.0%} of models'))
if DRY_RUN:
    checks.append(('E5 MLP beats ridge on the planted signal (CI above 0)', mr['ci_low'] > 0, fmt(mr)))
checks.append(('E6 2014 start keeps the sign of MLP − ridge', np.sign(mr['diff']) == np.sign(r14['diff']), fmt(r14)))
check_lines = [f"{'HOLDS' if ok else 'FAILS'}  {name}  {detail}" for name, ok, detail in checks]
print('\n'.join(check_lines))
print('E2 and E4 are read off the tables and figures above.')

summary.to_csv(f'{OUT}/ic_summary.csv', index=False)
diffs.to_csv(f'{OUT}/ic_differences.csv', index=False)
years.to_csv(f'{OUT}/ic_by_year.csv')
pd.concat([robust, robust_diffs]).to_csv(f'{OUT}/robustness_2014_start.csv', index=False)
wf.windows.to_csv(f'{OUT}/windows.csv', index=False)
wf.histories.to_csv(f'{OUT}/learning_curves.csv', index=False)
neurons.to_csv(f'{OUT}/neurons_{LAST}_seed0.csv')
pd.DataFrame({f'{a}×{b}': [float(np.abs(m).max())] for (a, b), m in maps.items()}).to_csv(f'{OUT}/interaction_strength.csv', index=False)

config = {'lesson': 1, 'commit': COMMIT, 'dry_run': DRY_RUN, 'universe': f'top {TOP_N} by 126d traded value, semiannual',
          'horizon': H, 'hp': train.HP_LESSON1, 'seeds': SEEDS, 'target': f'gaussian rank fwd_{H}', 'loss': 'neg daily pearson'}
log_rows = pd.concat([summary.assign(train_start=TRAIN_START), robust.assign(train_start=ROBUSTNESS_START)])
evaluate.log_trials(f'{OUT}/../trial_log.csv', 1, log_rows, config, note='DRY RUN (synthetic)' if DRY_RUN else '')

with open(f'{OUT}/RESULTS.md', 'w') as f:
    f.write(f'# Lesson 1 results ({"dry run, synthetic data" if DRY_RUN else "NSE data"})\n\n')
    f.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}, device {DEVICE}.\n\n')
    f.write(f'## Daily {H}-day IC, test years 2016–2023\n\n' + summary.round(4).to_markdown(index=False) + '\n\n')
    f.write('## Differences, identical days\n\n' + pd.concat([diffs, robust_diffs]).round(4).to_markdown(index=False) + '\n\n')
    f.write('## Mean IC by year\n\n' + years.round(3).to_markdown() + '\n\n')
    f.write('## Expectation checks\n\n```\n' + '\n'.join(check_lines) + '\n```\n\n')
    f.write('## Interaction strength (max |pure interaction|, cross-sectional SD)\n\n'
            + '\n'.join(f'- {a} × {b}: {np.abs(m).max():.3f}' for (a, b), m in maps.items()) + '\n')
print(f'\nSaved to {OUT} (RESULTS.md summarises the run)')
