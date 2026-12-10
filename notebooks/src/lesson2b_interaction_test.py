# %% [markdown]
# # Lesson 2b: Do the network's interactions predict anything?
#
# *nn-market-geometry · a short test between lessons 2 and 3 · top 100 Nifty 500 stocks by liquidity*
#
# Lesson 2 found three interactions that the networks express every year, all involving 12-month momentum:
# with last week's return, with 60-day volatility, and with the position against the 200-day average. The
# networks still do not clearly beat ridge, which cannot use interactions at all. So are these interactions
# information about the market, or only habits of the networks?
#
# **The test.** Give ridge the interactions as extra inputs and see whether it predicts better on years it
# has not seen. If it does, neural networks have found something about Indian large caps that a linear
# model missed. If it does not, the interactions describe the networks, not the market.
#
# **Run time.** About 15 minutes on GPU, 25 on CPU. If Colab disconnects, reconnect and Run all again: trained networks
# are saved to Drive as they finish, so the rerun picks up where it stopped.

# %% [markdown]
# **Correction (10 December 2026).** The first NSE run of this notebook used a version of the 2D interaction maps
# that two independent code reviews found to be wrong for correlated features (see lesson 2). The maps, and so the
# pairs selected here, now use the corrected method. The test itself is unchanged.
#
# ## Written down before running (pre-registration)
#
# **No look-ahead in choosing the interactions.** Lesson 2 picked its three pairs from networks trained up
# to 2022, so testing those pairs on 2016 would let later data choose what is tested earlier. Here the pairs
# are chosen again for each test year Y, using only:
# - the networks trained to predict 2016, 2017, …, Y (each trained only on data before its own year), and
# - each network's maps measured on the stocks of the year *before* the one it predicts.
#
# A pair is selected for year Y if it passes lesson 2's rule across those networks (leave-one-year-out
# correlation ≥ 0.5, agreement in at least 75% of years, strength ≥ 0.15 cross-sectional SD, the bar as recalibrated in lesson 2). At least three
# years of networks are needed, so the test years are **2018–2023**.
#
# **How ridge uses an interaction.** One extra input per selected pair: the product of the two features'
# centred ranks. It is the simplest form an interaction can take, chosen now and not tuned. If the true
# shape is very different (lesson 2's 200-day-average pattern sits mostly in one corner), the product form
# will capture it poorly; that is a limit of this test, recorded in advance.
#
# **Training.** Lesson 2's recipe: epochs per test year as chosen in lesson 2's NSE run, 5 networks per
# year for the maps (maps are averaged over seeds, and lesson 2 showed 5-network ensembles agree at 0.97).
#
# **Primary result.** Daily IC of *ridge + selected interactions* minus *ridge*, 2018–2023, identical days,
# block-bootstrap CI. The interactions **add predictive power** only if the lower end of the CI is above zero.
#
# **Secondary, labelled as partly in-sample.** Lesson 2's three pairs added to ridge for all of 2016–2023.
#
# Expectations:
# 1. **E1.** Momentum × last week's return is selected in every test year (in lesson 2 it recurred in 8 of 8 years, correlation 0.98).
# 2. **E2.** Each selected product term keeps the same sign in every year it is used.
# 3. **E3.** The gain is small: between 0 and +0.006 (the network's own lead over ridge), with a CI that includes zero.
# 4. **E4 (dry run).** The planted pair is selected every year and ridge with it beats plain ridge (CI above zero).

# %%
# ---- settings ----
DRY_RUN = True
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
H = 5
TOP_N = 100
TRAIN_START = '2011-01-01'
SEEDS = [0, 1, 2, 3, 4]
EPOCHS_NSE = {2016: 4, 2017: 4, 2018: 26, 2019: 23, 2020: 23, 2021: 21, 2022: 28, 2023: 28}   # lesson 2's choice
EPOCHS_DRY = {y: 10 for y in range(2016, 2024)}
LESSON2_PAIRS = [('mom_12_1', 'ma_200'), ('mom_12_1', 'rev_1w'), ('mom_12_1', 'vol_60')]
PLANTED_PAIR = ('rev_1w', 'adv_60')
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
OUT = OUT or (f'{PROJECT_DIR}/lesson2b_dry_run' if DRY_RUN else f'{PROJECT_DIR}/lesson2b')
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)
CKPT = f'{OUT}/checkpoints'      # every trained network is saved here; rerunning skips finished ones

import time
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import display
from imvf.research.features import FEATURES
from imvf.research.models import RIDGE_ALPHAS
from nmg import universe, tensors, train, evaluate, interactions

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
pd.options.display.float_format = '{:.4f}'.format
HP = train.HP_LESSON1
EPOCHS = EPOCHS_DRY if DRY_RUN else EPOCHS_NSE
FIXED_PAIRS = [PLANTED_PAIR] if DRY_RUN else LESSON2_PAIRS
TEST_YEARS = list(range(2018, 2024))
print(f'device {DEVICE} | dry run {DRY_RUN} | commit {COMMIT or "none"} | outputs → {OUT}')

# %%
t0 = time.time()
panel = universe.load_or_build_panel(CACHE, DRY_RUN, start=TRAIN_START, top_n=TOP_N, horizons=(H, 20))
x_cols = tensors.add_inputs_and_target(panel, label=f'fwd_{H}')
dd = tensors.pack_panel(panel, x_cols)
print(f'{dd.D} days x {dd.nmax} slots x {dd.F} features ({time.time() - t0:.0f}s)')

# %% [markdown]
# ## 1. Networks for each year, and their interaction maps
#
# Five networks per year 2016–2023, trained exactly as in lesson 2. Each network's maps are measured on the
# stocks of the year before the one it predicts, so nothing from its test year is used.

# %%
t0 = time.time()
wf = train.walk_forward_fixed(dd, H, TRAIN_START, SEEDS, EPOCHS, HP, DEVICE, test_years=tuple(range(2016, 2024)), checkpoint=CKPT)
rng = np.random.default_rng(1)
maps_by_year = {}
for year in range(2016, 2024):
    prior = np.flatnonzero(dd.sessions.year == year - 1)
    rows = dd.X[prior][dd.exists[prior]]
    rows = rows[rng.choice(len(rows), size=min(6000, len(rows)), replace=False)]
    maps_by_year[year] = interactions.maps_for_models([wf.models[(year, s)] for s in SEEDS], dd, rows, prior, DEVICE, dd.F)
print(f'networks and maps: {time.time() - t0:.0f}s')

# %% [markdown]
# ## 2. Choosing the interactions year by year, then testing them in ridge

# %%
blank = lambda: np.full((dd.D, dd.nmax), np.nan, 'float32')
scores = {'ridge': blank(), 'ridge_plus_interactions': blank(), 'ridge_plus_lesson2_pairs': blank(), 'networks_5': wf.scores['mlp']}
fixed = [(FEATURES.index(a), FEATURES.index(b)) for a, b in FIXED_PAIRS]
chosen, coefs = [], []
for year in range(2016, 2024):
    tr, va, te = train.fold_days(dd, year, H, TRAIN_START)
    beta, _ = interactions.ridge_fit_on(dd.X, dd, tr, va, RIDGE_ALPHAS)
    scores['ridge'][te] = dd.X[te] @ beta
    Xf = interactions.with_products(dd.X, fixed)
    bf, _ = interactions.ridge_fit_on(Xf, dd, tr, va, RIDGE_ALPHAS)
    scores['ridge_plus_lesson2_pairs'][te] = Xf[te] @ bf
    if year not in TEST_YEARS:
        continue
    table = interactions.recurring({k: maps_by_year[k] for k in range(2016, year + 1)}, FEATURES)
    pairs = [tuple(p) for p in table.loc[table['recurs'], 'pair']]
    Xa = interactions.with_products(dd.X, pairs)
    ba, alpha = interactions.ridge_fit_on(Xa, dd, tr, va, RIDGE_ALPHAS)
    scores['ridge_plus_interactions'][te] = Xa[te] @ ba
    chosen.append({'test_year': year, 'networks_used': f'2016–{year}', 'pairs_selected': len(pairs),
                   'pairs': '; '.join(table.loc[table['recurs'], 'name']) or '(none)', 'ridge_alpha': alpha})
    for k, (a, b) in enumerate(pairs):
        coefs.append({'test_year': year, 'pair': f'{FEATURES[a]} × {FEATURES[b]}', 'coefficient': ba[dd.F + k]})
chosen, coefs = pd.DataFrame(chosen), pd.DataFrame(coefs)
display(chosen)
if len(coefs):
    display(coefs.pivot(index='pair', columns='test_year', values='coefficient').round(3))

# %% [markdown]
# ## 3. Results

# %%
TEST = np.flatnonzero(dd.sessions.year.isin(TEST_YEARS))
ALL = np.flatnonzero(dd.sessions.year.isin(range(2016, 2024)))
summary = pd.DataFrame([evaluate.summarize(dd, scores, s, TEST) for s in ('ridge_plus_interactions', 'ridge', 'networks_5')])
primary = pd.DataFrame([evaluate.compare(dd, scores, 'ridge_plus_interactions', 'ridge', TEST),
                        evaluate.compare(dd, scores, 'networks_5', 'ridge', TEST)])
secondary = pd.DataFrame([evaluate.compare(dd, scores, 'ridge_plus_lesson2_pairs', 'ridge', ALL)])
years = evaluate.by_year(dd, scores, ['ridge_plus_interactions', 'ridge', 'networks_5'], TEST)
print('Primary: test years 2018–2023, interactions chosen without look-ahead'); display(summary); display(primary)
print('Mean IC by year'); display(years.round(3))
print("Secondary (partly in-sample selection): lesson 2's fixed pairs, 2016–2023"); display(secondary)

d = (evaluate.ic_series(dd, scores['ridge_plus_interactions'], TEST) - evaluate.ic_series(dd, scores['ridge'], TEST)).dropna()
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(d.cumsum().index, d.cumsum().values)
ax.axhline(0, color='grey', lw=0.5)
ax.set_ylabel('cumulative daily IC difference'); ax.set_title('Ridge + interactions minus ridge, accumulated day by day (2018–2023)')
fig.tight_layout(); fig.savefig(f'{OUT}/cumulative_ic_difference.png', dpi=120); plt.show()

# %% [markdown]
# ## 4. Checking the expectations, saving, logging

# %%
p = primary.set_index('comparison').loc['ridge_plus_interactions − ridge']
nothing_selected = chosen['pairs_selected'].sum() == 0      # then ridge + interactions IS ridge: there is nothing to test
fmt = lambda x: f"{x['diff']:+.4f} [{x['ci_low']:+.4f}, {x['ci_high']:+.4f}]"
mom_rev = 'mom_12_1 × rev_1w'
sel_every_year = lambda name: all(name in s.split('; ') for s in chosen['pairs'])
sign_stable = coefs.groupby('pair')['coefficient'].apply(lambda c: (np.sign(c) == np.sign(c.iloc[0])).all()) if len(coefs) else pd.Series(dtype=bool)
checks = []
if not DRY_RUN:
    checks.append(('E1 momentum × last week\'s return selected in every test year', sel_every_year(mom_rev), ''))
if len(sign_stable):
    checks.append(('E2 every selected product term keeps its sign across years', bool(sign_stable.all()),
                   ', '.join(f'{k}: {"stable" if v else "flips"}' for k, v in sign_stable.items())))
if not DRY_RUN and not nothing_selected:
    checks.append(('E3 gain between 0 and +0.006, CI includes zero',
                   0 <= p['diff'] <= 0.006 and p['ci_low'] <= 0 <= p['ci_high'], fmt(p)))
else:
    planted = f'{PLANTED_PAIR[0]} × {PLANTED_PAIR[1]}'
    checks.append(('E4 planted pair selected every year', sel_every_year(planted), ''))
    checks.append(('E4 ridge + interactions beats ridge (CI above 0)', p['ci_low'] > 0, fmt(p)))
if nothing_selected:
    verdict = ('NOT TESTED: no interaction passed the selection rule in any test year, so ridge + interactions is identical '
               'to ridge (difference exactly zero by construction). E2 and E3 do not apply. See the secondary result.')
elif p['ci_low'] > 0:
    verdict = 'the interactions ADD predictive power out of sample'
else:
    verdict = 'no evidence that the interactions add predictive power: they describe the networks, not (yet) the market'
check_lines = [f"{'HOLDS' if ok else 'FAILS'}  {name}  {('(' + detail + ')') if detail else ''}" for name, ok, detail in checks]
check_lines.append(f'PRIMARY  {fmt(p)} → {verdict}')
sec = secondary.iloc[0]
check_lines.append(f"SECONDARY  lesson 2's original pairs added to ridge, 2016–2023 (partly in-sample): {fmt(sec)}")
print('\n'.join(check_lines))

chosen.to_csv(f'{OUT}/pairs_selected_by_year.csv', index=False)
coefs.to_csv(f'{OUT}/product_coefficients.csv', index=False)
summary.to_csv(f'{OUT}/ic_summary.csv', index=False)
pd.concat([primary, secondary]).to_csv(f'{OUT}/ic_differences.csv', index=False)
years.to_csv(f'{OUT}/ic_by_year.csv')
config = {'lesson': '2b', 'commit': COMMIT, 'dry_run': DRY_RUN, 'horizon': H, 'epochs': EPOCHS, 'seeds': SEEDS,
          'rule': interactions.RULE, 'interaction_form': 'product of centred ranks'}
log_rows = pd.concat([summary.assign(period='2018-2023'),
                      pd.DataFrame([evaluate.summarize(dd, scores, 'ridge_plus_lesson2_pairs', ALL)]).assign(period='2016-2023, partly in-sample')])
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', '2b', log_rows, config,
                    note='DRY RUN (synthetic)' if DRY_RUN else 'every signal scored on test years')
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 2b results ({"dry run, synthetic data" if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}, device {DEVICE}.\n\n')
    fh.write('## Interactions chosen without look-ahead\n\n' + chosen.to_markdown(index=False) + '\n\n')
    if len(coefs):
        fh.write('## Product-term coefficients by year\n\n' + coefs.pivot(index='pair', columns='test_year', values='coefficient').round(3).to_markdown() + '\n\n')
    fh.write('## Daily 5-day IC, 2018–2023\n\n' + summary.round(4).to_markdown(index=False) + '\n\n' + primary.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## By year\n\n' + years.round(3).to_markdown() + '\n\n')
    fh.write("## Secondary (partly in-sample): lesson 2's pairs, 2016–2023\n\n" + secondary.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## Expectation checks\n\n```\n' + '\n'.join(check_lines) + '\n```\n')
print(f'\nSaved to {OUT}')
