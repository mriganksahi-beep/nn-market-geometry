# %% [markdown]
# # Lesson 2: Training discipline
#
# *nn-market-geometry · lesson 2 of 7 · the 100 most liquid Nifty 500 stocks · 2011–2023 (2024+ sealed)*
#
# Lesson 1 found that a small network ranks stocks about as well as ridge, and exposed three weaknesses in
# how we trained and read it:
#
# 1. **Early stopping chose epochs largely by chance:** validation IC barely moved from epoch to epoch.
# 2. **The interactions we saw came from one year's models,** with no test of whether they recur.
# 3. **The probes described stocks that do not exist:** they moved traded value while holding
#    illiquidity at the median, though the two move together.
#
# This lesson fixes all three and freezes a training recipe for the rest of the project. Concepts are in
# [`docs/lessons/02_training_discipline.md`](../docs/lessons/02_training_discipline.md).
#
# **If Colab disconnects:** reconnect and choose Runtime → Run all again. Every trained network is saved to Drive as
# soon as it finishes (in `checkpoints/`), so the rerun skips them and carries on where it stopped.
#
# **How to run.** Runtime → Run all, dry run first (`DRY_RUN = True`), then `DRY_RUN = False`. Each takes
# about 40–60 minutes on CPU; a GPU runtime is faster. The panel is cached on the first run, so later runs start faster.

# %% [markdown]
# ## Written down before running (pre-registration)
#
# **Parts A and B use validation blocks only;** they are demonstrations and spend no test-year evidence.
# **Part C compares two recipes on the test years 2016–2023** (two entries in the trial log).
#
# | Part | What | Rule |
# |---|---|---|
# | A | Overfitting on purpose | One fold (test year 2019), training and validation days only. Three settings, 3 seeds, 40 epochs each: *no brakes* (64 neurons, no dropout, no weight decay), *lesson 1* (32, dropout 0.2, weight decay 1e-3), *heavy brakes* (32, dropout 0.5, weight decay 1e-2) |
# | B | How noisy is validation IC? | Lesson 1's recipe rerun (5 seeds, early stopping). For each network: the gain early stopping claims (best validation IC − validation IC after epoch 1), tested as a paired difference on the same validation days (block bootstrap, 10-day blocks)* |
# | C | A better recipe | Epochs chosen per test year by averaging validation curves over 3 inner blocks (the validation blocks before the test year and the two years before it) × 2 seeds, smoothed over 3 epochs; then 20 networks trained for exactly that many epochs, averaged. Same training days as lesson 1 |
# | D | Honest probes | Accumulated local effects (ALE) for each feature against lesson 1's median probe, on the last test year's real stocks |
# | E | Which interactions recur? | 2D ALE for all 45 feature pairs, for each of the 160 networks of Part C (8 years × 20 seeds). A pair **recurs** if its yearly maps agree with the other years' average (mean leave-one-year-out correlation ≥ 0.5, agreement in at least 6 of 8 years) **and** it is large enough to matter (strength ≥ 0.15 cross-sectional SD)* |
#
# \* **Corrections after independent code review (10 December 2026), before this notebook's second NSE run.**
# Two reviewers found that the first version of the 2D ALE maps (Part E) was wrong when the two features are
# correlated: the map depended on the order the features were listed and overstated strength. It now follows
# Apley and Zhu exactly (see `nmg.probe.ale_2d`). One reviewer found that Part B compared a *difference* between
# two epochs with the uncertainty of a *level*; it now tests the difference itself, on the same days. The
# strength bar was checked again on synthetic data with the corrected maps before the rerun: two artefact pairs
# then reached 0.106 and 0.116 against 0.26 for the planted pair, so the bar was raised from 0.10 to 0.15.
#
# The strength bar was first added after the synthetic dry run and before any NSE run. On synthetic data with one
# planted interaction, shape agreement alone passed 33 of 45 pairs: networks draw small, consistent interaction-like
# shapes every year because of how they are built, not because of the data. The planted pair had strength 0.25;
# the largest artefact 0.09.
#
# Expectations:
# 1. **E1 (A).** At the final epoch, *no brakes* has the largest gap between training and validation IC and *heavy brakes* the smallest.
# 2. **E2 (B).** In most networks, the paired 95% CI of the gain early stopping claims includes zero: the choice is not distinguishable from noise.
# 3. **E3 (C).** The new recipe's test IC differs from lesson 1's by less than 0.01, and the CI of the difference includes zero. Better training discipline should make results more reliable, not higher.
# 4. **E4 (C).** Two independent ensembles agree more as they grow: the day-by-day correlation between the scores of two disjoint ensembles rises from size 1 to size 10.
# 5. **E5 (D).** ALE and the median probe agree closely for momentum and weekly reversal, and differ more for illiquidity and traded value.
# 6. **E6 (E).** Fewer than 5 of the 45 pairs recur. *Dry run:* the planted pair (`rev_1w` × `adv_60`) recurs.
#
# **Decision rule, fixed now.** If E3 holds (no loss of IC), the new recipe becomes the project's training
# recipe for lessons 3–7. If the new recipe is worse (CI of the difference below zero), lesson 1's recipe stays.

# %%
# ---- settings ----
DRY_RUN = True
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
H = 5
TOP_N = 100
TRAIN_START = '2011-01-01'
SEEDS_L1 = [0, 1, 2, 3, 4]               # lesson 1's recipe, rerun for a like-for-like comparison
SEEDS_NEW = list(range(20))              # the new recipe's ensemble
INNER_SEEDS = [0, 1]                     # seeds per inner block when choosing epochs
MAX_EPOCHS_INNER = 30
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
OUT = OUT or (f'{PROJECT_DIR}/lesson2_dry_run' if DRY_RUN else f'{PROJECT_DIR}/lesson2')
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)
CKPT = f'{OUT}/checkpoints'      # every trained network is saved here; rerunning skips finished ones

import time, itertools
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import display
from imvf.research.features import FEATURES
from imvf.research.metrics import block_bootstrap_ci
from nmg import universe, tensors, models, train, evaluate, probe, metrics

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
pd.options.display.float_format = '{:.4f}'.format
HP = train.HP_LESSON1
F = len(FEATURES)
make_mlp = lambda hp=HP: (lambda: models.MLP(F, hp['hidden'], hp['dropout']))
print(f'device {DEVICE} | dry run {DRY_RUN} | commit {COMMIT or "none"} | outputs → {OUT}')

# %% [markdown]
# ## Data (same panel as lesson 1, cached after the first build)

# %%
t0 = time.time()
panel = universe.load_or_build_panel(CACHE, DRY_RUN, start=TRAIN_START, top_n=TOP_N, horizons=(H, 20))
x_cols = tensors.add_inputs_and_target(panel, label=f'fwd_{H}')
dd = tensors.pack_panel(panel, x_cols)
print(f'{dd.D} days x {dd.nmax} slots x {dd.F} features ({time.time() - t0:.0f}s)')

# %% [markdown]
# ## Part A. Overfitting on purpose
#
# Three networks learn the same training days, for the model that will predict 2019. We watch IC on the
# training days and on the validation block (the 126 days before 2019, never trained on). Brakes are what
# keeps the two lines together: fewer neurons, dropout (switching neurons off at random) and weight decay
# (pulling every weight towards zero). The test year is not touched.

# %%
DEMO_YEAR = 2019
tr_demo, va_demo, _ = train.fold_days(dd, DEMO_YEAR, H, TRAIN_START)
SETTINGS = {
    'no brakes':    HP | dict(hidden=64, dropout=0.0, weight_decay=0.0),
    'lesson 1':     HP,
    'heavy brakes': HP | dict(hidden=32, dropout=0.5, weight_decay=1e-2),
}
t0 = time.time()
demo = []
for name, hp in SETTINGS.items():
    for seed in range(3):
        _, hist, _ = train._train_or_load(f'{CKPT}/demo_{name.replace(" ", "_")}_seed{seed}.pt', make_mlp(hp), DEVICE,
                                         lambda: train.fit(make_mlp(hp), dd, tr_demo, seed, hp, DEVICE, 40, val_days=va_demo))
        demo.append(hist.assign(setting=name, seed=seed))
demo = pd.concat(demo, ignore_index=True)
print(f'Part A: {time.time() - t0:.0f}s')

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, name in zip(axes, SETTINGS):
    m = demo[demo['setting'] == name].groupby('epoch')[['train_ic', 'val_ic']].mean()
    ax.plot(m.index, m['train_ic'], label='training days')
    ax.plot(m.index, m['val_ic'], label='validation block')
    ax.axhline(0, color='grey', lw=0.5); ax.set_title(name); ax.set_xlabel('epoch')
axes[0].set_ylabel('mean daily IC (3 seeds)'); axes[0].legend()
fig.suptitle(f'Overfitting on purpose: the model for {DEMO_YEAR}, validation only'); fig.tight_layout()
fig.savefig(f'{OUT}/A_overfitting.png', dpi=120); plt.show()
gap = demo[demo['epoch'] == demo['epoch'].max()].groupby('setting')[['train_ic', 'val_ic']].mean()
gap['gap'] = gap['train_ic'] - gap['val_ic']
display(gap.loc[list(SETTINGS)])

# %% [markdown]
# ## Part B. How noisy is the validation IC that early stopping relies on?
#
# Lesson 1's recipe is rerun exactly (5 seeds, early stopping on one 126-day block). For every network we
# ask whether the epoch early stopping kept is really better than the first epoch: we score both versions of
# the network on the same 126 validation days and bootstrap the day-by-day difference. If its 95% interval
# includes zero, the chosen epoch is not distinguishable from the first.

# %%
t0 = time.time()
wf_l1 = train.walk_forward(dd, H, TRAIN_START, SEEDS_L1, device=DEVICE, tag='[lesson 1 recipe] ', checkpoint=CKPT)
print(f'lesson 1 recipe: {time.time() - t0:.0f}s')

rows = []
for (year, seed), model in wf_l1.models.items():
    _, va, _ = train.fold_days(dd, year, H, TRAIN_START)
    first = models.MLP(F, HP['hidden'], HP['dropout']).to(DEVICE)
    first.load_state_dict(model.first_epoch_state)
    ic = lambda m: metrics.daily_ic(dd.fill(va, train.predict(m, dd, va, DEVICE)), dd.Y, dd.labelled, dd.sessions, days=va)
    ic_best, ic_first = ic(model), ic(first)
    gain, g_lo, g_hi = block_bootstrap_ci((ic_best - ic_first).dropna(), block=10)   # paired: same days, two epochs
    _, lo, hi = block_bootstrap_ci(ic_best, block=10)
    h = wf_l1.histories[(wf_l1.histories['test_year'] == year) & (wf_l1.histories['seed'] == seed)]
    rows.append({'test_year': year, 'seed': seed, 'claimed_gain': gain, 'gain_ci_low': g_lo, 'gain_ci_high': g_hi,
                 'se_126d_level': (hi - lo) / (2 * 1.96), 'best_epoch': int(h['val_ic'].idxmax() - h.index[0] + 1)})
noise = pd.DataFrame(rows)
noise['gain_significant'] = noise['gain_ci_low'] > 0      # paired test: is the best epoch really better than the first?
print(f"median claimed gain {noise['claimed_gain'].median():.4f} | paired 95% CI excludes zero in "
      f"{noise['gain_significant'].mean():.0%} of {len(noise)} networks | (for scale: median SE of a 126-day IC level "
      f"{noise['se_126d_level'].median():.4f})")
display(noise.groupby('test_year')[['claimed_gain', 'gain_ci_low', 'gain_ci_high', 'best_epoch']].agg(['mean', 'min', 'max']).round(3))

# %% [markdown]
# ## Part C. A better recipe: more evidence for the epoch count, more networks in the average
#
# **Choosing epochs.** For each test year, networks are trained before each of three earlier validation
# blocks (the 126 days before the test year, and before each of the two years before it). Their validation
# curves (3 blocks × 2 seeds) are averaged and smoothed; the peak sets the number of epochs. Six curves
# averaged are far less noisy than one, and none of them touches the test year.
#
# **Ensembling.** Twenty networks then train for exactly that many epochs and their scores are averaged.
# Each network's errors are partly its own (from its random start), and averaging cancels them.

# %%
t0 = time.time()
epochs_by_year, inner = {}, []
for year in train.TEST_YEARS:
    e, curves, smoothed = train.choose_epochs(make_mlp(), dd, year, H, TRAIN_START, INNER_SEEDS, HP, DEVICE,
                                              max_epochs=MAX_EPOCHS_INNER, checkpoint=CKPT)
    epochs_by_year[year] = e
    inner.append(curves.assign(test_year=year))
    print(f'{year}: {e} epochs')
inner = pd.concat(inner, ignore_index=True)
print(f'epoch choice: {time.time() - t0:.0f}s')

fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharey=True)
for ax, year in zip(axes.ravel(), train.TEST_YEARS):
    c = inner[inner['test_year'] == year]
    for (blk, sd), g in c.groupby(['block', 'seed']):
        ax.plot(g['epoch'], g['val_ic'], color='grey', lw=0.6, alpha=0.6)
    ax.plot(c.groupby('epoch')['val_ic'].mean().rolling(3, center=True, min_periods=1).mean(), color='C1', lw=2)
    ax.axvline(epochs_by_year[year], color='black', ls='--', lw=1)
    ax.axhline(0, color='grey', lw=0.5); ax.set_title(f'model for {year}: {epochs_by_year[year]} epochs')
for ax in axes[:, 0]:
    ax.set_ylabel('validation IC')
fig.suptitle('Choosing epochs: six validation curves (grey) and their smoothed average (orange)'); fig.tight_layout()
fig.savefig(f'{OUT}/C_epoch_choice.png', dpi=120); plt.show()

# %%
t0 = time.time()
wf_new = train.walk_forward_fixed(dd, H, TRAIN_START, SEEDS_NEW, epochs_by_year, HP, DEVICE, tag='[new recipe] ', checkpoint=CKPT)
print(f'new recipe: {time.time() - t0:.0f}s')
TEST = wf_new.test_days
scores = {'mlp_lesson1': wf_l1.scores['mlp'], 'mlp_new': wf_new.scores['mlp'], 'ridge': wf_new.scores['ridge']}
summary = pd.DataFrame([evaluate.summarize(dd, scores, s, TEST) for s in scores])
diffs = pd.DataFrame([evaluate.compare(dd, scores, a, b, TEST)
                      for a, b in [('mlp_new', 'mlp_lesson1'), ('mlp_new', 'ridge'), ('mlp_lesson1', 'ridge')]])
display(summary); display(diffs)

# %% [markdown]
# ### Do bigger ensembles agree with each other more?
# Split the 20 networks into two disjoint groups of size k, average each group, and measure how similar the
# two groups' scores are on each test day. If the networks' disagreements are noise, agreement rises with k.
# We also show the test IC of a k-network ensemble (averaged over 20 random draws), which should barely move:
# averaging reduces noise, it does not create signal.

# %%
rng = np.random.default_rng(0)
seed_scores = wf_new.seed_scores
ex = dd.exists[TEST]
agree_rows = []
for k in [k for k in (1, 2, 5, 10) if 2 * k <= len(SEEDS_NEW)]:
    cors, ics = [], []
    for _ in range(20):
        perm = rng.permutation(SEEDS_NEW)
        g1, g2 = perm[:k], perm[k:2 * k]
        s1 = np.nanmean([seed_scores[s][TEST] for s in g1], 0)
        s2 = np.nanmean([seed_scores[s][TEST] for s in g2], 0)
        a, b = np.where(ex, s1, np.nan), np.where(ex, s2, np.nan)
        a = (a - np.nanmean(a, 1, keepdims=True)); b = (b - np.nanmean(b, 1, keepdims=True))
        with np.errstate(invalid='ignore', divide='ignore'):
            cors.append(np.nanmean(np.nansum(a * b, 1) / np.sqrt(np.nansum(a * a, 1) * np.nansum(b * b, 1))))
        full = dd.fill(TEST, s1)
        ics.append(np.nanmean(metrics.daily_ic(full, dd.Y, dd.labelled, dd.sessions, days=TEST)))
    agree_rows.append({'networks_per_ensemble': k, 'agreement_between_two_ensembles': np.mean(cors),
                       'test_ic_mean': np.mean(ics), 'test_ic_spread_across_draws': np.std(ics)})
agree = pd.DataFrame(agree_rows)
display(agree)

# %% [markdown]
# ## Part D. Honest probes: accumulated local effects
#
# First, how strongly the inputs move together. Then, for each feature, two curves for the same 20-network
# ensemble (models for the last test year):
# - **median probe** (lesson 1): a made-up stock with every other feature at the median;
# - **ALE**: real stocks, each nudged within its own neighbourhood of the feature, the local changes added up.
#
# Where a feature is strongly tied to others, the two can disagree, and ALE is the one to believe.

# %%
LAST = train.TEST_YEARS[-1]
last_days = np.flatnonzero(dd.sessions.year == LAST)
rows_last = dd.X[last_days][dd.exists[last_days]]
corr = pd.DataFrame(dd.X[dd.exists], columns=FEATURES).corr(method='spearman')
fig, ax = plt.subplots(figsize=(7, 6))
c = ax.imshow(corr, cmap='RdBu', vmin=-1, vmax=1)
ax.set_xticks(range(F)); ax.set_xticklabels(FEATURES, rotation=45, ha='right'); ax.set_yticks(range(F)); ax.set_yticklabels(FEATURES)
for i in range(F):
    for j in range(F):
        ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center', fontsize=7)
fig.colorbar(c); ax.set_title('How the inputs move together (rank correlation, all stock-days)'); fig.tight_layout()
fig.savefig(f'{OUT}/D_feature_correlation.png', dpi=120); plt.show()

f_net = probe.Ensemble([wf_new.models[(LAST, s)] for s in SEEDS_NEW], dd, last_days, DEVICE)
f_lin = probe.Linear(wf_new.ridge[LAST], dd, last_days)
fig, axes = plt.subplots(2, 5, figsize=(17, 6.5), sharey=True)
gaps = {}
for j, ax in enumerate(axes.ravel()):
    edges, ale = probe.ale_1d(f_net, rows_last, j)
    med = probe.median_probe(f_net, F, j, edges)
    lin_e, lin = probe.ale_1d(f_lin, rows_last, j)
    gaps[FEATURES[j]] = float(np.sqrt(np.mean(((ale - ale.mean()) - (med - med.mean())) ** 2)) / max(np.ptp(ale), np.ptp(med), 1e-9))
    ax.plot(edges + 0.5, ale, label='network, ALE (real stocks)')
    ax.plot(edges + 0.5, med, ':', label='network, median probe')
    ax.plot(lin_e + 0.5, lin, '--', color='grey', label='ridge')
    ax.axhline(0, color='grey', lw=0.5); ax.set_title(f'{FEATURES[j]} (gap {gaps[FEATURES[j]]:.2f})'); ax.set_xlabel('daily rank')
for ax in axes[:, 0]:
    ax.set_ylabel('score effect (cross-sectional SD)')
axes[0, 0].legend(fontsize=7)
fig.suptitle(f'What each feature does: ALE against the median probe (20-network ensemble for {LAST})'); fig.tight_layout()
fig.savefig(f'{OUT}/D_ale_vs_median_probe.png', dpi=120); plt.show()
gaps = pd.Series(gaps, name='rms_gap_over_range')
display(gaps.sort_values().to_frame())

# %% [markdown]
# ## Part E. Which interactions recur?
#
# For every one of the 160 networks (8 test years × 20 seeds), the 2D ALE map of every feature pair is
# computed on that year's real stocks (inputs only; no returns are used). An interaction counts as recurring
# only if each year's map resembles the other years' average, by the rule fixed above.

# %%
t0 = time.time()
PAIRS = list(itertools.combinations(range(F), 2))
rng = np.random.default_rng(1)
maps = {p: [] for p in PAIRS}
for year in train.TEST_YEARS:
    days = np.flatnonzero(dd.sessions.year == year)
    rows = dd.X[days][dd.exists[days]]
    rows = rows[rng.choice(len(rows), size=min(6000, len(rows)), replace=False)]
    year_maps = {p: [] for p in PAIRS}
    for seed in SEEDS_NEW:
        f1 = probe.Ensemble([wf_new.models[(year, seed)]], dd, days, DEVICE)
        for p in PAIRS:
            m, _ = probe.ale_2d(f1, rows, *p)
            year_maps[p].append(m)
    for p in PAIRS:
        maps[p].append(np.stack(year_maps[p]))
print(f'Part E maps: {time.time() - t0:.0f}s')

stab = pd.DataFrame([{'pair': f'{FEATURES[a]} × {FEATURES[b]}', **probe.stability(np.stack(maps[(a, b)]))}
                     for a, b in PAIRS])
STRENGTH_BAR = 0.15
stab['recurs'] = (stab['loo_corr'] >= 0.5) & (stab['years_agree'] >= 6) & (stab['strength'] >= STRENGTH_BAR)
stab = stab.sort_values(['recurs', 'strength'], ascending=False).reset_index(drop=True)
print(f"pairs that recur: {stab['recurs'].sum()} of {len(stab)}")
display(stab.head(12).round(3))

top = stab.head(3)['pair'].tolist()
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, name in zip(axes, top):
    a, b = [FEATURES.index(s) for s in name.split(' × ')]
    m = np.nanmean(np.stack(maps[(a, b)]), axis=(0, 1))
    lim = max(np.nanmax(np.abs(m)), 1e-6)
    cimg = ax.imshow(m.T, origin='lower', extent=[0, 1, 0, 1], cmap='RdBu', vmin=-lim, vmax=lim)
    r = stab.set_index('pair').loc[name]
    ax.set_title(f"{name}\nrecurs: {r['recurs']} (corr {r['loo_corr']:.2f}, {r['years_agree']}/8 years)", fontsize=9)
    ax.set_xlabel(f'{FEATURES[a]} (rank)'); ax.set_ylabel(f'{FEATURES[b]} (rank)')
    fig.colorbar(cimg, ax=ax, fraction=0.046)
fig.suptitle('Strongest interactions, averaged over 160 networks (ALE; blue = score raised, red = lowered; blank = too few stocks)')
fig.tight_layout(); fig.savefig(f'{OUT}/E_top_interactions.png', dpi=120); plt.show()

# %% [markdown]
# ## Checking the expectations, saving, logging

# %%
r = diffs.set_index('comparison')
d_new = r.loc['mlp_new − mlp_lesson1']
fmt = lambda x: f"{x['diff']:+.4f} [{x['ci_low']:+.4f}, {x['ci_high']:+.4f}]"
g = gap.loc[list(SETTINGS), 'gap']
checks = [
    ('E1 no brakes has the largest train–validation gap, heavy brakes the smallest',
     g.idxmax() == 'no brakes' and g.idxmin() == 'heavy brakes', ', '.join(f'{k} {v:.3f}' for k, v in g.items())),
    ('E2 early stopping\'s gain is not significant (paired CI includes 0) in most networks',
     (~noise['gain_significant']).mean() > 0.5, f"not significant in {(~noise['gain_significant']).mean():.0%}"),
    ('E3 new recipe within 0.01 of lesson 1, CI includes 0',
     abs(d_new['diff']) < 0.01 and d_new['ci_low'] <= 0 <= d_new['ci_high'], fmt(d_new)),
    ('E4 agreement between ensembles rises from 1 to 10 networks',
     agree['agreement_between_two_ensembles'].is_monotonic_increasing,
     ' → '.join(f"{v:.2f}" for v in agree['agreement_between_two_ensembles'])),
    ('E5 ALE vs median probe: gap smaller for mom_12_1 and rev_1w than for illiq_60 and adv_60',
     max(gaps['mom_12_1'], gaps['rev_1w']) < min(gaps['illiq_60'], gaps['adv_60']),
     ', '.join(f'{k} {gaps[k]:.2f}' for k in ['mom_12_1', 'rev_1w', 'illiq_60', 'adv_60'])),
    ('E6 fewer than 5 of 45 pairs recur', stab['recurs'].sum() < 5, f"{stab['recurs'].sum()} recur"),
]
if DRY_RUN:
    planted = stab.set_index('pair').loc['rev_1w × adv_60']
    checks.append(('E6 (dry run) the planted pair rev_1w × adv_60 recurs', bool(planted['recurs']),
                   f"corr {planted['loo_corr']:.2f}, {planted['years_agree']}/8 years, strength {planted['strength']:.3f}"))
adopt = d_new['ci_low'] <= 0 <= d_new['ci_high'] or d_new['ci_low'] > 0
check_lines = [f"{'HOLDS' if ok else 'FAILS'}  {name}  ({detail})" for name, ok, detail in checks]
check_lines.append(f"DECISION  {'adopt the new recipe (fixed epochs from 3 inner blocks, 20 networks)' if adopt else 'keep lesson 1 recipe'}")
print('\n'.join(check_lines))

demo.to_csv(f'{OUT}/A_overfitting_curves.csv', index=False)
noise.to_csv(f'{OUT}/B_validation_noise.csv', index=False)
inner.to_csv(f'{OUT}/C_inner_curves.csv', index=False)
pd.Series(epochs_by_year, name='epochs').to_csv(f'{OUT}/C_epochs_by_year.csv')
summary.to_csv(f'{OUT}/C_ic_summary.csv', index=False)
diffs.to_csv(f'{OUT}/C_ic_differences.csv', index=False)
agree.to_csv(f'{OUT}/C_ensemble_agreement.csv', index=False)
gaps.to_csv(f'{OUT}/D_ale_gaps.csv')
corr.to_csv(f'{OUT}/D_feature_correlation.csv')
stab.to_csv(f'{OUT}/E_interaction_stability.csv', index=False)

config = {'lesson': 2, 'commit': COMMIT, 'dry_run': DRY_RUN, 'horizon': H, 'hp': HP, 'train_start': TRAIN_START}
recipes = {'mlp_lesson1': 'early stopping, 5 seeds (rerun of lesson 1)', 'mlp_new': 'fixed epochs from 3 inner blocks, 20 seeds',
           'ridge': 'ridge (rerun)'}
log_rows = summary.assign(recipe=summary['signal'].map(recipes), epochs=str(epochs_by_year))
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', 2, log_rows, config, note='DRY RUN (synthetic)' if DRY_RUN else '')

with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 2 results ({"dry run, synthetic data" if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}, device {DEVICE}.\n\n')
    fh.write('## A. Train–validation gap at epoch 40 (model for 2019, 3 seeds)\n\n' + gap.loc[list(SETTINGS)].round(4).to_markdown() + '\n\n')
    fh.write(f"## B. Early stopping against noise (paired test)\n\nMedian claimed gain {noise['claimed_gain'].median():.4f}; "
             f"paired 95% CI excludes zero in {noise['gain_significant'].mean():.0%} of {len(noise)} networks.\n\n")
    fh.write('## C. Recipes on the test years 2016–2023\n\n' + f'Epochs chosen: {epochs_by_year}\n\n'
             + summary.round(4).to_markdown(index=False) + '\n\n' + diffs.round(4).to_markdown(index=False) + '\n\n'
             + agree.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## D. ALE against the median probe (RMS gap / range)\n\n' + gaps.sort_values().round(3).to_markdown() + '\n\n')
    fh.write(f"## E. Interactions that recur ({stab['recurs'].sum()} of 45)\n\n" + stab.head(12).round(3).to_markdown(index=False) + '\n\n')
    fh.write('## Expectation checks\n\n```\n' + '\n'.join(check_lines) + '\n```\n')
print(f'\nSaved to {OUT} (RESULTS.md summarises the run)')
