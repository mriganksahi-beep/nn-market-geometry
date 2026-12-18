# %% [markdown]
# # Final step 1: the freeze (development data only)
#
# *nn-market-geometry · freeze · top 200 · 2016–2023 · no holdout data is read*
#
# The frozen specification, by the rule written before lessons 7–10 (docs/PLAN.md):
#
# - **Signal:** the stack: equal-weighted average of the lesson 4c hybrid (5 networks), lesson 7's tuned wide hybrid
#   (3 networks) and lesson 5b's attention-v2 (T3, confirmed).
# - **Trading:** lesson 9's learned no-trade band (K1, confirmed). For the holdout the rule is fixed now: the one of the
#   72 that did best on the stack over all of 2016–2023.
#
# This notebook fixes that rule and then, before anyone sees the holdout, describes how robust the confirmed results are
# and how much the holdout can tell us. Nothing here changes the specification.
#
# | part | question |
# |---|---|
# | robustness | do the trading gains survive costs 1.5× and 2× higher? without 2018–2019? how deep are the drawdowns? how much money could it run? |
# | power | over the holdout's ~2.9 years, how large an edge can each test detect, and how likely is it to confirm what development found? |
# | deflated Sharpe | allowing for how many things we tried, how likely is the best strategy's Sharpe ratio to be real? |
#
# **Run time:** about 30 minutes on CPU (models reloaded, nothing retrained).

# %%
# ---- settings ----
DRY_RUN = False
DRY_VARIANT = 'ohlc'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
NB_VERSION = '2026-12-18a'               # must match nmg.NOTEBOOK_VERSIONS['final_freeze']
HOLDOUT_DAYS_EST = 720                   # about 2.9 years of sessions (data note: prices to 30 Nov 2026); the holdout is not read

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
if nmg.NOTEBOOK_VERSIONS['final_freeze'] != NB_VERSION:
    raise RuntimeError('This copy of the notebook is out of date. Close it and open the latest from GitHub: '
                       'https://colab.research.google.com/github/mriganksahi-beep/nn-market-geometry/blob/main/notebooks/final_freeze.ipynb')
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
sfx = f'_dry_run_{DRY_VARIANT}' if DRY_RUN else ''
LESSON4_OUT, LESSON4C_OUT, LESSON5B_OUT, LESSON7_OUT, OUT = (f'{PROJECT_DIR}/{n}{sfx}' for n in ('lesson4', 'lesson4c', 'lesson5b', 'lesson7', 'final_freeze'))
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import time, json, gc
import numpy as np, pandas as pd, torch
from IPython.display import display
from nmg import pipeline4, evaluate, portfolio, wide, trading9 as t9, lesson10 as l10, final
from nmg.metrics import daily_ic

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
SYNTH = DRY_VARIANT if DRY_RUN else 'basic'
H, TRAIN_START = pipeline4.H, pipeline4.TRAIN_START
pd.options.display.float_format = '{:.4f}'.format
print(f'device {DEVICE} | dry run {DRY_RUN} | commit {COMMIT or "none"}')

# %% [markdown]
# ## 1. Reload the three models and build the stack (as lesson 10; nothing retrained)

# %%
t0 = time.time()
torch.set_num_threads(max(1, os.cpu_count() or 1))
L = pipeline4.load(CACHE, DRY_RUN, SYNTH, LESSON4_OUT, DEVICE)
dd, panel, TEST, top100, S = L['dd'], L['panel'], L['test'], L['top100'], L['settings']
ddh, wf_h, epochs, ckpt_h = pipeline4.load_hybrids(L, LESSON4C_OUT, DEVICE)
L['ddseq'].torch_cache.clear()
A2 = pipeline4.load_attention_v2(L, ddh, wf_h.models, ckpt_h, ROOT, CACHE, LESSON5B_OUT, SYNTH, DEVICE)
YEARS = list(S['test_years'])
SEEDS7 = tuple(S['seeds'][:3])
ddw, panel_w = wide.load_wide(CACHE, DRY_RUN, SYNTH, TRAIN_START, H, dd.sessions)
FP7 = wide.fingerprint(S, epochs, len(panel_w), SEEDS7, wide.checksum(ddw, ddh))
l10.require_checkpoints(f'{LESSON7_OUT}/checkpoints_{FP7}', YEARS, SEEDS7, epochs)
stamps = l10.checkpoint_stamps(f'{LESSON7_OUT}/checkpoints_{FP7}', YEARS, SEEDS7)
R7 = wide.run(ddw, ddh, epochs, YEARS, SEEDS7, H, TRAIN_START, DEVICE, checkpoint=f'{LESSON7_OUT}/checkpoints_{FP7}', verbose=False)
assert stamps == l10.checkpoint_stamps(f'{LESSON7_OUT}/checkpoints_{FP7}', YEARS, SEEDS7), 'lesson 7 networks were fine-tuned again, not reused'
scores = {'ridge-10': L['scores']['ridge-10'], 'hybrid': wf_h.scores['mlp'], 'wide (tuned)': R7['tuned'], 'attention-v2': A2['score']}
del ddw, panel_w, R7; gc.collect()
scores['stack'] = final.stack([scores[m] for m in ('hybrid', 'wide (tuned)', 'attention-v2')], dd.exists)
L10 = f'{PROJECT_DIR}/lesson10{sfx}/ic.csv'
if os.path.exists(L10):
    want = pd.read_csv(L10).set_index('signal').loc['stack', 'mean_ic']
    got = evaluate.summarize(dd, scores, 'stack', TEST)['mean_ic']
    assert abs(got - want) < 1e-6, f'the stack ({got:.6f}) differs from lesson 10 ({want:.6f})'
    print('the stack reproduces lesson 10 exactly')
fwd = dd.pack(panel[f'fwd_{H}'].to_numpy())
tv = dd.pack(panel['tv126'].to_numpy())
cost = portfolio.liquidity_cost(dd, tv)
print(f'reloaded in {time.time() - t0:.0f}s')

# %% [markdown]
# ## 2. Fix the holdout's trading rule
# All 72 rules on the stack over 2016–2023; the rule with the highest net excess is frozen for the holdout.

# %%
runs = [t9.rule_portfolios(dd, scores['stack'], fwd, cost, TEST, rule) for rule in t9.GRID]
RULE_I, RULE = final.frozen_rule(runs)
ref_stack = t9.rule_portfolios(dd, scores['stack'], fwd, cost, TEST)
learned_stack, picks_stack = t9.learn_band(runs, YEARS)
print(f'frozen rule #{RULE_I}: {RULE}')
spec = dict(signal=['lesson 4c hybrid (5 networks)', "lesson 7 tuned wide hybrid (3 networks)", 'lesson 5b attention-v2'],
            combination='equal-weighted mean of day-standardised scores', rule_index=RULE_I, rule=RULE,
            reference=t9.REFERENCE, holdout_years=list(final.HOLDOUT_YEARS), commit=COMMIT, dry_run=DRY_RUN)
SPEC_PATH = f'{OUT}/frozen_spec.json'
if os.path.exists(f'{PROJECT_DIR}/final_holdout{sfx}/HOLDOUT_OPENED.txt'):
    with open(SPEC_PATH) as fh:
        old = json.load(fh)
    assert old['rule'] == spec['rule'] and old['rule_index'] == spec['rule_index'], 'the holdout was opened with a different frozen rule'
    print('the holdout has been opened: frozen_spec.json is kept as it was')
else:
    with open(SPEC_PATH, 'w') as fh:
        json.dump(spec, fh, indent=2)

# %% [markdown]
# ## 3. Robustness of the confirmed results (descriptive; changes nothing)

# %%
ref_h = t9.rule_portfolios(dd, scores['hybrid'], fwd, cost, TEST)
runs_h = [t9.rule_portfolios(dd, scores['hybrid'], fwd, cost, TEST, rule) for rule in t9.GRID]
learned_h, _ = t9.learn_band(runs_h, YEARS)
K1_DAYS = learned_h.index
rows = []
for scale in (1.0, 1.5, 2.0):
    c = cost * scale
    for name, sig in (('hybrid', scores['hybrid']), ('stack', scores['stack'])):
        if scale == 1.0:
            lb, rf = (learned_h, ref_h) if name == 'hybrid' else (learned_stack, ref_stack)
        else:
            lb, _ = t9.learn_band([t9.rule_portfolios(dd, sig, fwd, c, TEST, rule) for rule in t9.GRID], YEARS)
            rf = t9.rule_portfolios(dd, sig, fwd, c, TEST)
        rows.append(dict(costs=f'×{scale:g}', signal=name, **{f'band − reference {k}': v for k, v in t9.compare(lb, rf, days=K1_DAYS).items() if k != 'days'},
                         band_net_excess=t9.net_excess(lb).mean() * portfolio.ANNUAL))
cost_stress = pd.DataFrame(rows)
display(cost_stress)
ex = K1_DAYS[~K1_DAYS.year.isin([2018, 2019])]
ex_test = TEST[~dd.sessions[TEST].year.isin([2018, 2019])]
without = pd.DataFrame([
    dict(check='K1 hybrid band − reference, net excess', **t9.compare(learned_h, ref_h, days=ex)),
    dict(check='stack band − reference, net excess', **t9.compare(learned_stack, ref_stack, days=ex)),
    dict(check='T3 stack − hybrid, IC', **{k: v for k, v in evaluate.compare(dd, scores, 'stack', 'hybrid', ex_test).items() if k in ('diff', 'ci_low', 'ci_high', 'days')}),
    dict(check='stack IC', **{('diff' if k == 'mean_ic' else k): v for k, v in evaluate.summarize(dd, scores, 'stack', ex_test).items() if k in ('mean_ic', 'ci_low', 'ci_high', 'days')}),
])
display(without)
frozen_dev = runs[RULE_I]
risk = pd.DataFrame([dict(portfolio=n, **final.drawdown_stats(p.loc[p.index.isin(K1_DAYS)]), book_beta=final.book_beta(p.loc[p.index.isin(K1_DAYS)]),
                          net_excess=t9.net_excess(p.loc[p.index.isin(K1_DAYS)]).mean() * portfolio.ANNUAL)
                     for n, p in (('reference (hybrid)', ref_h), ('learned band (hybrid)', learned_h), ('reference (stack)', ref_stack),
                                  ('learned band (stack)', learned_stack), (f'frozen rule #{RULE_I} (stack, in-sample)', frozen_dev))])
display(risk)
last_year = TEST[dd.sessions[TEST].year == YEARS[-1]]
cap = final.capacity(tv, dd.exists, last_year, names=max(1, int(round(dd.exists[last_year].sum(1).mean() * RULE['enter']))))
print(f'rough capacity: about ₹{cap / 1e7:,.0f} crore (new positions at most 5% of a less liquid stock\'s daily traded value)')

# %% [markdown]
# ## 4. Power: what the holdout can and cannot tell us
# Development's day-to-day variability, scaled to the holdout's length (~2.9 years), at each test's level.

# %%
ic = lambda n: daily_ic(scores[n], dd.Y, dd.labelled, dd.sessions, days=TEST)
pw = pd.DataFrame([
    dict(test='F1 stack IC > 0', level='98.33%', **final.power(ic('stack'), HOLDOUT_DAYS_EST, 0.05 / 3)),
    dict(test='F2 stack − ridge-10 IC', level='98.33%', **final.power(ic('stack') - ic('ridge-10'), HOLDOUT_DAYS_EST, 0.05 / 3)),
    dict(test='F3 band − reference, net excess a year', level='98.33%',
         **{k: (v * portfolio.ANNUAL if k in ('dev_effect', 'se_holdout', 'detectable_effect') else v)
            for k, v in final.power((t9.net_excess(learned_stack) - t9.net_excess(ref_stack.loc[learned_stack.index])).dropna(), HOLDOUT_DAYS_EST, 0.05 / 3).items()}),
])
display(pw)

# %% [markdown]
# ## 5. Allowing for how much we tried: the deflated Sharpe ratio
# The trial log counts every configuration run on NSE data in lessons 1–10. The deflated Sharpe ratio is the probability
# that the stack's learned-band Sharpe ratio is above what the best of that many pure-noise strategies would show.

# %%
log = pd.read_csv(f'{PROJECT_DIR}/trial_log.csv') if os.path.exists(f'{PROJECT_DIR}/trial_log.csv') else pd.DataFrame()
n_logged = int((~log.get('note', pd.Series(dtype=str)).fillna('').str.contains('DRY')).sum()) if len(log) else 0
x = t9.net_excess(learned_stack).dropna()
sr_period = x.mean() / x.std(ddof=1)
sr_grid = np.array([t9.net_excess(r).mean() / t9.net_excess(r).std(ddof=1) for r in runs])
from scipy.stats import skew, kurtosis
# Sharpe ratios per five-day cohort return (the basis of every Sharpe in these lessons); independent observations =
# non-overlapping five-day periods
counts = sorted({50, 100, 200} | ({n_logged} if n_logged > 1 else set()))
n_obs = len(x) // portfolio.HOLD
# two spreads of the trials' Sharpe ratios: the 72 rules' (optimistic: near-duplicates) and the spread an estimated Sharpe
# ratio has under no skill, 1/sqrt(n) (conservative)
dsr = pd.DataFrame([dict(trials=n, spread=lab, deflated_sharpe=final.deflated_sharpe(sr_period, n_obs, n, sd, skew(x), kurtosis(x, fisher=False)))
                    for n in counts for lab, sd in (('72 rules', sr_grid.std(ddof=1)), ('no-skill 1/sqrt(n)', max(sr_grid.std(ddof=1), 1 / np.sqrt(n_obs))))])
print(f'trial-log rows on NSE data: {n_logged}; annualised Sharpe of the stack band {sr_period * np.sqrt(portfolio.ANNUAL):.2f}')
display(dsr)

# %% [markdown]
# ## 6. Saving

# %%
for name, obj in (('cost_stress', cost_stress), ('without_2018_2019', without), ('risk', risk), ('power', pw), ('deflated_sharpe', dsr),
                  ('stack_band_choices', picks_stack)):
    obj.to_csv(f'{OUT}/{name}.csv', index=False)
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Freeze ({"dry run, " + SYNTH if DRY_RUN else "NSE data"}, development 2016–2023 only)\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}.\n\n')
    fh.write(f'## Frozen trading rule for the holdout\n\nRule #{RULE_I}: {json.dumps(RULE)}\n\n')
    fh.write('## Cost stress (2017–2023, 95%; net excess a year)\n\n' + cost_stress.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## Without 2018 and 2019 (95%)\n\n' + without.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## Risk (2017–2023)\n\n' + risk.round(4).to_markdown(index=False) + '\n\n')
    fh.write(f'Rough capacity: about ₹{cap / 1e7:,.0f} crore.\n\n')
    fh.write(f'## Power over the holdout (~{HOLDOUT_DAYS_EST} sessions)\n\n' + pw.round(4).to_markdown(index=False) + '\n\n')
    fh.write(f'## Deflated Sharpe ratio (trial-log rows on NSE data: {n_logged})\n\n' + dsr.round(3).to_markdown(index=False) + '\n')
print(f'Saved to {OUT}')
