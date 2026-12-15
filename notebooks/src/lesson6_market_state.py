# %% [markdown]
# # Lesson 6: Market intelligence — knowing what kind of market it is, and whom to trust
#
# *nn-market-geometry · lesson 6 · top 200 · gate evaluated 2017–2023*
#
# Every model so far used the same recipe every day. Lessons 3, 5 and 5b all hinted that signals behave differently in
# different markets (peer information helped about four times more on stressed days). This lesson adds no new
# information about stocks; it asks whether *timing* what we already have helps.
#
# **Three experts** (frozen; their test-period predictions are genuinely out of sample): the *checklist* (ridge-10),
# the *chart* (the GRU) and *peers* (attention-v2: the hybrid plus what industry peers say).
#
# **The market's state**, 12 numbers known at each day's close: the market's return over 5, 20 and 60 days; its
# volatility; India VIX and US VIX; how spread out stocks' returns are; breadth (share above their 200-day average);
# liquidity; and each expert's recent track record (only predictions whose outcomes are already known). Each is measured
# against its own past only.
#
# **The gate** turns the state into today's weights on the three experts (they sum to 1): 39 numbers in all, deliberately
# small, because eight years hold only a handful of real regime changes. It learns only from the experts' out-of-sample
# predictions, walk-forward: each year's gate is trained on all earlier years, so it is first tested in 2017.
#
# **The twin** is the same gate with the state switched off: one fixed blend for every day. **The placebo** gets the state
# of a random earlier day. Gate minus twin is the value of knowing the market's state.
#
# **Run time.** About 15–25 minutes on a T4 GPU (most of it reloading lesson 5b; the gate itself trains in seconds).

# %% [markdown]
# ## Written down before running (`docs/PLAN.md`, 14 December 2026)
#
# - **M1** gate − twin: is knowing the market's state worth anything?
# - **M2** gate − attention-v2: does it beat our best single model?
#
# 97.5% intervals (Bonferroni over two), 2017–2023, top 200. Secondary: placebo − twin (must not be above zero), sub-universes,
# years, portfolios. Lesson 3's co-movement (compression) measure is deliberately left out of the state, keeping its sealed
# holdout test clean. **Synthetic check** (in the test suite): when the state reveals which expert works when, the gate beats
# its twin; when it does not, it gains nothing.
#
# **My prior.** M1 modest odds; M2 lower.

# %%
# ---- settings ----
DRY_RUN = False                          # the dry run needs earlier lessons' synthetic models, which exist only where they were trained
DRY_VARIANT = 'ohlc'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
NB_VERSION = '2026-12-14a'               # must match nmg.NOTEBOOK_VERSIONS['lesson6']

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
if nmg.NOTEBOOK_VERSIONS['lesson6'] != NB_VERSION:
    raise RuntimeError('This copy of the notebook is out of date. Close it and open the latest from GitHub: '
                       'https://colab.research.google.com/github/mriganksahi-beep/nn-market-geometry/blob/main/notebooks/lesson6_market_state.ipynb')
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
sfx = f'_dry_run_{DRY_VARIANT}' if DRY_RUN else ''
LESSON4_OUT, LESSON4C_OUT, LESSON5B_OUT, OUT = (f'{PROJECT_DIR}/lesson4{sfx}', f'{PROJECT_DIR}/lesson4c{sfx}',
                                                f'{PROJECT_DIR}/lesson5b{sfx}', f'{PROJECT_DIR}/lesson6{sfx}')
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import time
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import display
from nmg import pipeline4, gating, trading, portfolio, evaluate

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
SYNTH = DRY_VARIANT if DRY_RUN else 'basic'
ALPHA = 0.05 / 2
pd.options.display.float_format = '{:.4f}'.format
print(f'device {DEVICE} | dry run {DRY_RUN} | commit {COMMIT or "none"}')

# %% [markdown]
# ## 1. Reload the three experts (nothing retrained)

# %%
t0 = time.time()
torch.set_num_threads(max(1, os.cpu_count() or 1))
L = pipeline4.load(CACHE, DRY_RUN, SYNTH, LESSON4_OUT, DEVICE)
dd, panel, TEST, top100, S = L['dd'], L['panel'], L['test'], L['top100'], L['settings']
ddh, wf_h, _, ckpt_h = pipeline4.load_hybrids(L, LESSON4C_OUT, DEVICE)
A2 = pipeline4.load_attention_v2(L, ddh, wf_h.models, ckpt_h, ROOT, CACHE, LESSON5B_OUT, SYNTH, DEVICE)
experts = {'checklist (ridge-10)': L['scores']['ridge-10'], 'chart (GRU)': L['scores']['gru-seq'], 'peers (attention-v2)': A2['score']}
scores = dict(experts, hybrid=wf_h.scores['mlp'])
print(f'experts reloaded in {time.time() - t0:.0f}s (attention-v2 from {A2["checkpoints"]})')

# %% [markdown]
# ## 2. The market's state

# %%
vix = gating.synthetic_vix(A2['sessions']) if DRY_RUN else gating.fetch_vix(f'{CACHE}/vix_yahoo.parquet')
state = gating.market_state(A2['prices'], panel, A2['sessions'], vix, dd, experts, TEST)
GATE_YEARS = S['test_years'][1:]
TEST6 = np.flatnonzero(dd.sessions.year.isin(GATE_YEARS))
print(f'{state.shape[1]} state variables; gate years {GATE_YEARS[0]}–{GATE_YEARS[-1]} ({len(TEST6)} days)')
display(state.iloc[TEST6].describe().T[['mean', 'std', 'min', 'max']].round(2))

# %% [markdown]
# ## 3. Train the gate, its twin and the placebo (walk-forward, seconds)

# %%
runs = {mode: gating.walk_forward(dd, state, experts, GATE_YEARS, seeds=S['seeds'], mode=mode) for mode in ('gate', 'twin', 'placebo')}
for mode, (s, w, _) in runs.items():
    scores[mode] = s
NAMES = ['checklist (ridge-10)', 'chart (GRU)', 'peers (attention-v2)', 'hybrid', 'twin', 'placebo', 'gate']

# %% [markdown]
# ## 4. The primary tests

# %%
primary = pd.DataFrame([dict(test=q, **evaluate.compare(dd, scores, 'gate', b, TEST6, alpha=ALPHA))
                        for q, b in (('M1', 'twin'), ('M2', 'peers (attention-v2)'))])
primary['confirmed'] = primary['ci_low'] > 0
display(primary)
masks = {'top 200': None, 'top 100': top100, 'ranks 101-200': dd.exists & ~top100}
ics = pd.concat([pd.DataFrame([dict(universe=u, **evaluate.summarize(dd, scores, n, TEST6, mask=m)) for n in NAMES])
                 for u, m in masks.items()], ignore_index=True)
display(ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES])
secondary = pd.DataFrame([evaluate.compare(dd, scores, 'placebo', 'twin', TEST6)]
                         + [dict(universe=u, **evaluate.compare(dd, scores, 'gate', 'twin', TEST6, mask=m)) for u, m in masks.items() if m is not None])
display(secondary)
years = evaluate.by_year(dd, scores, NAMES, TEST6)
display(years)

# %% [markdown]
# ## 5. What the gate learned (descriptive; findings only if M1 holds)
#
# **a. Trust over time.** The gate's weights on the three experts, with dated events.

# %%
w_gate, w_twin = runs['gate'][1].iloc[TEST6], runs['twin'][1].iloc[TEST6]
EVENTS = {'2016-11-08': 'demonetisation', '2018-09-21': 'IL&FS / DHFL', '2020-03-23': 'Covid low', '2022-05-04': 'RBI starts hiking',
          '2023-01-24': 'Adani short report'}
fig, ax = plt.subplots(figsize=(11, 4))
w_gate.rolling(20, min_periods=1).mean().plot(ax=ax, lw=1.2)
for k, c in zip(w_twin.columns, plt.rcParams['axes.prop_cycle'].by_key()['color']):
    ax.axhline(w_twin[k].mean(), color=c, ls=':', lw=0.8)
for d, label in EVENTS.items():
    if w_gate.index.min() <= pd.Timestamp(d) <= w_gate.index.max():
        ax.axvline(pd.Timestamp(d), color='grey', lw=0.5); ax.text(pd.Timestamp(d), 0.97, label, rotation=90, va='top', fontsize=8)
ax.set_ylim(0, 1); ax.set_ylabel('weight (20-day average)'); ax.set_title("Gate's trust in each expert (dotted: the twin's fixed blend)")
fig.tight_layout(); fig.savefig(f'{OUT}/trust_over_time.png', dpi=120); plt.show()

# %% [markdown]
# **b. What moves trust.** The gate's coefficients, averaged over years and seeds. Only differences between experts matter
# (a softmax), so each column is shown relative to its average across the three experts: a positive number means "when
# this variable is high, trust this expert more".

# %%
Acoef = np.mean([m.A.detach().numpy() for m in runs['gate'][2].values()], axis=0)
coef = pd.DataFrame(Acoef - Acoef.mean(0, keepdims=True), index=list(experts), columns=state.columns).T
display(coef.round(3))
logc = ddh.bars[:, 0][ddh.index]                       # regimes as in lessons 5 and 5b: raw 20-day universe volatility
day_ret = np.where(dd.exists & ddh.valid, logc[..., -1] - logc[..., -2], np.nan)
vol20 = pd.Series(np.nanmean(day_ret, 1), index=dd.sessions).rolling(20).std()
vol_regime = pd.qcut(vol20.iloc[TEST6], 3, labels=['calm', 'middle', 'stressed'])
by_regime = w_gate.groupby(vol_regime.to_numpy(), observed=True).mean()
gain = evaluate.ic_series(dd, scores['gate'], TEST6) - evaluate.ic_series(dd, scores['twin'], TEST6)
by_regime['gate − twin IC'] = gain.groupby(vol_regime.reindex(gain.index).to_numpy(), observed=True).mean()
print('average weights and gain by volatility regime:'); display(by_regime.round(4))

# %% [markdown]
# ## 6. As portfolios, after costs (weekly deciles and the lesson 4b buffer)

# %%
fwd = dd.pack(panel['fwd_5'].to_numpy())
cost = portfolio.liquidity_cost(dd, dd.pack(panel['tv126'].to_numpy()))
rows = []
for u, m in (('top 200', None), ('top 100', top100)):
    for n in ('peers (attention-v2)', 'twin', 'gate'):
        for buf in (False, True):
            r = portfolio.summarize_portfolio(trading.buffered_portfolios(dd, scores[n], fwd, cost, TEST6, mask=m, buffer=buf))
            rows.append(dict(universe=u, model=n, buffer=buf, **r))
trades = pd.DataFrame(rows)
cols = ['universe', 'model', 'buffer', 'turnover', 'excess_gross', 'excess_net', 'excess_net_lo', 'excess_net_hi',
        'spread_gross', 'spread_net', 'spread_net_lo', 'spread_net_hi']
display(trades[cols].round(4))

# %% [markdown]
# ## 7. Verdict, saving, logging

# %%
fmt = lambda r: f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
lines = [f"{r['test']:3s} {r['comparison']:34s} {fmt(r)}  (97.5%)  {'CONFIRMED' if r['confirmed'] else 'not confirmed'}"
         for _, r in primary.iterrows()]
placebo_ok = secondary.iloc[0]['ci_low'] <= 0
lines.append(f"placebo − twin {fmt(secondary.iloc[0])} (95%; must not be above zero: states from random earlier days can only add noise) "
             f"{'OK' if placebo_ok else 'FAILED: investigate before reading M1'}")
top = ics[ics['universe'] == 'top 200'].set_index('signal')['mean_ic']
lines.append(f'IC top 200, {GATE_YEARS[0]}–{GATE_YEARS[-1]}: ' + ', '.join(f'{n} {top[n]:+.4f}' for n in NAMES))
print('\n'.join(lines))
for name, obj in (('primary_tests', primary), ('ic_summary', ics), ('secondary', secondary), ('ic_by_year', years),
                  ('portfolios', trades), ('gate_coefficients', coef), ('weights_by_regime', by_regime)):
    obj.to_csv(f'{OUT}/{name}.csv', index=name in ('ic_by_year', 'gate_coefficients', 'weights_by_regime'))
runs['gate'][1].to_csv(f'{OUT}/gate_weights_daily.csv')
config = {'lesson': 6, 'commit': COMMIT, 'dry_run': DRY_RUN, 'variant': SYNTH, 'gate_years': list(GATE_YEARS)}
log_rows = pd.concat([ics.assign(signal=ics['signal'] + ' | ' + ics['universe'])[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']],
                      primary.rename(columns={'comparison': 'signal', 'diff': 'mean_ic'})[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']]])
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', 6, log_rows, config, note=f'DRY RUN ({SYNTH})' if DRY_RUN else '')
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 6 results ({"dry run, " + SYNTH if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}, device {DEVICE}. Gate years {GATE_YEARS[0]}–{GATE_YEARS[-1]}.\n\n')
    fh.write('## Verdict\n\n```\n' + '\n'.join(lines) + '\n```\n\n')
    fh.write(f'## Mean IC ({GATE_YEARS[0]}–{GATE_YEARS[-1]})\n\n' + ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES].round(4).to_markdown() + '\n\n')
    fh.write('## Secondary (95%)\n\n' + secondary.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## By year (top 200)\n\n' + years.round(4).to_markdown() + '\n\n')
    fh.write("## What moves trust (coefficients relative to the experts' average)\n\n" + coef.round(3).to_markdown() + '\n\n')
    fh.write('## Weights and gain by volatility regime\n\n' + by_regime.round(4).to_markdown() + '\n\n')
    fh.write(f"## Twin's fixed blend\n\n{w_twin.mean().round(3).to_dict()}\n\n")
    fh.write('## Portfolios (annualised)\n\n' + trades[cols].round(4).to_markdown(index=False) + '\n')
print(f'\nSaved to {OUT}')
