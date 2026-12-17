# %% [markdown]
# # Lesson 10: Three last arrangements
#
# *nn-market-geometry · lesson 10 · top 200 · test years 2016–2023 (trading 2017–2023)*
#
# Lesson 9 turned the hybrid's ranking skill into returns after costs by trading less and holding longer. Before the
# holdout, three last arrangements, each following from what the evidence says works. None retrains a network from
# scratch.
#
# | test | idea | why the evidence points here |
# |---|---|---|
# | **T1** | aim part of the signal at a month: the hybrid's final layer re-aimed at 20-day returns, blended 50/50 with the 5-day score | the signal's information outlasts a week (lesson 9), but the hybrid only ever learned 5-day returns |
# | **T2** | remove unintended bets: strip from the score the part explained by market beta, size and *statistical industries* | the chart reader leans on volatility (lesson 8) and a 10-stock book can quietly load up on one kind of stock: risk, not skill |
# | **T3** | stack the three best models built differently: hybrid, lesson 7's wide hybrid, attention-v2, equal weights | combining different readers was our one confirmed IC gain (lesson 4b) |
#
# **Statistical industries.** Only today's industry labels exist, and stocks that left the index have none, so grouping
# by them would use knowledge of who survived. Instead, every month the stocks' past year of returns is broken into its
# main common patterns (principal components): stocks that move together get similar loadings. This is how commercial
# risk models do it, and it uses only the past.
#
# **Trading:** every signal is traded with lesson 9's learned band, chosen for that signal each year from earlier years
# only, so trading comparisons run 2017–2023 with no hindsight.
#
# **Run time:** about an hour on CPU. T1's re-aimed layers are saved as they finish.

# %% [markdown]
# ## Written down before running (pre-registration; full text in `docs/PLAN.md`, 17 December 2026)
#
# - **T1** net excess of the learned band, blend − hybrid; **T2** Sharpe ratio of that net excess, neutralised − hybrid;
#   **T3** top-200 IC, stack − hybrid.
# - These are the last trials before the holdout. The week's primary family is now **seven** tests, so each is judged
#   with a **99.29% interval** (Bonferroni over seven), confirmed only if above zero, and **K1 is re-judged** at that level.
#
# **My prior.** T1 modest; T2 a small loss of return and a gain in Sharpe, hard to prove; T3 small (the three models'
# rankings correlate about 0.92).

# %%
# ---- settings ----
DRY_RUN = False                          # the dry run needs lessons 4, 4c, 5b and 7's synthetic models, which only exist where they were trained
DRY_VARIANT = 'ohlc'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
NB_VERSION = '2026-12-17a'               # must match nmg.NOTEBOOK_VERSIONS['lesson10']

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
if nmg.NOTEBOOK_VERSIONS['lesson10'] != NB_VERSION:
    raise RuntimeError('This copy of the notebook is out of date. Close it and open the latest from GitHub: '
                       'https://colab.research.google.com/github/mriganksahi-beep/nn-market-geometry/blob/main/notebooks/lesson10_last_arrangements.ipynb')
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
sfx = f'_dry_run_{DRY_VARIANT}' if DRY_RUN else ''
LESSON4_OUT, LESSON4C_OUT, LESSON5B_OUT, LESSON7_OUT, OUT = (f'{PROJECT_DIR}/lesson{n}{sfx}' for n in ('4', '4c', '5b', '7', '10'))
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import time, json, hashlib, inspect, gc
import numpy as np, pandas as pd, torch
from IPython.display import display
from nmg import pipeline4, attention, train, evaluate, portfolio, tensors, wide, trading9 as t9, lesson10 as l10
from nmg.metrics import daily_ic, zscore_days

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
SYNTH = DRY_VARIANT if DRY_RUN else 'basic'
ALPHA = 0.05 / 7                         # Bonferroni over the week's seven primary tests
H, TRAIN_START = pipeline4.H, pipeline4.TRAIN_START
pd.options.display.float_format = '{:.4f}'.format
print(f'device {DEVICE} | dry run {DRY_RUN} | commit {COMMIT or "none"}')

# %% [markdown]
# ## 1. Reload the models (nothing retrained) and set up trading
# A few minutes for lessons 4, 4c and 5b. Then lesson 9's learned band on the hybrid (72 rules simulated).

# %%
t0 = time.time()
torch.set_num_threads(max(1, os.cpu_count() or 1))
L = pipeline4.load(CACHE, DRY_RUN, SYNTH, LESSON4_OUT, DEVICE)
dd, panel, TEST, top100, S = L['dd'], L['panel'], L['test'], L['top100'], L['settings']
ddh, wf_h, epochs, ckpt_h = pipeline4.load_hybrids(L, LESSON4C_OUT, DEVICE)
L['ddseq'].torch_cache.clear()
A2 = pipeline4.load_attention_v2(L, ddh, wf_h.models, ckpt_h, ROOT, CACHE, LESSON5B_OUT, SYNTH, DEVICE)
YEARS = list(S['test_years'])
fwd = dd.pack(panel[f'fwd_{H}'].to_numpy())
cost = portfolio.liquidity_cost(dd, dd.pack(panel['tv126'].to_numpy()))
scores = {'hybrid': wf_h.scores['mlp'], 'attention-v2': A2['score']}
reference = t9.rule_portfolios(dd, scores['hybrid'], fwd, cost, TEST)

def learned_band(signal):
    """Lesson 9's procedure for one signal: 72 rules simulated, each year the best on earlier years."""
    runs = [t9.rule_portfolios(dd, signal, fwd, cost, TEST, rule) for rule in t9.GRID]
    return t9.learn_band(runs, YEARS)

books, choices = {}, {}
books['hybrid'], choices['hybrid'] = learned_band(scores['hybrid'])
K1_DAYS = books['hybrid'].index
print(f'reloaded and hybrid traded in {time.time() - t0:.0f}s')

# %% [markdown]
# ## 2. K1 re-judged at the stricter level
# The family is now seven tests, so lesson 9's confirmed result must clear a 99.29% interval.

# %%
k1 = dict(test='K1', comparison='learned band − reference (lesson 9)', **t9.compare(books['hybrid'], reference, alpha=ALPHA, days=K1_DAYS))
k1['confirmed'] = k1['ci_low'] > 0
L9 = f'{PROJECT_DIR}/lesson9{sfx}/tests.csv'
if os.path.exists(L9):
    want9 = pd.read_csv(L9).set_index('test').loc['K1', 'diff']
    assert abs(k1['diff'] - want9) < 1e-6, f'K1 differs from lesson 9 ({k1["diff"]:.6f} vs {want9:.6f})'
    print('K1 reproduces lesson 9 exactly')
display(pd.DataFrame([k1]))

# %% [markdown]
# ## 3. T3: the stack (reloading lesson 7's wide networks, a few minutes)

# %%
t0 = time.time()
SEEDS7 = tuple(S['seeds'][:3])
ddw, panel_w = wide.load_wide(CACHE, DRY_RUN, SYNTH, TRAIN_START, H, dd.sessions)
FP7 = wide.fingerprint(S, epochs, len(panel_w), SEEDS7, wide.checksum(ddw, ddh))
l10.require_checkpoints(f'{LESSON7_OUT}/checkpoints_{FP7}', YEARS, SEEDS7, epochs)
stamps = l10.checkpoint_stamps(f'{LESSON7_OUT}/checkpoints_{FP7}', YEARS, SEEDS7)
R7 = wide.run(ddw, ddh, epochs, YEARS, SEEDS7, H, TRAIN_START, DEVICE, checkpoint=f'{LESSON7_OUT}/checkpoints_{FP7}', verbose=False)
assert stamps == l10.checkpoint_stamps(f'{LESSON7_OUT}/checkpoints_{FP7}', YEARS, SEEDS7), 'lesson 7 networks were fine-tuned again, not reused'
scores['wide (tuned)'] = R7['tuned']
del ddw, panel_w, R7; gc.collect()
reported7 = pd.read_csv(f'{LESSON7_OUT}/ic_summary.csv')
want = reported7[(reported7['signal'] == 'tuned') & (reported7['universe'] == 'top 200')]['mean_ic'].iloc[0]
got = evaluate.summarize(dd, scores, 'wide (tuned)', TEST)['mean_ic']
assert abs(got - want) < 5e-5, f'reloaded lesson 7 tuned IC {got:.5f} differs from reported {want:.5f}'
print(f'lesson 7 reloaded and verified (IC {got:.4f}) in {time.time() - t0:.0f}s')
MODELS = ['hybrid', 'wide (tuned)', 'attention-v2']
zs = [zscore_days(scores[m], dd.exists) for m in MODELS]
with np.errstate(all='ignore'):
    stack = np.nanmean(zs, axis=0)
scores['stack'] = zscore_days(np.where(np.isfinite(np.stack(zs)).all(0), stack, np.nan), dd.exists)
assert (np.isfinite(scores['stack']) == np.isfinite(scores['hybrid']))[TEST].all(), 'the stack and the hybrid cover different stocks'

# %% [markdown]
# ## 4. T1: the final layer re-aimed at 20-day returns
# For each test year and network: the frozen hybrid computes its 42 internal numbers once; only the final layer is
# retrained on the 20-day target (training days purged for a 20-day horizon), stopping on the validation block.

# %%
p20 = panel.copy()                        # add_inputs_and_target writes into the frame it is given
x20 = tensors.add_inputs_and_target(p20, label='fwd_20')
dd20 = tensors.pack_panel(p20, x20)
assert dd20.sessions.equals(dd.sessions) and (dd20.exists == dd.exists).all()
FP1 = hashlib.sha1(json.dumps([l10.HP_T1, os.path.basename(ckpt_h), S['seeds'], YEARS,
                               t9.checksum(np.nan_to_num(dd20.Y), np.nan_to_num(dd.Y))]).encode()
                   + inspect.getsource(l10.fit_horizon_head).encode() + inspect.getsource(attention.encode).encode()).hexdigest()[:8]
TDIR = f'{OUT}/t1_heads_{FP1}'
os.makedirs(TDIR, exist_ok=True)
s20 = np.full((dd.D, dd.nmax), np.nan, 'float32')
t1_log = []
t0 = time.time()
for year in YEARS:
    tr, va, te = train.fold_days(ddh, year, 20, TRAIN_START)
    last = int(te.max()) + 1
    zz = []
    for s in S['seeds']:
        model = wf_h.models[(year, s)]
        path = f'{TDIR}/head_{year}_seed{s}.pt'
        _, prof = attention.encode(model, ddh, DEVICE, days=np.arange(int(tr.min()), last))
        head = torch.nn.Linear(prof.shape[-1], 1)
        if os.path.exists(path):
            saved = torch.load(path, map_location='cpu', weights_only=False)
            head.load_state_dict(saved['state']); step, hist = saved['step'], saved['history']
        else:
            head, step, hist = l10.fit_horizon_head(model.head, prof, dd20.Y, dd20.labelled, tr, va, seed=4000 + s, device=DEVICE)
            torch.save({'state': head.state_dict(), 'step': step, 'history': hist}, path)
        with torch.no_grad():
            raw = head(torch.as_tensor(prof[te])).squeeze(-1).numpy()
        zz.append(zscore_days(raw, dd.exists[te]))
        t1_log.append(dict(test_year=year, seed=s, steps_kept=step, val_ic20_unchanged=hist[0][1], val_ic20_best=max(v for _, v in hist)))
    s20[te] = np.nanmean(zz, axis=0)
    print(f'T1 {year}: steps kept {[r["steps_kept"] for r in t1_log if r["test_year"] == year]} ({time.time() - t0:.0f}s)', flush=True)
t1_log = pd.DataFrame(t1_log)
scores['20-day'] = s20
scores['blend 5+20'] = l10.blend(scores['hybrid'], s20, dd.exists)

# %% [markdown]
# ## 5. T2: neutralise against beta, size and statistical industries

# %%
t0 = time.time()
rets = l10.daily_returns(A2['prices'], A2['sessions'])
E = l10.risk_exposures(dd, rets, dd.pack(panel['tv126'].to_numpy()))
scores['neutralised'] = l10.neutralise(scores['hybrid'], E, dd.exists)
cover = np.isfinite(E).all(-1)[TEST].sum() / dd.exists[TEST].sum()
print(f'exposures for {cover:.1%} of test stock-days ({time.time() - t0:.0f}s)')
assert cover > 0.95, 'too few stocks have exposures: T2 would be mostly the raw hybrid'
def exposure_corr(name):
    """How much of each bet a score carries: mean daily correlation with beta and size (signs are meaningful), mean
    daily absolute correlation with each statistical industry (a component's sign is arbitrary), and the mean daily R²
    of the score on all exposures together."""
    out, r2 = {}, []
    labs = ['beta', 'size'] + [f'PC{i + 2}' for i in range(E.shape[-1] - 2)]
    cs = {lab: [] for lab in labs}
    for d in TEST[::5]:
        m = dd.exists[d] & np.isfinite(scores[name][d]) & np.isfinite(E[d]).all(1)
        if m.sum() <= 20:
            continue
        y, X = scores[name][d, m], E[d, m]
        for k, lab in enumerate(labs):
            cs[lab].append(np.corrcoef(y, X[:, k])[0, 1])
        Xc = np.column_stack([np.ones(m.sum()), (X - X.mean(0)) / (X.std(0) + 1e-12)])
        res = y - Xc @ np.linalg.lstsq(Xc, y, rcond=None)[0]
        r2.append(1 - res.var() / y.var())
    for lab in labs:
        out[lab if lab in ('beta', 'size') else f'|{lab}|'] = np.nanmean(np.abs(cs[lab]) if lab.startswith('PC') else cs[lab])
    out['R² on all'] = np.mean(r2)
    return out
exposure = pd.DataFrame({n: exposure_corr(n) for n in ('hybrid', 'neutralised')}).T
display(exposure)

# %% [markdown]
# ## 6. Trade every signal with the learned band, then the tests

# %%
t0 = time.time()
for name in ('blend 5+20', 'neutralised', 'stack'):
    books[name], choices[name] = learned_band(scores[name])
print(f'traded in {time.time() - t0:.0f}s')
tests = pd.DataFrame([
    dict(test='T1', comparison='blend 5+20 − hybrid (net excess, learned band)', **t9.compare(books['blend 5+20'], books['hybrid'], alpha=ALPHA)),
    dict(test='T2', comparison='neutralised − hybrid (Sharpe, learned band)',
         **{k: v for k, v in l10.sharpe_diff(books['neutralised'], books['hybrid'], alpha=ALPHA).items() if k in ('diff', 'ci_low', 'ci_high', 'days')}),
    dict(test='T3', comparison='stack − hybrid (IC, top 200)', **{k: v for k, v in evaluate.compare(dd, scores, 'stack', 'hybrid', TEST, alpha=ALPHA).items()
                                                                  if k in ('diff', 'ci_low', 'ci_high', 'days')}),
    dict(k1),
])
tests['confirmed'] = tests['ci_low'] > 0
display(tests[['test', 'comparison', 'diff', 'ci_low', 'ci_high', 'days', 'confirmed']])

# %% [markdown]
# ## 7. Descriptions: IC, how alike the signals are, and the portfolios

# %%
NAMES = ['hybrid', '20-day', 'blend 5+20', 'neutralised', 'wide (tuned)', 'attention-v2', 'stack']
ics = pd.DataFrame([evaluate.summarize(dd, scores, n, TEST) for n in NAMES])
ic20 = pd.DataFrame([dict(signal=n, mean_ic_20day=daily_ic(scores[n], dd20.Y, dd20.labelled, dd.sessions, days=TEST).mean()) for n in NAMES])
ics = ics.merge(ic20, on='signal')
display(ics[['signal', 'mean_ic', 'ci_low', 'ci_high', 'mean_ic_20day']])
def rank_corr(a, b):
    return daily_ic(scores[a], np.nan_to_num(scores[b]), dd.exists & ~np.isnan(scores[b]), dd.sessions, days=TEST).mean()
alike = pd.Series({'20-day vs hybrid': rank_corr('20-day', 'hybrid'), 'neutralised vs hybrid': rank_corr('neutralised', 'hybrid'),
                   'wide (tuned) vs hybrid': rank_corr('wide (tuned)', 'hybrid'), 'attention-v2 vs hybrid': rank_corr('attention-v2', 'hybrid'),
                   'wide (tuned) vs attention-v2': rank_corr('wide (tuned)', 'attention-v2')}, name='mean daily rank correlation')
display(alike.to_frame())
summary = pd.DataFrame([dict(portfolio=f'{k} (learned band)', **portfolio.summarize_portfolio(v), names=v['names'].mean(),
                             sharpe_net=l10.sharpe(t9.net_excess(v).dropna().to_numpy())) for k, v in books.items()]
                       + [dict(portfolio='reference (hybrid, 2017–2023)', **portfolio.summarize_portfolio(reference.loc[K1_DAYS]),
                               names=reference['names'].mean(), sharpe_net=l10.sharpe(t9.net_excess(reference.loc[K1_DAYS]).dropna().to_numpy()))])
cols = ['portfolio', 'names', 'turnover', 'excess_gross', 'cost_long_only', 'excess_net', 'excess_net_lo', 'excess_net_hi', 'sharpe_net']
display(summary[cols])
by_year = pd.DataFrame({k: t9.net_excess(v).groupby(v.index.year).mean() * portfolio.ANNUAL for k, v in books.items()})
display(by_year)
rules = pd.concat([c.assign(signal=k) for k, c in choices.items()])[['signal', 'test_year', 'enter', 'keep', 'keep_extra', 'enter_mult']]
display(t1_log.groupby('test_year')[['steps_kept', 'val_ic20_unchanged', 'val_ic20_best']].mean())

# %% [markdown]
# ## 8. Verdict, saving, logging

# %%
fmt = lambda r: f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
lines = [f"{r['test']:3s} {r['comparison']:48s} {fmt(r)}  (99.29%)  {'CONFIRMED' if r['confirmed'] else 'not confirmed'}"
         for _, r in tests.iterrows()]
lines.append('IC: ' + ', '.join(f"{r.signal} {r.mean_ic:+.4f}" for r in ics.itertuples()))
lines.append('net excess a year (learned band, 2017–2023): ' + ', '.join(f"{r.portfolio.replace(' (learned band)', '')} {r.excess_net:+.4f}" for r in summary.itertuples()))
print('\n'.join(lines))
for name, obj in (('tests', tests), ('ic', ics), ('alike', alike.to_frame()), ('portfolios', summary), ('net_by_year', by_year),
                  ('band_choices', rules), ('t1_layers', t1_log), ('exposure', exposure)):
    obj.to_csv(f'{OUT}/{name}.csv', index=name in ('alike', 'net_by_year', 'exposure'))
config = {'lesson': 10, 'intervals': 'T1-T3 99.29%, IC rows 95%', 'commit': COMMIT, 'dry_run': DRY_RUN, 'variant': SYNTH, 'hp_t1': l10.HP_T1, 'risk': l10.RISK, 't1_heads': TDIR}
log_rows = tests[tests['test'] != 'K1'].assign(signal=lambda t: t['test'] + ': ' + t['comparison']).rename(columns={'diff': 'mean_ic'})
log_rows = pd.concat([log_rows[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']],
                      ics[ics['signal'].isin(['20-day', 'blend 5+20', 'neutralised', 'stack'])][['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']]])
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', 10, log_rows, config, note=f'DRY RUN ({SYNTH})' if DRY_RUN else '')
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 10 results ({"dry run, " + SYNTH if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}, device {DEVICE}.\n\n')
    fh.write('T1 and K1: annualised net excess (0.01 = 1% a year). T2: annualised Sharpe ratio of net excess. T3: daily IC.\n\n')
    fh.write('## Verdict\n\n```\n' + '\n'.join(lines) + '\n```\n\n')
    fh.write('## IC (top 200, 2016–2023; last column against 20-day returns)\n\n' + ics[['signal', 'mean_ic', 'ci_low', 'ci_high', 'mean_ic_20day']].round(4).to_markdown(index=False) + '\n\n')
    fh.write('## How alike the signals are\n\n' + alike.round(3).to_markdown() + '\n\n')
    fh.write('## Exposure of the score to each bet (mean daily correlation)\n\n' + exposure.round(3).to_markdown() + '\n\n')
    fh.write('## Portfolios (learned band, 2017–2023, annualised)\n\n' + summary[cols].round(4).to_markdown(index=False) + '\n\n')
    fh.write('## Net excess by year\n\n' + by_year.round(4).to_markdown() + '\n\n')
    fh.write('## Rules chosen each year (from earlier years only)\n\n' + rules.to_markdown(index=False) + '\n\n')
    fh.write('## T1: re-aimed layers\n\n' + t1_log.groupby('test_year')[['steps_kept', 'val_ic20_unchanged', 'val_ic20_best']].mean().round(4).to_markdown() + '\n')
print(f'\nSaved to {OUT}')
