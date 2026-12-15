# %% [markdown]
# # Lesson 5b: Smarter relations — overseas markets, business groups, and stable co-movement
#
# *nn-market-geometry · lesson 5b · top 200 · test years 2016–2023*
#
# Lesson 5 found that other stocks add at most a sliver (+0.002 IC, not established), and that only the industry
# head did any work. Three things it suggested — each from economics or new data, not from patterns we found:
#
# - **Overseas markets (new information).** India closes before Europe and America. News that moves US technology,
#   global metals or crude reaches Indian IT, metal and oil stocks with a delay. A new head lets every stock listen to
#   28 overseas series and learn which ones it follows, and whether it moves with them or against them.
# - **Business groups (new relation, India-specific).** Tata, Adani, Bajaj, Mahindra, Murugappa ... group companies share
#   owners, funding and news. A new head links same-group stocks (`reference/business_groups.csv`).
# - **Stable co-movement.** Lesson 5's co-movement links used 59 days of returns; a correlation from 59 days is mostly
#   noise. Here they use 250 days, the window that recovered industries in lesson 3.
#
# Everything else is lesson 5's layer, on the same frozen lesson 4c hybrids, against a twin that hears only itself.
#
# **Timing, conservatively.** Each Indian day uses only overseas closes dated strictly before it, and the trade enters at
# the next day's close. So this tests whether overseas moves keep spreading into Indian prices over the following week.
#
# **Run time.** About 45–75 minutes on a T4 GPU. The first run downloads the overseas data from Yahoo Finance (a minute)
# and caches it on Drive.

# %% [markdown]
# ## Written down before running (`docs/PLAN.md`, 14 December 2026)
#
# - **R1b** attention-v2 − twin-v2: the value of all outside information. Counts only if it also holds among stocks
#   with an industry label, and among stock-days outside any listed business group (both lists are built from today's
#   knowledge, so membership leans towards survivors).
# - **R2b** attention-v2 − hybrid.
#
# 97.5% intervals (Bonferroni over two). Secondary: v2 − lesson 5's attention; IC lost when each head is silenced; which
# overseas series each industry listens to; years, sub-universes, regimes, portfolios.
#
# **Recorded for the final holdout only** (suggested by lesson 5's own findings, so these years cannot test them): a
# within-industry head in which stocks listen only to more liquid peers; an explicit "own move minus industry move" input.
#
# **Synthetic checks.** Overseas series carrying news that Indian stocks absorb over the next week: v2 beat its twin by
# +0.041 (± 0.023), with 79% of its overseas attention on the news series (chance 57%). Nothing to absorb: −0.002 (± 0.012).
#
# **My prior.** R1b modest; the overseas head is the most likely source of any gain.

# %%
# ---- settings ----
DRY_RUN = False                          # the dry run needs lesson 4/4c/5 synthetic models, which exist only where they were trained
DRY_VARIANT = 'ohlc'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
NB_VERSION = '2026-12-14a'               # must match nmg.NOTEBOOK_VERSIONS['lesson5b']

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
import nmg, nmg.metrics
if nmg.NOTEBOOK_VERSIONS['lesson5b'] != NB_VERSION:
    raise RuntimeError('This copy of the notebook is out of date. Close it and open the latest from GitHub: '
                       'https://colab.research.google.com/github/mriganksahi-beep/nn-market-geometry/blob/main/notebooks/lesson5b_smarter_relations.ipynb')
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
sfx = f'_dry_run_{DRY_VARIANT}' if DRY_RUN else ''
LESSON4_OUT, LESSON4C_OUT, LESSON5_OUT, OUT = (f'{PROJECT_DIR}/lesson4{sfx}', f'{PROJECT_DIR}/lesson4c{sfx}',
                                               f'{PROJECT_DIR}/lesson5{sfx}', f'{PROJECT_DIR}/lesson5b{sfx}')
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import time, json, hashlib, inspect, copy, gc
import numpy as np, pandas as pd, torch
from IPython.display import display
from nmg import pipeline4, attention, attention2, globalpeers, trading, portfolio, evaluate, universe, train
from nmg.metrics import zscore_days

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
SYNTH = DRY_VARIANT if DRY_RUN else 'basic'
ALPHA = 0.05 / 2
H, TRAIN_START = pipeline4.H, pipeline4.TRAIN_START
pd.options.display.float_format = '{:.4f}'.format
if DEVICE == 'cpu' and not DRY_RUN:
    print('No GPU: Runtime → Change runtime type → T4 GPU is much faster.')
print(f'device {DEVICE} | dry run {DRY_RUN} | commit {COMMIT or "none"}')

# %% [markdown]
# ## 1. Reload lessons 4–5, and build the new inputs

# %%
t0 = time.time()
torch.set_num_threads(max(1, os.cpu_count() or 1))
L = pipeline4.load(CACHE, DRY_RUN, SYNTH, LESSON4_OUT, DEVICE)
dd, panel, TEST, top100, S = L['dd'], L['panel'], L['test'], L['top100'], L['settings']
scores = dict(L['scores'])
scores['combo'] = trading.combine(dd, scores['ridge-10'], scores['gru-seq'])
ddh, wf_h, _, ckpt_h = pipeline4.load_hybrids(L, LESSON4C_OUT, DEVICE)
scores['hybrid'] = wf_h.scores['mlp']
industry = universe.load_industries() if not DRY_RUN else pd.Series('Synthetic', index=panel['stock_id'].unique())
ind_codes, ind_names = pd.factorize(industry.dropna())
codes = pd.Series(ind_codes, index=industry.dropna().index)
industry_code = dd.pack(panel['stock_id'].map(codes).fillna(-1).to_numpy(), fill=-1).astype(int)
labelled_ind = (industry_code >= 0) & dd.exists
R_ALL = attention.relative_returns(ddh)
groups = pd.read_csv(f'{ROOT}/reference/business_groups.csv')
group_code = attention2.group_codes(panel, dd, groups)
print(f'reloaded in {time.time() - t0:.0f}s; {(group_code[TEST] >= 0).sum() / dd.exists[TEST].sum():.0%} of test stock-days '
      f'belong to a listed business group')

# lesson 5's attention, reloaded (for the v2 − v1 comparison)
CKPT5 = f'{LESSON5_OUT}/checkpoints_{pipeline4.lesson5_fingerprint(DRY_RUN, ckpt_h, industry_code)}'
run5 = attention.run(ddh, wf_h.models, industry_code, S['test_years'], S['seeds'], H, TRAIN_START, DEVICE, checkpoint=CKPT5, verbose=False)
scores['attention (lesson 5)'] = run5['attn'][0]
del run5
print(f'lesson 5 layers reloaded from {CKPT5} ({time.time() - t0:.0f}s)')

# %%
t0 = time.time()
stocks = panel['stock_id'].unique()
prices = universe.load_market(DRY_RUN, SYNTH, stock_ids=stocks)[0]
sessions = pd.DatetimeIndex(sorted(prices['date'].unique()))
sessions = sessions[sessions >= pd.Timestamp('2009-06-01')]
rel = globalpeers.relative_wide(prices, panel, sessions)
del prices
raw = globalpeers.synthetic(sessions) if DRY_RUN else globalpeers.fetch(f'{CACHE}/global_yahoo.parquet')
print(f'overseas series: {raw.shape[1]}, {raw.index.min():%Y-%m-%d} to {raw.index.max():%Y-%m-%d}')
m1, gval_s = globalpeers.moves(raw, sessions)
inputs = dict(industry_code=industry_code, group_code=group_code,
              comove=globalpeers.comovement(rel, dd, panel),
              gresp=globalpeers.to_slots(globalpeers.response(rel, m1), rel, dd),
              gval=gval_s[rel.index.get_indexer(dd.sessions)], r=R_ALL)
assert (rel.index.get_indexer(dd.sessions) >= 0).all() and np.isfinite(inputs['gval']).all()
gc.collect()
print(f'inputs built ({time.time() - t0:.0f}s)')

# %% [markdown]
# ## 2. Train the v2 relational layers (attention and twin), one per frozen hybrid

# %%
FP = hashlib.sha1(json.dumps([H, TRAIN_START, attention.HP_RELATIONAL, list(S['test_years']), list(S['seeds']), ckpt_h]).encode()
                  + inspect.getsource(attention2).encode() + inspect.getsource(globalpeers).encode() + inspect.getsource(train).encode()
                  + inspect.getsource(attention).encode() + inspect.getsource(nmg.metrics).encode()
                  + industry_code.tobytes() + group_code.tobytes() + inputs['gresp'].tobytes() + inputs['comove'].tobytes()
                  + pd.util.hash_pandas_object(raw.fillna(0)).values.tobytes()).hexdigest()[:8]
CKPT = f'{OUT}/checkpoints_{FP}'
t0 = time.time()
run = attention2.run(ddh, wf_h.models, inputs, S['test_years'], S['seeds'], H, TRAIN_START, DEVICE, checkpoint=CKPT)
print(f'v2 layers done ({time.time() - t0:.0f}s)')
scores['attention-v2'], scores['twin-v2'] = run['attn'][0], run['twin'][0]
NAMES = ['hybrid', 'attention (lesson 5)', 'twin-v2', 'attention-v2']

# %% [markdown]
# ## 3. The primary tests

# %%
primary = pd.DataFrame([dict(test=q, **evaluate.compare(dd, scores, 'attention-v2', b, TEST, alpha=ALPHA))
                        for q, b in (('R1b', 'twin-v2'), ('R2b', 'hybrid'))])
primary['confirmed'] = primary['ci_low'] > 0
# Survivorship checks (registered): industry labels and the business-group list are both built from today's knowledge.
# R1b counts only if it also holds among industry-labelled stocks, and among stock-days outside any listed group.
checks = {'R1b | industry-labelled stocks': labelled_ind, 'R1b | outside any listed group': dd.exists & (group_code < 0)}
check_rows = pd.DataFrame([dict(test=k, **evaluate.compare(dd, scores, 'attention-v2', 'twin-v2', TEST, mask=m, alpha=ALPHA))
                           for k, m in checks.items()])
check_rows['confirmed'] = check_rows['ci_low'] > 0
primary.loc[primary['test'] == 'R1b', 'confirmed'] &= bool(check_rows['confirmed'].all())
primary = pd.concat([primary, check_rows], ignore_index=True)
display(primary)
masks = {'top 200': None, 'top 100': top100, 'ranks 101-200': dd.exists & ~top100}
ics = pd.concat([pd.DataFrame([dict(universe=u, **evaluate.summarize(dd, scores, n, TEST, mask=m)) for n in NAMES])
                 for u, m in masks.items()], ignore_index=True)
display(ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES])
secondary = pd.DataFrame([evaluate.compare(dd, scores, 'attention-v2', 'attention (lesson 5)', TEST)]
                         + [dict(universe=u, **evaluate.compare(dd, scores, 'attention-v2', 'twin-v2', TEST, mask=m)) for u, m in masks.items() if m is not None])
display(secondary)
years = evaluate.by_year(dd, scores, NAMES, TEST)
display(years)

# %% [markdown]
# ## 4. What the new layer uses (descriptive; findings only if R1b holds)
#
# **a. IC lost when each head is silenced** (every fifth test day, all 40 layers).

# %%
models_v2 = run['attn'][1]
nv = ddh.F + 1
blocks = {name: slice(h * nv, (h + 1) * nv) for h, name in enumerate(attention2.STOCK_HEADS)}
blocks['global'] = slice((len(attention2.STOCK_HEADS) + 1) * nv, None)
SAMPLE = TEST[::5]
variants = [None] + list(blocks)
sampled = {v: np.full((dd.D, dd.nmax), np.nan, 'float32') for v in variants}
ga_rows = []
for year in S['test_years']:
    te = np.intersect1d(SAMPLE, np.flatnonzero(dd.sessions.year == year))
    outs = {v: [] for v in variants}
    for seed in S['seeds']:
        base, prof = attention.encode(wf_h.models[(year, seed)], ddh, DEVICE, days=te)
        rd = attention2.RelData2(ddh, base, prof, **inputs)
        x = rd.torch(DEVICE)[0][torch.as_tensor(te, device=DEVICE)]
        for v in variants:
            m = copy.deepcopy(models_v2[(year, seed)]).eval()
            with torch.no_grad():
                if v is not None:
                    m.head.weight[:, blocks[v]] = 0
                if v is None and seed == 0:
                    s, (_, ga) = m(x, return_attention=True)
                    sign = torch.sign(x['gresp'])
                    for i, d in enumerate(te):
                        ex = dd.exists[d]
                        ga_rows.append(pd.DataFrame((ga[i] * sign[i]).cpu().numpy()[ex], columns=list(raw.columns))
                                       .assign(industry=industry_code[d][ex]))
                else:
                    s = m(x)
            outs[v].append(zscore_days(s.cpu().numpy(), dd.exists[te]))
        del rd, x
    for v in variants:
        sampled[v][te] = np.nanmean(outs[v], axis=0)
full = evaluate.ic_series(dd, sampled[None], SAMPLE).mean()
silenced = pd.Series({f'silence {v}': full - evaluate.ic_series(dd, sampled[v], SAMPLE).mean() for v in blocks}, name='IC lost')
print(f'attention-v2 IC on the sampled days: {full:+.4f}'); display(silenced.to_frame())

# %% [markdown]
# **b. Which overseas series each industry listens to** (signed: + follows, − moves against), and **how much the
# global report moves the score** (its three output weights: last 1, 5 and 20 sessions).

# %%
ga_all = pd.concat(ga_rows)
by_ind = ga_all.groupby('industry').mean()
listen = pd.DataFrame({(ind_names[c] if c >= 0 else 'no label'):
                       pd.Series({f'{k} ({globalpeers.SERIES.get(k, k)})': row[k] for k in row.abs().sort_values(ascending=False).index[:3]})
                       for c, row in by_ind.iterrows()}).T
listen = listen.apply(lambda r: ', '.join(f'{k} {v:+.2f}' for k, v in r.dropna().items()), axis=1).rename('top 3 overseas series (signed weight)')
display(listen.to_frame())
gw = np.mean([m.head.weight.detach().cpu().numpy()[0, blocks['global']] for m in models_v2.values()], axis=0)
print('global report weights (last 1 / 5 / 20 sessions):', np.round(gw, 3))

# %% [markdown]
# ## 5. Regimes and portfolios

# %%
logc = ddh.bars[:, 0][ddh.index]
day_ret = np.where(dd.exists & ddh.valid, logc[..., -1] - logc[..., -2], np.nan)
vol20 = pd.Series(np.nanmean(day_ret, 1), index=dd.sessions).rolling(20).std()
regime = pd.qcut(vol20.iloc[TEST], 3, labels=['calm', 'middle', 'stressed'])
gain = evaluate.ic_series(dd, scores['attention-v2'], TEST) - evaluate.ic_series(dd, scores['twin-v2'], TEST)
by_regime = gain.groupby(regime.reindex(gain.index), observed=True).agg(['mean', 'count'])
print('attention-v2 − twin-v2 IC by market regime:'); display(by_regime)
fwd = dd.pack(panel[f'fwd_{H}'].to_numpy())
cost = portfolio.liquidity_cost(dd, dd.pack(panel['tv126'].to_numpy()))
rows = []
for u, m in (('top 200', None), ('top 100', top100)):
    for n in NAMES:
        for buf in (False, True):
            r = portfolio.summarize_portfolio(trading.buffered_portfolios(dd, scores[n], fwd, cost, TEST, mask=m, buffer=buf))
            rows.append(dict(universe=u, model=n, buffer=buf, **r))
trades = pd.DataFrame(rows)
cols = ['universe', 'model', 'buffer', 'turnover', 'excess_gross', 'excess_net', 'excess_net_lo', 'excess_net_hi',
        'spread_gross', 'spread_net', 'spread_net_lo', 'spread_net_hi']
display(trades[cols].round(4))

# %% [markdown]
# ## 6. Verdict, saving, logging

# %%
fmt = lambda r: f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
lines = [f"{r['test']:4s} {r['comparison']:28s} {fmt(r)}  (97.5%)  {'CONFIRMED' if r['confirmed'] else 'not confirmed'}"
         for _, r in primary.iterrows()]
lines.append("R1b is CONFIRMED only if its interval and both survivorship checks are above zero (see 'confirmed' above)")
top = ics[ics['universe'] == 'top 200'].set_index('signal')['mean_ic']
lines.append('IC top 200: ' + ', '.join(f'{n} {top[n]:+.4f}' for n in NAMES))
print('\n'.join(lines))
for name, obj in (('primary_tests', primary), ('ic_summary', ics), ('secondary', secondary), ('ic_by_year', years),
                  ('portfolios', trades), ('silenced_heads', silenced), ('global_listening', listen)):
    obj.to_csv(f'{OUT}/{name}.csv', index=name in ('ic_by_year', 'silenced_heads', 'global_listening'))
config = {'lesson': '5b', 'commit': COMMIT, 'dry_run': DRY_RUN, 'variant': SYNTH, 'checkpoints': CKPT,
          'global_data': f'{raw.index.min():%Y-%m-%d}..{raw.index.max():%Y-%m-%d}'}
log_rows = pd.concat([ics.assign(signal=ics['signal'] + ' | ' + ics['universe'])[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']],
                      primary.rename(columns={'comparison': 'signal', 'diff': 'mean_ic'})[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']]])
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', '5b', log_rows, config, note=f'DRY RUN ({SYNTH})' if DRY_RUN else '')
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 5b results ({"dry run, " + SYNTH if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}, device {DEVICE}. Overseas data {config["global_data"]}.\n\n')
    fh.write('## Verdict\n\n```\n' + '\n'.join(lines) + '\n```\n\n')
    fh.write('## Mean IC\n\n' + ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES].round(4).to_markdown() + '\n\n')
    fh.write('## Secondary (95%)\n\n' + secondary.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## By year (top 200)\n\n' + years.round(4).to_markdown() + '\n\n')
    fh.write(f'## IC lost when a head is silenced (IC on sampled days {full:+.4f})\n\n' + silenced.round(4).to_markdown() + '\n\n')
    fh.write('## Which overseas series each industry listens to\n\n' + listen.to_frame().to_markdown() + '\n\n')
    fh.write(f'Global report weights (last 1 / 5 / 20 sessions): {np.round(gw, 3).tolist()}\n\n')
    fh.write('## By market regime\n\n' + by_regime.round(4).to_markdown() + '\n\n')
    fh.write('## Portfolios (annualised)\n\n' + trades[cols].round(4).to_markdown(index=False) + '\n')
print(f'\nSaved to {OUT}')
