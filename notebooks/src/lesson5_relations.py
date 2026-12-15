# %% [markdown]
# # Lesson 5: Relations — does knowing what other stocks are doing help rank this one?
#
# *nn-market-geometry · lesson 5 · top 200 · test years 2016–2023*
#
# Every model so far scored each stock on its own information. Markets are not like that: news reaches some stocks
# first and spreads to related ones; a fall means something different when the whole sector fell with it. Lesson 3
# hand-built peer features and found nothing. Here the model learns whom to listen to.
#
# **How it works** (design and the dry runs that shaped it: `docs/PLAN.md`, 14 December 2026):
#
# 1. **Start from the best model.** Each test year's five lesson 4c hybrids are frozen. Each gives every stock a score
#    and a 42-number profile. A small new layer learns only a *correction* to that score.
# 2. **Three ways two stocks can be linked**, each its own attention head:
#    - *co-movement*: their recent daily returns correlate (the cosine on lesson 3's sphere);
#    - *lead-lag*: the other stock's returns on earlier days correlate with mine today — it has been moving first;
#    - *industry*: same NSE industry.
#    Each head keeps every stock's 15 strongest links, re-weighted by a learned match of their profiles (the industry
#    head starts with all same-industry peers, which are tied until the profile match separates them).
# 3. **Peers report their checklists.** Each head passes on the weighted average of its 15 peers' ten features and
#    last-week return. The layer learns how much each report should move the stock's score.
#
# **The twin** is the same layer in which every head can only hear the stock itself: same size, same inputs, no
# information from other stocks. **R1, attention minus twin, is the question of the lesson.**
#
# **Run time.** About 30–60 minutes on a T4 GPU: the hybrids and lesson 4 models are reloaded, only the small layers
# train (80 of them: 8 years × 5 hybrids × attention and twin). Checkpointed: rerun all cells after a disconnect.

# %% [markdown]
# ## Written down before running
#
# - **R1** attention − twin: the value of other stocks' information, with everything else held equal.
# - **R2** attention − hybrid (lesson 4c): does it beat our best model?
#
# 97.5% intervals (Bonferroni over two); confirmed only if the interval is above zero. **Survivorship check:** industry
# labels are today's, so whether a stock has one is future information; R1 counts only if it also holds among labelled
# stocks alone (within them the label is constant and cannot help). Secondary, no verdicts: top 100 and
# ranks 101–200, year by year, portfolios after costs, and the reading of what the attention learned.
#
# **Synthetic checks** (run before this notebook): on a market where news reaches each sector's three most liquid
# stocks first, attention beat its twin by +0.046 (± 0.032); with nothing spreading, +0.001 (± 0.008).
#
# **My prior.** R1: modest odds. R2: lower.

# %%
# ---- settings ----
DRY_RUN = False                          # the dry run needs lesson 4/4c synthetic models, which exist only where they were trained
DRY_VARIANT = 'ohlc'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
NB_VERSION = '2026-12-14a'               # must match nmg.NOTEBOOK_VERSIONS['lesson5']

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
if nmg.NOTEBOOK_VERSIONS['lesson5'] != NB_VERSION:
    raise RuntimeError('This copy of the notebook is out of date. Close it and open the latest from GitHub: '
                       'https://colab.research.google.com/github/mriganksahi-beep/nn-market-geometry/blob/main/notebooks/lesson5_relations.ipynb')
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
sfx = f'_dry_run_{DRY_VARIANT}' if DRY_RUN else ''
LESSON4_OUT, LESSON4C_OUT, OUT = (f'{PROJECT_DIR}/lesson4{sfx}', f'{PROJECT_DIR}/lesson4c{sfx}', f'{PROJECT_DIR}/lesson5{sfx}')
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import time, json, hashlib, inspect, copy
import numpy as np, pandas as pd, torch
from IPython.display import display
from nmg import pipeline4, attention, trading, portfolio, evaluate, universe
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
# ## 1. Reload lessons 4, 4b and 4c
# A few minutes. If this runs for an hour, saved models were not found and are retraining: stop and check.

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
codes = pd.Series(pd.factorize(industry.dropna())[0], index=industry.dropna().index)
industry_code = dd.pack(panel['stock_id'].map(codes).fillna(-1).to_numpy(), fill=-1).astype(int)
labelled_ind = (industry_code >= 0) & dd.exists
R_ALL = attention.relative_returns(ddh)                 # each stock's last 59 daily returns relative to the universe
print(f'reloaded in {time.time() - t0:.0f}s; hybrids from {ckpt_h}; '
      f'{labelled_ind[TEST].sum() / dd.exists[TEST].sum():.0%} of test stock-days have an industry label')

# %% [markdown]
# ## 2. Train the relational layers (attention and twin), one per frozen hybrid

# %%
from nmg import train
FP = hashlib.sha1(json.dumps([H, TRAIN_START, attention.HP_RELATIONAL, list(S['test_years']), list(S['seeds']), ckpt_h]).encode()
                  + inspect.getsource(attention).encode() + inspect.getsource(train).encode()
                  + industry_code.tobytes()).hexdigest()[:8]
CKPT = f'{OUT}/checkpoints_{FP}'
t0 = time.time()
run = attention.run(ddh, wf_h.models, industry_code, S['test_years'], S['seeds'], H, TRAIN_START, DEVICE, checkpoint=CKPT)
print(f'relational layers done ({time.time() - t0:.0f}s)')
scores['attention'], scores['twin'] = run['attn'][0], run['twin'][0]
NAMES = ['ridge-10', 'gru-seq', 'combo', 'hybrid', 'twin', 'attention']

# %% [markdown]
# ## 3. The primary tests

# %%
primary = pd.DataFrame([dict(test=q, **evaluate.compare(dd, scores, 'attention', b, TEST, alpha=ALPHA))
                        for q, b in (('R1', 'twin'), ('R2', 'hybrid'))])
primary['confirmed'] = primary['ci_low'] > 0
display(primary)
masks = {'top 200': None, 'top 100': top100, 'ranks 101-200': dd.exists & ~top100}
ics = pd.concat([pd.DataFrame([dict(universe=u, **evaluate.summarize(dd, scores, n, TEST, mask=m)) for n in NAMES])
                 for u, m in masks.items()], ignore_index=True)
display(ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES])
sub = pd.DataFrame([dict(universe=u, **evaluate.compare(dd, scores, 'attention', 'twin', TEST, mask=m)) for u, m in masks.items() if m is not None])
display(sub)
# Survivorship check (registered): industry labels are today's, so "has a label" is future information. Within stocks
# that have a label it is constant and cannot help ranking, so R1 must also hold there.
r1_labelled = evaluate.compare(dd, scores, 'attention', 'twin', TEST, mask=labelled_ind, alpha=ALPHA)
lab_gap = {n: np.mean([np.nanmean(zscore_days(scores[n][d:d + 1], dd.exists[d:d + 1])[0][labelled_ind[d]])
                          - np.nanmean(zscore_days(scores[n][d:d + 1], dd.exists[d:d + 1])[0][dd.exists[d] & ~labelled_ind[d]])
                          for d in TEST if (dd.exists[d] & ~labelled_ind[d]).any()] or [np.nan]) for n in ('twin', 'attention')}
print(f"R1 among labelled stocks only: {r1_labelled['diff']:+.4f} [{r1_labelled['ci_low']:+.4f}, {r1_labelled['ci_high']:+.4f}] (97.5%)")
if np.isnan(lab_gap['twin']):
    print('every stock has an industry label: no labelled/unlabelled gap to check')
else:
    print(f"mean score of labelled minus unlabelled stocks: twin {lab_gap['twin']:+.3f}, attention {lab_gap['attention']:+.3f} (should be similar)")
years = evaluate.by_year(dd, scores, NAMES, TEST)
display(years)

# %% [markdown]
# ## 4. What the attention learned (descriptive; a finding only if R1 holds)
#
# **a. How strongly each channel is used** (learned scale; it started at 4 for all three) and **what each head's peers'
# reports move the score by** (output weights, averaged over the 40 layers; the "own" row is the stock's own values).

# %%
attn_models = run['attn'][1]
scale = pd.DataFrame([m.log_scale.detach().exp().cpu().numpy()[:2] for m in attn_models.values()], columns=attention.CHANNELS[:2])
print('learned channel scale (started at 4; the industry scale is not learnable: its links are equal within a row):')
display(scale.agg(['mean', 'min', 'max']))
value_names = [c.replace('r_', '') for c in dd.x_cols] + ['last 5 days']
W = np.mean([m.head.weight.detach().cpu().numpy().reshape(len(attention.CHANNELS) + 1, -1) for m in attn_models.values()], axis=0)
weights = pd.DataFrame(W, index=[f'{c} peers' for c in attention.CHANNELS] + ['own'], columns=value_names)
display(weights.round(3))

# %% [markdown]
# **b. IC lost when each head is silenced** (its report ignored), every fifth test day, all 40 layers.

# %%
SAMPLE = TEST[::5]
nv = len(value_names)
variants = [None] + list(range(len(attention.CHANNELS)))          # None = full model; h = silence head h
sampled = {v: np.full((dd.D, dd.nmax), np.nan, 'float32') for v in variants}
for year in S['test_years']:
    te = np.intersect1d(SAMPLE, np.flatnonzero(dd.sessions.year == year))
    outs = {v: [] for v in variants}
    for seed in S['seeds']:
        base, prof = attention.encode(wf_h.models[(year, seed)], ddh, DEVICE, days=te)
        rd = attention.RelData(ddh, base, prof, industry_code, r=R_ALL)
        x = rd.torch(DEVICE)[0][torch.as_tensor(te, device=DEVICE)]
        for v in variants:
            m = copy.deepcopy(attn_models[(year, seed)]).eval()
            with torch.no_grad():
                if v is not None:
                    m.head.weight[:, v * nv:(v + 1) * nv] = 0
                outs[v].append(zscore_days(m(x).cpu().numpy(), dd.exists[te]))
        del rd, x
    for v in variants:
        sampled[v][te] = np.nanmean(outs[v], axis=0)
full = evaluate.ic_series(dd, sampled[None], SAMPLE).mean()
silenced = pd.Series({f'silence {c}': full - evaluate.ic_series(dd, sampled[h], SAMPLE).mean()
                      for h, c in enumerate(attention.CHANNELS)}, name='IC lost')
print(f'attention IC on the sampled days: {full:+.4f}'); display(silenced.to_frame())

# %% [markdown]
# **c. Whom the heads listen to**: weight on same-industry stocks against chance (labelled stocks only); whether ranks
# 101–200 listen to the top 100 more than chance, and the reverse; how many stocks each head effectively listens to;
# and all of this on calm against stressed days (terciles of the universe's trailing 20-day volatility).

# %%
logc = ddh.bars[:, 0][ddh.index]
day_ret = np.where(dd.exists & ddh.valid, logc[..., -1] - logc[..., -2], np.nan)
mkt = pd.Series(np.nanmean(day_ret, 1), index=dd.sessions)
vol20 = mkt.rolling(20).std()
regime = pd.qcut(vol20.iloc[TEST], 3, labels=['calm', 'middle', 'stressed'])
rows = []
DESC = TEST[::10]
for year in S['test_years']:
    te = np.intersect1d(DESC, np.flatnonzero(dd.sessions.year == year))
    base, prof = attention.encode(wf_h.models[(year, 0)], ddh, DEVICE, days=te)
    rd = attention.RelData(ddh, base, prof, industry_code, r=R_ALL)
    m = attn_models[(year, 0)].eval()
    with torch.no_grad():
        _, A = m(rd.torch(DEVICE)[0][torch.as_tensor(te, device=DEVICE)], return_attention=True)
    A = [a.cpu().numpy() for a in A]
    for i, d in enumerate(te):
        ex, lab, t1 = dd.exists[d], labelled_ind[d], top100[d]
        same = (industry_code[d][:, None] == industry_code[d][None, :]) & lab[:, None] & lab[None, :]
        np.fill_diagonal(same, False)
        n_lab = lab.sum()
        for h, c in enumerate(attention.CHANNELS):
            a = A[h][i].copy()
            np.fill_diagonal(a, 0)                                       # self-hearing stocks (no peers) are left out
            hears = ex & (a.sum(1) > 0)
            row = dict(date=dd.sessions[d], regime=regime.get(dd.sessions[d]), channel=c,
                       eff_peers=np.mean(1 / (a[hears] ** 2).sum(1)) if hears.any() else np.nan)
            if c != 'industry' and n_lab > 1:
                row['same_industry'] = (a * same)[lab & hears].sum(1).mean()
                row['same_industry_chance'] = (same.sum(1)[lab & hears] / (ex.sum() - 1)).mean()
            small, big = ex & ~t1, ex & t1
            row['small_to_top100'] = a[small & hears][:, big].sum(1).mean() if (small & hears).any() else np.nan
            row['top100_to_small'] = a[big & hears][:, small].sum(1).mean() if (big & hears).any() else np.nan
            row['chance_small_to_top100'] = big.sum() / max(ex.sum() - 1, 1)
            row['chance_top100_to_small'] = small.sum() / max(ex.sum() - 1, 1)
            rows.append(row)
    del rd
desc = pd.DataFrame(rows)
display(desc.groupby('channel')[['eff_peers', 'same_industry', 'same_industry_chance', 'small_to_top100', 'chance_small_to_top100', 'top100_to_small', 'chance_top100_to_small']].mean().round(3))
display(desc.groupby(['channel', 'regime'], observed=True)[['eff_peers', 'same_industry', 'small_to_top100']].mean().round(3))
gain = (evaluate.ic_series(dd, scores['attention'], TEST) - evaluate.ic_series(dd, scores['twin'], TEST))
by_regime = gain.groupby(regime.reindex(gain.index)).agg(['mean', 'count'])
print('attention − twin IC by market regime:'); display(by_regime)

# %% [markdown]
# ## 5. As portfolios, after costs (weekly deciles and the lesson 4b buffer)

# %%
fwd = dd.pack(panel[f'fwd_{H}'].to_numpy())
cost = portfolio.liquidity_cost(dd, dd.pack(panel['tv126'].to_numpy()))
rows = []
for u, m in (('top 200', None), ('top 100', top100)):
    for n in ('combo', 'hybrid', 'twin', 'attention'):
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
lines = [f"{r['test']:3s} {r['comparison']:22s} {fmt(r)}  (97.5%)  {'CONFIRMED' if r['confirmed'] else 'not confirmed'}"
         for _, r in primary.iterrows()]
r1_ok = primary.set_index('test').loc['R1', 'confirmed'] and r1_labelled['ci_low'] > 0
lines.append(f"R1 among labelled stocks only {r1_labelled['diff']:+.4f} [{r1_labelled['ci_low']:+.4f}, {r1_labelled['ci_high']:+.4f}]; "
             f"R1 {'CONFIRMED (survives the survivorship check)' if r1_ok else 'not confirmed after the survivorship check'}")
top = ics[ics['universe'] == 'top 200'].set_index('signal')['mean_ic']
lines.append('IC top 200: ' + ', '.join(f'{n} {top[n]:+.4f}' for n in NAMES))
print('\n'.join(lines))
for name, obj in (('primary_tests', primary), ('ic_summary', ics), ('ic_by_year', years), ('portfolios', trades),
                  ('channel_weights', weights), ('silenced_heads', silenced), ('attention_description', desc)):
    obj.to_csv(f'{OUT}/{name}.csv', index=name in ('ic_by_year', 'channel_weights', 'silenced_heads'))
config = {'lesson': 5, 'commit': COMMIT, 'dry_run': DRY_RUN, 'variant': SYNTH, 'checkpoints': CKPT, 'hybrids': ckpt_h}
log_rows = pd.concat([ics.assign(signal=ics['signal'] + ' | ' + ics['universe'])[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']],
                      primary.rename(columns={'comparison': 'signal', 'diff': 'mean_ic'})[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']]])
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', 5, log_rows, config, note=f'DRY RUN ({SYNTH})' if DRY_RUN else '')
summary_desc = desc.groupby('channel')[['eff_peers', 'same_industry', 'same_industry_chance', 'small_to_top100', 'chance_small_to_top100', 'top100_to_small', 'chance_top100_to_small']].mean()
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 5 results ({"dry run, " + SYNTH if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}, device {DEVICE}.\n\n')
    fh.write('## Verdict\n\n```\n' + '\n'.join(lines) + '\n```\n\n')
    fh.write('## Mean IC\n\n' + ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES].round(4).to_markdown() + '\n\n')
    fh.write('## Attention − twin by universe (95%)\n\n' + sub.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## By year (top 200)\n\n' + years.round(4).to_markdown() + '\n\n')
    fh.write('## Learned channel scales (started at 4)\n\n' + scale.agg(['mean', 'min', 'max']).round(3).to_markdown() + '\n\n')
    fh.write('## What the peers\' reports move the score by\n\n' + weights.round(3).to_markdown() + '\n\n')
    fh.write(f'## IC lost when a head is silenced (IC on sampled days {full:+.4f})\n\n' + silenced.round(4).to_markdown() + '\n\n')
    fh.write('## Whom the heads listen to\n\n' + summary_desc.round(3).to_markdown() + '\n\n')
    fh.write('## By market regime\n\n' + desc.groupby(['channel', 'regime'], observed=True)[['eff_peers', 'same_industry', 'small_to_top100']].mean().round(3).to_markdown()
             + '\n\nAttention − twin IC by regime:\n\n' + by_regime.round(4).to_markdown() + '\n\n')
    fh.write('## Portfolios (annualised)\n\n' + trades[cols].round(4).to_markdown(index=False) + '\n')
print(f'\nSaved to {OUT}')
