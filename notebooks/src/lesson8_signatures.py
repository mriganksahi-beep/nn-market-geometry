# %% [markdown]
# # Lesson 8: Path signatures, a transparent chart reader
#
# *nn-market-geometry · lesson 8 · top 200 · test years 2016–2023*
#
# Since lesson 4 the GRU has read each stock's last 60 days of prices and volume and matched our 10-factor checklist,
# but it can't tell us *what* it sees. This lesson borrows a tool from pure mathematics (rough path theory) to read
# the same 60-day chart in a way we can interpret.
#
# **The signature of a path.** Picture the chart as a path drawn through four dimensions at once: time, price, volume
# and the day's trading range. Its signature is a list of numbers that summarise the path, level by level:
#
# | level | what the terms measure | example |
# |---|---|---|
# | 1 | how far each line moved | price: the 60-day return |
# | 2 | *when* and *in what order* things moved | (time, price): did the price move late or early in the window? (volume, price): did price move after volume rose? |
# | 3 | the same ideas one level deeper | (time, time, price): how concentrated the move was in the last few days |
#
# The remarkable property (universality): a weighted sum of signature terms can approximate *any* reasonable function
# of the path. So a plain ridge regression on the 81 non-constant terms (77 distinct rankings) is, in principle, as flexible a chart reader as
# the GRU, and its weights read in words.
#
# **What this lesson can and can't do.** It uses exactly the information the GRU already uses, and lessons 1–7 say that
# better processing of the same information rarely adds predictive power. So the odds of a gain are low; the main value
# is explaining what the chart reader sees.
#
# **Run time:** about 15 minutes on CPU (no networks are trained; lesson 4 and 4c's are reloaded).

# %% [markdown]
# ## Written down before running (pre-registration; full text in `docs/PLAN.md`, 15 December 2026)
#
# - **S2 (primary)** blend − hybrid, where blend combines the lesson 4c hybrid (5 networks) with sig-ridge as
#   day-standardised scores, sig-ridge's weight chosen each test year from {0, 0.25, 0.5} on that year's validation
#   block. One of the week's four primary tests: **98.75% interval** (Bonferroni over four), confirmed only if above zero.
# - Secondary, no verdicts: sig-ridge's IC against the GRU and ridge-10; how alike their rankings are; the largest
#   ridge weights translated into words.
#
# **My prior.** Low odds for S2.

# %%
# ---- settings ----
DRY_RUN = False                          # the dry run needs lesson 4's and 4c's synthetic models, which only exist where they were trained
DRY_VARIANT = 'ohlc'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
NB_VERSION = '2026-12-15a'               # must match nmg.NOTEBOOK_VERSIONS['lesson8']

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
if nmg.NOTEBOOK_VERSIONS['lesson8'] != NB_VERSION:
    raise RuntimeError('This copy of the notebook is out of date. Close it and open the latest from GitHub: '
                       'https://colab.research.google.com/github/mriganksahi-beep/nn-market-geometry/blob/main/notebooks/lesson8_signatures.ipynb')
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
LESSON4_OUT = f'{PROJECT_DIR}/lesson4_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson4'
LESSON4C_OUT = f'{PROJECT_DIR}/lesson4c_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson4c'
OUT = f'{PROJECT_DIR}/lesson8_dry_run_{DRY_VARIANT}' if DRY_RUN else f'{PROJECT_DIR}/lesson8'
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import time
import numpy as np, pandas as pd, torch
from IPython.display import display
from nmg import pipeline4, signature, train, evaluate
from nmg.metrics import daily_ic, zscore_days

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
SYNTH = DRY_VARIANT if DRY_RUN else 'basic'
ALPHA = 0.05 / 4                         # Bonferroni over the week's four primary tests
WEIGHTS = (0.0, 0.25, 0.5)               # candidate sig-ridge weights in the blend
H, TRAIN_START = pipeline4.H, pipeline4.TRAIN_START
pd.options.display.float_format = '{:.4f}'.format
print(f'device {DEVICE} | dry run {DRY_RUN} | commit {COMMIT or "none"}')

# %% [markdown]
# ## 1. Reload lesson 4's checklist and GRU, and lesson 4c's hybrids
# A few minutes. Nothing here retrains; if this cell runs for an hour, an earlier lesson's checkpoints were not found.

# %%
t0 = time.time()
torch.set_num_threads(max(1, os.cpu_count() or 1))
L = pipeline4.load(CACHE, DRY_RUN, SYNTH, LESSON4_OUT, DEVICE)
dd, panel, TEST, top100, S = L['dd'], L['panel'], L['test'], L['top100'], L['settings']
ddh, wf_h, epochs, ckpt_h = pipeline4.load_hybrids(L, LESSON4C_OUT, DEVICE)
scores = {'ridge-10': L['scores']['ridge-10'], 'gru-seq': L['scores']['gru-seq'], 'hybrid': wf_h.scores['mlp']}
print(f'reloaded in {time.time() - t0:.0f}s')

# %% [markdown]
# ## 2. Every stock-day's chart as a signature
# 81 terms per stock-day (84 up to level 3, minus three that are the same for every path), each ranked across the
# day's stocks like every other input in these lessons.

# %%
t0 = time.time()
ddsig = signature.day_data(dd, L['ddseq'])
print(f'{ddsig.F} signature terms for {int((L["ddseq"].exists & L["ddseq"].valid).sum()):,} stock-days ({time.time() - t0:.0f}s)')

# %% [markdown]
# ## 3. sig-ridge, walk-forward, and the blend weight chosen on each validation block
# Each test year: ridge on the signature terms, fitted on the training days with its penalty chosen on the validation
# block (lesson 4's rule). On the same validation block, the hybrid networks for that year score the stocks (their
# weights never saw it, though lesson 4c used it as one of three blocks to choose their number of epochs), and the blend
# weight is the candidate with the higher validation IC (ties go to the smaller weight). The two small optimisms (the
# hybrid's epochs and sig-ridge's penalty were both chosen on this block) pull in opposite directions; neither uses the test year.

# %%
scores['sig-ridge'] = np.full((dd.D, dd.nmax), np.nan, 'float32')
scores['blend'] = np.full((dd.D, dd.nmax), np.nan, 'float32')
betas, picks = {}, []
for year in S['test_years']:
    tr, va, te = train.fold_days(ddsig, year, H, TRAIN_START)
    beta, alpha = train.ridge_fit(ddsig, tr, va, rel_alphas=train.RIDGE_REL_ALPHAS)
    betas[year] = beta
    scores['sig-ridge'][te] = ddsig.X[te] @ beta
    sig_va = zscore_days(ddsig.X[va] @ beta, dd.exists[va])
    hyb_va = np.nanmean([zscore_days(train.predict(wf_h.models[(year, s)], ddh, va, DEVICE), dd.exists[va])
                         for s in S['seeds']], axis=0)
    hyb_va = zscore_days(hyb_va, dd.exists[va])
    val_ic = {w: train.mean_ic(dd, va, np.nan_to_num((1 - w) * hyb_va + w * sig_va)) for w in WEIGHTS}
    w = max(WEIGHTS, key=lambda k: (round(val_ic[k], 10), -k))
    picks.append(dict(test_year=year, ridge_penalty=alpha, weight=w, **{f'val_ic_w{k}': v for k, v in val_ic.items()}))
    z_h = zscore_days(scores['hybrid'][te], dd.exists[te])
    z_s = zscore_days(scores['sig-ridge'][te], dd.exists[te])
    scores['blend'][te] = (1 - w) * z_h + w * z_s
picks = pd.DataFrame(picks)
display(picks)

# %% [markdown]
# ## 4. The primary test

# %%
primary = pd.DataFrame([dict(test='S2', **evaluate.compare(dd, scores, 'blend', 'hybrid', TEST, alpha=ALPHA))])
primary['confirmed'] = primary['ci_low'] > 0
display(primary)
NAMES = ['ridge-10', 'gru-seq', 'sig-ridge', 'hybrid', 'blend']
masks = {'top 200': None, 'top 100': top100, 'ranks 101-200': dd.exists & ~top100}
ics = pd.concat([pd.DataFrame([dict(universe=u, **evaluate.summarize(dd, scores, n, TEST, mask=m)) for n in NAMES])
                 for u, m in masks.items()], ignore_index=True)
display(ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES])

# %% [markdown]
# ## 5. Secondary: how sig-ridge compares with the other chart and checklist readers

# %%
secondary = pd.DataFrame([dict(universe='top 200', **evaluate.compare(dd, scores, a, b, TEST))
                          for a, b in (('sig-ridge', 'gru-seq'), ('sig-ridge', 'ridge-10'))])
display(secondary)
years = evaluate.by_year(dd, scores, NAMES, TEST)
display(years)
def rank_corr(a, b):
    return daily_ic(scores[a], np.nan_to_num(scores[b]), dd.exists & ~np.isnan(scores[b]), dd.sessions, days=TEST).mean()
alike = pd.Series({f'sig-ridge vs {b}': rank_corr('sig-ridge', b) for b in ('gru-seq', 'ridge-10', 'hybrid')}
                  | {'gru-seq vs ridge-10': rank_corr('gru-seq', 'ridge-10')}, name='mean daily rank correlation')
display(alike.to_frame())

# %% [markdown]
# ## 6. What the chart reader looks at, in words
# Two views. **On its own**: each term's own IC (how well that single number ranks next week's returns), with the
# number of test years in which its sign agreed; this is the reliable reading. **Inside the ridge**: its weight. The terms
# are strongly correlated with one another, so ridge weights can split or offset between near-duplicates (two similar
# terms with large opposite weights); read them as a group, not one by one.

# %%
B = pd.DataFrame(betas, index=ddsig.x_cols).T
yr = dd.sessions[TEST].year
term_ic = {}
for f, n in enumerate(ddsig.x_cols):
    ic = daily_ic(ddsig.X[:, :, f], dd.Y, dd.labelled, dd.sessions, days=TEST)
    by = ic.groupby(np.asarray(yr)).mean()
    term_ic[n] = dict(own_ic=ic.mean(), same_sign_years=int((np.sign(by) == np.sign(ic.mean())).sum()))
weights = pd.DataFrame(term_ic).T.assign(ridge_weight=B.mean(), level=[len(n.split(',')) for n in ddsig.x_cols],
                                         reading=[signature.describe(n) for n in ddsig.x_cols])
# terms that rank stocks identically (e.g. Δp and (Δp)^3) are one row: names joined with '≡', ridge weights summed
groups = signature.identical_groups(ddsig.X, ddsig.x_cols, TEST[::10])
rows = []
for g in groups:
    names_g = [ddsig.x_cols[i] for i in g]
    first = weights.loc[names_g[0]]
    rows.append(dict(term=' ≡ '.join(names_g), own_ic=first['own_ic'], same_sign_years=first['same_sign_years'],
                     ridge_weight=weights.loc[names_g, 'ridge_weight'].sum(), level=first['level'], reading=first['reading']))
weights = pd.DataFrame(rows).set_index('term')
print(f'{len(ddsig.x_cols)} terms, {len(weights)} distinct rankings')
weights = weights.reindex(weights['own_ic'].abs().sort_values(ascending=False).index)
display(weights.head(15))
level_share = weights.groupby('level')['ridge_weight'].apply(lambda w: np.abs(w).sum()) / weights['ridge_weight'].abs().sum()
display(level_share.rename('share of total |ridge weight|').to_frame())

# %% [markdown]
# ## 7. Verdict, saving, logging

# %%
fmt = lambda r: f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
lines = [f"{r['test']:3s} {r['comparison']:16s} {fmt(r)}  (98.75%)  {'CONFIRMED' if r['confirmed'] else 'not confirmed'}"
         for _, r in primary.iterrows()]
top = ics[ics['universe'] == 'top 200'].set_index('signal')['mean_ic']
lines.append('IC top 200: ' + ', '.join(f'{n} {top[n]:+.4f}' for n in NAMES))
lines.append('blend weights by year: ' + ', '.join(f"{int(r.test_year)} {r.weight:g}" for r in picks.itertuples()))
print('\n'.join(lines))
for name, obj in (('primary_tests', primary), ('ic_summary', ics), ('secondary', secondary), ('ic_by_year', years),
                  ('blend_weights', picks), ('signature_weights', weights)):
    obj.to_csv(f'{OUT}/{name}.csv', index=name in ('ic_by_year', 'signature_weights'))
config = {'lesson': 8, 'commit': COMMIT, 'dry_run': DRY_RUN, 'variant': SYNTH, 'weights': list(WEIGHTS)}
new = ics[ics['signal'].isin(['sig-ridge', 'blend'])]      # the reloaded signals are already in the log
log_rows = pd.concat([new.assign(signal=new['signal'] + ' | ' + new['universe'])[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']],
                      primary.rename(columns={'comparison': 'signal', 'diff': 'mean_ic'})[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']]])
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', 8, log_rows, config, note=f'DRY RUN ({SYNTH})' if DRY_RUN else '')
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 8 results ({"dry run, " + SYNTH if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}, device {DEVICE}.\n\n')
    fh.write('## Verdict\n\n```\n' + '\n'.join(lines) + '\n```\n\n')
    fh.write('## Mean IC\n\n' + ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES].round(4).to_markdown() + '\n\n')
    fh.write('## Secondary (95%)\n\n' + secondary.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## By year (top 200)\n\n' + years.round(4).to_markdown() + '\n\n')
    fh.write('## How alike the rankings are\n\n' + alike.round(3).to_markdown() + '\n\n')
    fh.write('## Blend weights (chosen on validation blocks)\n\n' + picks.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## The 15 terms with the largest own IC (and their ridge weights)\n\n' + weights.head(15).round(4).to_markdown() + '\n\n')
    fh.write('## Share of total ridge weight by level\n\n' + level_share.round(3).to_markdown() + '\n')
print(f'\nSaved to {OUT}')
