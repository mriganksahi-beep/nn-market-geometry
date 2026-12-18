# %% [markdown]
# # Final step 2: the holdout, opened once
#
# *nn-market-geometry · holdout · top 200 · 2024–2026 (to the last day with a complete five-day outcome)*
#
# Everything below was fixed before this notebook was first run (docs/PLAN.md, 18 December 2026, and
# `final_freeze/frozen_spec.json`). The holdout years were never used for any choice.
#
# **The frozen specification**
# - **Signal:** the stack: the lesson 4c hybrid (5 networks), lesson 7's tuned wide hybrid (3 networks) and lesson 5b's
#   attention-v2, equal weights.
# - **Trading:** the learned no-trade band, with the rule fixed in the freeze.
# - **Retraining:** walk-forward continues: 2024 is predicted by models trained on data before its validation block
#   (the last 126 sessions of 2023), 2025 by models trained through 2024's, 2026 through 2025's, each by exactly the
#   development recipe (epochs chosen on three inner blocks, the same seeds, the same fine-tuning and attention layers).
#
# **The tests**
#
# | | test | level |
# |---|---|---|
# | **F1** | the stack's mean daily IC is above zero | 98.33% (Bonferroni over three) |
# | **F2** | the stack beats ridge-10, the simple 10-factor checklist | 98.33% |
# | **F3** | the learned band beats the reference buffered portfolio after costs | 98.33% |
# | S1 | K2's cost-aware final layer beats the reference portfolio | Holm over the secondaries |
# | S2 | lesson 7's tuned wide hybrid beats the hybrid (IC) | Holm |
# | S3 | the frozen portfolio's net excess over the universe is above zero | Holm |
# | S4 | lesson 3's compression effect (both universes) | Holm |
#
# Lesson 5's two reserved hypotheses (a directed within-industry head and an "own minus industry" input) were never
# built, so testing them would mean building new models on the day the holdout opens; they are recorded as not run.
#
# **Run time:** about 2–3 hours on a T4 GPU. Every network is saved as it finishes: after a disconnect, rerun all cells
# with `RESUME = True` and it continues. **Use a GPU runtime.**

# %%
# ---- settings ----
FINAL_RUN = False                        # set to True to open the holdout (the notebook refuses otherwise)
RESUME = False                           # True only to continue a run that was interrupted
DRY_RUN = False
DRY_VARIANT = 'ohlc'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
NB_VERSION = '2026-12-18a'               # must match nmg.NOTEBOOK_VERSIONS['final_holdout']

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
if nmg.NOTEBOOK_VERSIONS['final_holdout'] != NB_VERSION:
    raise RuntimeError('This copy of the notebook is out of date. Close it and open the latest from GitHub: '
                       'https://colab.research.google.com/github/mriganksahi-beep/nn-market-geometry/blob/main/notebooks/final_holdout.ipynb')
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
sfx = f'_dry_run_{DRY_VARIANT}' if DRY_RUN else ''
FREEZE, OUT = f'{PROJECT_DIR}/final_freeze{sfx}', f'{PROJECT_DIR}/final_holdout{sfx}'
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import time, json, gc, copy
import numpy as np, pandas as pd, torch
from IPython.display import display
from scipy.stats import norm
from nmg import pipeline4, hybrid, train, evaluate, portfolio, wide, attention, attention2, trading9 as t9, final
from nmg.metrics import zscore_days

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
SYNTH = DRY_VARIANT if DRY_RUN else 'basic'
ALPHA_F = 0.05 / 3
H, TRAIN_START, YEARS = final.H, final.TRAIN_START, list(final.HOLDOUT_YEARS)
S = pipeline4.settings(DRY_RUN)
pd.options.display.float_format = '{:.4f}'.format

# ---- the guards: frozen specification present, deliberate opening, logged once ----
if not FINAL_RUN:
    raise RuntimeError('The holdout is sealed. Set FINAL_RUN = True to open it (once).')
with open(f'{FREEZE}/frozen_spec.json') as fh:
    SPEC = json.load(fh)
assert SPEC['dry_run'] == DRY_RUN, 'the frozen specification was written by a dry run' if not DRY_RUN else 'use the dry-run freeze for a dry run'
RULE = SPEC['rule']
SPEC_HASH, CODE_HASH = final.file_hash(f'{FREEZE}/frozen_spec.json'), final.code_hash()
MARKER = f'{OUT}/HOLDOUT_OPENED.txt'
if os.path.exists(MARKER) and not RESUME:
    raise RuntimeError(f'The holdout was already opened ({open(MARKER).read().strip()}). Set RESUME = True only to continue an interrupted run.')
if DEVICE == 'cpu' and not DRY_RUN:
    print('WARNING: no GPU. Retraining every model for three years on CPU takes about a day; switch to a GPU runtime.')
print(f'device {DEVICE} | commit {COMMIT} | frozen rule #{SPEC["rule_index"]}: {RULE}')

# %% [markdown]
# ## 1. The data, through the end of the price history

# %%
t0 = time.time()
torch.set_num_threads(max(1, os.cpu_count() or 1))
END = final.data_end(DRY_RUN, SYNTH)
D = final.build_top200(CACHE, DRY_RUN, SYNTH, END)
dd, panel, ddh, top100 = D['dd'], D['panel'], D['ddh'], D['top100']
HOLD_DAYS = np.flatnonzero(dd.sessions.year.isin(YEARS))
labelled = dd.labelled[HOLD_DAYS].any(1)
print(f'data to {END:%Y-%m-%d}; holdout {len(HOLD_DAYS)} sessions, {labelled.sum()} with five-day outcomes '
      f'({dd.sessions[HOLD_DAYS][labelled][0]:%Y-%m-%d} to {dd.sessions[HOLD_DAYS][labelled][-1]:%Y-%m-%d}); built in {time.time() - t0:.0f}s')
if not DRY_RUN:
    assert END >= pd.Timestamp('2026-11-01'), 'the price data end too early for the planned holdout'
from imvf.research.panel import DEV_END
src_name = f"panel_{'synthetic-' + SYNTH if DRY_RUN else 'nse'}_top200_20110101_{DEV_END:%Y%m%d}_h{H}-20.parquet"
print(final.check_development_unchanged(panel, f'{CACHE}/{src_name}', DEV_END))
FP = final.fingerprint(S, YEARS, final.checksum(dd.X, np.nan_to_num(dd.Y), ddh.bars[:, None, :]), str(END.date()))
CKPT = f'{OUT}/checkpoints_{FP}'
stamp = f'fingerprint {FP}, frozen spec {SPEC_HASH}, code {CODE_HASH}'
if os.path.exists(MARKER):
    first = open(MARKER).read()
    if stamp not in first:
        raise RuntimeError(f'RESUME refused: this run ({stamp}) is not the run first opened ({first.strip()}); code, data or the '
                           'frozen specification changed since.')
    print(f'resuming the run first opened: {first.strip()}')
else:
    with open(MARKER, 'w') as fh:
        fh.write(f'first opened {pd.Timestamp.now():%Y-%m-%d %H:%M} at commit {COMMIT}, frozen rule #{SPEC["rule_index"]} {json.dumps(RULE)}; {stamp}\n')
fwd = dd.pack(panel[f'fwd_{H}'].to_numpy())
tv = dd.pack(panel['tv126'].to_numpy())
cost = portfolio.liquidity_cost(dd, tv)
scores = {}

# %% [markdown]
# ## 2. ridge-10 and the hybrids, retrained for each holdout year

# %%
t0 = time.time()
scores['ridge-10'] = np.full((dd.D, dd.nmax), np.nan, 'float32')
for year in YEARS:
    tr, va, te = train.fold_days(dd, year, H, TRAIN_START)
    beta, _ = train.ridge_fit(dd, tr, va, rel_alphas=train.RIDGE_REL_ALPHAS)
    scores['ridge-10'][te] = dd.X[te] @ beta
make = lambda: hybrid.HybridGRU(n_features=ddh.F)
epochs = {}
for year in YEARS:
    epochs[year], _, _ = train.choose_epochs(make, ddh, year, H, TRAIN_START, S['seeds_choose'], train.HP_LESSON1, DEVICE,
                                             max_epochs=S['max_epochs']['gru'], checkpoint=f'{CKPT}/hybrid')
wf_h = train.walk_forward_fixed(ddh, H, TRAIN_START, S['seeds'], epochs, train.HP_LESSON1, DEVICE, make_model=make,
                                test_years=YEARS, tag='hybrid ', checkpoint=f'{CKPT}/hybrid', ridge=False)
scores['hybrid'] = wf_h.scores['mlp']
print(f'hybrids done (epochs {epochs}) in {time.time() - t0:.0f}s')

# %% [markdown]
# ## 3. Lesson 7's wide hybrid: trained on the whole Nifty 500, fine-tuned on the top 200

# %%
t0 = time.time()
SEEDS7 = tuple(S['seeds'][:3])
ddw, panel_w = final.build_wide(CACHE, DRY_RUN, SYNTH, END, dd.sessions)
R7 = wide.run(ddw, ddh, epochs, YEARS, SEEDS7, H, TRAIN_START, DEVICE, checkpoint=f'{CKPT}/wide', verbose=True)
scores['wide (tuned)'] = R7['tuned']
del ddw, panel_w, R7; gc.collect()
print(f'wide hybrids done in {time.time() - t0:.0f}s')

# %% [markdown]
# ## 4. Lesson 5b's attention-v2, on top of this year's hybrids

# %%
t0 = time.time()
inputs, prices_a, sessions_a = final.attention_inputs(D, ROOT, CACHE, DRY_RUN, SYNTH)
run = attention2.run(ddh, wf_h.models, inputs, YEARS, S['seeds'], H, TRAIN_START, DEVICE, checkpoint=f'{CKPT}/attention', verbose=False)
scores['attention-v2'] = run['attn'][0]
del inputs, run, prices_a; gc.collect()
scores['stack'] = final.stack([scores[m] for m in ('hybrid', 'wide (tuned)', 'attention-v2')], dd.exists)
assert (np.isfinite(scores['stack']) == np.isfinite(scores['hybrid']))[HOLD_DAYS].all()
print(f'attention-v2 and the stack done in {time.time() - t0:.0f}s')

# %% [markdown]
# ## 5. K2 (secondary): the hybrid's final layer retrained on returns after costs, as in lesson 9

# %%
t0 = time.time()
exc, prev = t9.clipped_excess(dd, fwd), t9.previous_slots(dd)
scores['K2'] = np.full((dd.D, dd.nmax), np.nan, 'float32')
for year in YEARS:
    tr, va, te = train.fold_days(ddh, year, H, TRAIN_START)
    last, zs = int(te.max()) + 1, []
    for s in S['seeds']:
        model, path = wf_h.models[(year, s)], f'{CKPT}/k2/head_{year}_seed{s}.pt'
        _, prof = attention.encode(model, ddh, DEVICE, days=np.arange(max(0, int(tr.min()) - t9.HOLD), last))
        head = torch.nn.Linear(prof.shape[-1], 1)
        if os.path.exists(path):
            head.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['state'])
        else:
            book = t9.SmoothBook(prof[:last], dd.exists[:last], exc[:last], cost[:last], prev[:last], device=DEVICE)
            head, step, hist = t9.fit_head(model.head, book, tr, va, seed=3000 + s)
            head = head.cpu()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save({'state': head.state_dict(), 'step': step, 'history': hist}, path + '.tmp')
            os.replace(path + '.tmp', path)                    # atomic: a disconnect never leaves a half-written file
            del book
        with torch.no_grad():
            zs.append(zscore_days(head(torch.as_tensor(prof[te])).squeeze(-1).numpy(), dd.exists[te]))
    scores['K2'][te] = np.nanmean(zs, axis=0)
print(f'K2 done in {time.time() - t0:.0f}s')

# %% [markdown]
# ## 6. Trading

# %%
books = {'frozen band (stack)': t9.rule_portfolios(dd, scores['stack'], fwd, cost, HOLD_DAYS, RULE),
         'reference (stack)': t9.rule_portfolios(dd, scores['stack'], fwd, cost, HOLD_DAYS),
         'reference (hybrid)': t9.rule_portfolios(dd, scores['hybrid'], fwd, cost, HOLD_DAYS),
         'K2 (reference rule)': t9.rule_portfolios(dd, scores['K2'], fwd, cost, HOLD_DAYS),
         'frozen band (hybrid)': t9.rule_portfolios(dd, scores['hybrid'], fwd, cost, HOLD_DAYS, RULE)}

# %% [markdown]
# ## 7. The primary tests

# %%
def ic_test(name, alpha):
    r = evaluate.summarize(dd, scores, name, HOLD_DAYS, alpha=alpha)
    return {'diff': r['mean_ic'], 'ci_low': r['ci_low'], 'ci_high': r['ci_high'], 'days': r['days']}
def ic_diff(a, b, alpha):
    r = evaluate.compare(dd, scores, a, b, HOLD_DAYS, alpha=alpha)
    return {k: r[k] for k in ('diff', 'ci_low', 'ci_high', 'days')}
primary = pd.DataFrame([
    dict(test='F1', question='stack IC above zero', **ic_test('stack', ALPHA_F)),
    dict(test='F2', question='stack − ridge-10 (IC)', **ic_diff('stack', 'ridge-10', ALPHA_F)),
    dict(test='F3', question='frozen band − reference, net excess a year', **t9.compare(books['frozen band (stack)'], books['reference (stack)'], alpha=ALPHA_F)),
])
primary['confirmed'] = primary['ci_low'] > 0
display(primary)

# %% [markdown]
# ## 8. Secondary tests (Holm) and the placebo

# %%
abs_net = t9.net_excess(books['frozen band (stack)']).dropna()
from imvf.research.metrics import block_bootstrap_ci
e, lo, hi = block_bootstrap_ci(abs_net)
secondary = pd.DataFrame([
    dict(test='S1', question='K2 − reference (hybrid), net excess a year', **t9.compare(books['K2 (reference rule)'], books['reference (hybrid)'])),
    dict(test='S2', question='wide (tuned) − hybrid (IC)', **ic_diff('wide (tuned)', 'hybrid', 0.05)),
    dict(test='S3', question='frozen band net excess over the universe, a year', diff=e * portfolio.ANNUAL, ci_low=lo * portfolio.ANNUAL,
         ci_high=hi * portfolio.ANNUAL, days=len(abs_net)),
])
def holm(df, p_override=None):
    """Holm step-down at 5% over the rows; p-values from each 95% interval (normal approximation) unless given."""
    se = (df['ci_high'] - df['ci_low']) / (2 * norm.ppf(0.975))
    p = pd.Series(2 * (1 - norm.cdf(np.abs(df['diff'] / se))), index=df.index)
    for i, v in (p_override or {}).items():
        p.loc[i] = v
    order = np.argsort(p.to_numpy())
    passed, ok = np.zeros(len(df), bool), True
    for rank, i in enumerate(order):
        ok = ok and p.iloc[i] <= 0.05 / (len(df) - rank)
        passed[i] = ok and df['diff'].iloc[i] > 0
    return df.assign(p_value=p, confirmed_holm=passed)
# placebo: the stack's scores shuffled among each day's stocks should have no skill
rng = np.random.default_rng(0)
placebo = scores['stack'].copy()
for d in HOLD_DAYS:
    m = np.isfinite(placebo[d])
    placebo[d, m] = rng.permutation(placebo[d, m])
scores['placebo'] = placebo
placebo_ic = ic_test('placebo', 0.05)
display(pd.DataFrame([dict(check='placebo (shuffled stack) IC', **placebo_ic)]))

# %% [markdown]
# ## 9. Descriptions: every signal, sub-universes, years, portfolios

# %%
NAMES = ['ridge-10', 'hybrid', 'wide (tuned)', 'attention-v2', 'stack', 'K2']
masks = {'top 200': None, 'top 100': top100, 'ranks 101-200': dd.exists & ~top100}
ics = pd.concat([pd.DataFrame([dict(universe=u, **evaluate.summarize(dd, scores, n, HOLD_DAYS, mask=m)) for n in NAMES])
                 for u, m in masks.items()], ignore_index=True)
display(ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES])
years = evaluate.by_year(dd, scores, NAMES, HOLD_DAYS)
display(years)
summary = pd.DataFrame([dict(portfolio=k, **portfolio.summarize_portfolio(v), names=v['names'].mean()) for k, v in books.items()])
cols = ['portfolio', 'names', 'turnover', 'excess_gross', 'cost_long_only', 'excess_net', 'excess_net_lo', 'excess_net_hi', 'excess_net_sharpe_cohort']
display(summary[cols])
net_by_year = pd.DataFrame({k: t9.net_excess(v).groupby(v.index.year).mean() * portfolio.ANNUAL for k, v in books.items()})
display(net_by_year)
risk = pd.DataFrame([dict(portfolio=k, **final.drawdown_stats(v), book_beta=final.book_beta(v)) for k, v in books.items()])
display(risk)

# %% [markdown]
# ## 10. Saving the main results (before the slower lesson 3 test)

# %%
def save(secondary_df, log=True):
    fmt = lambda r: f"{r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
    lines = [f"{r['test']} {r['question']:44s} {fmt(r)}  (98.33%)  {'CONFIRMED' if r['confirmed'] else 'not confirmed'}" for _, r in primary.iterrows()]
    lines += [f"{r['test']} {r['question']:44s} {fmt(r)}  (95%, p {r['p_value']:.3f})  {'confirmed (Holm)' if r['confirmed_holm'] else 'not confirmed'}"
              for _, r in secondary_df.iterrows()]
    lines.append('IC top 200: ' + ', '.join(f"{n} {ics[(ics['universe'] == 'top 200') & (ics['signal'] == n)]['mean_ic'].iloc[0]:+.4f}" for n in NAMES))
    lines.append('net excess a year: ' + ', '.join(f"{r.portfolio} {r.excess_net:+.4f}" for r in summary.itertuples()))
    print('\n'.join(lines))
    for name, obj in (('primary_tests', primary), ('secondary_tests', secondary_df), ('ic_summary', ics), ('ic_by_year', years),
                      ('portfolios', summary), ('net_by_year', net_by_year), ('risk', risk)):
        obj.to_csv(f'{OUT}/{name}.csv', index=name in ('ic_by_year', 'net_by_year'))
    with open(f'{OUT}/RESULTS.md', 'w') as fh:
        fh.write(f'# Holdout results ({"dry run, " + SYNTH if DRY_RUN else "NSE data"}): opened once\n\n')
        fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}, device {DEVICE}. {open(MARKER).read().strip()}.\n\n')
        fh.write(f'Holdout: {labelled.sum()} sessions with five-day outcomes, {dd.sessions[HOLD_DAYS][labelled][0]:%Y-%m-%d} to '
                 f'{dd.sessions[HOLD_DAYS][labelled][-1]:%Y-%m-%d}. Hybrid epochs {epochs}. Frozen rule #{SPEC["rule_index"]}: {json.dumps(RULE)}.\n\n')
        fh.write('## Verdict\n\n```\n' + '\n'.join(lines) + '\n```\n\n')
        fh.write('## Mean IC\n\n' + ics.pivot(index='signal', columns='universe', values='mean_ic').loc[NAMES].round(4).to_markdown() + '\n\n')
        fh.write('## IC by year (top 200)\n\n' + years.round(4).to_markdown() + '\n\n')
        fh.write('## Portfolios (annualised)\n\n' + summary[cols].round(4).to_markdown(index=False) + '\n\n')
        fh.write('## Net excess by year\n\n' + net_by_year.round(4).to_markdown() + '\n\n')
        fh.write('## Risk\n\n' + risk.round(4).to_markdown(index=False) + '\n\n')
        fh.write("Lesson 5's two reserved hypotheses (directed within-industry head; own-minus-industry input) were never built and were not run.\n")
    fh_ = open(f'{OUT}/RESULTS.md', 'a')
    fh_.write(f"\nPlacebo (stack scores shuffled within each day): IC {placebo_ic['diff']:+.4f} [{placebo_ic['ci_low']:+.4f}, {placebo_ic['ci_high']:+.4f}]\n")
    fh_.close()
    if not log or os.path.exists(f'{OUT}/LOGGED.txt'):
        return
    config = {'stage': 'holdout', 'commit': COMMIT, 'dry_run': DRY_RUN, 'rule': RULE, 'checkpoints': CKPT}
    log_rows = pd.concat([primary, secondary_df]).assign(signal=lambda t: 'HOLDOUT ' + t['test'] + ': ' + t['question']).rename(columns={'diff': 'mean_ic'})
    evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', 99, log_rows[['signal', 'mean_ic', 'ci_low', 'ci_high', 'days']], config,
                        note=f'DRY RUN ({SYNTH})' if DRY_RUN else 'HOLDOUT')
    open(f'{OUT}/LOGGED.txt', 'w').write(stamp)                # logged once, never again on a resume
S4_PENDING = dict(test='S4', question='compression effect, both universes (smaller diff shown)', diff=np.nan, ci_low=np.nan, ci_high=np.nan, days=0)
save(holm(pd.concat([secondary, pd.DataFrame([S4_PENDING])], ignore_index=True), p_override={len(secondary): 1.0}), log=False)
print(f'\nSaved to {OUT} (S4 still to run: counted with p = 1 until it does; the Holm family is four tests either way)')

# %% [markdown]
# ## 11. S4: lesson 3's compression effect (registered 10 December 2026)
# In both the top-100 and ranks 101–200 universes: the IC of reversing 1-year dislocation on compressed days minus on
# dispersed days (each universe's own compression measure > 0), 60-day block bootstrap; confirmed only if both are
# positive (combined p-value = the larger of the two). Slow (it rebuilds the geometry of both universes); if it fails,
# the results above stand and S4 is recorded as not run.

# %%
try:
    t0 = time.time()
    from nmg import universe, tensors, geometry, regimes
    del D, ddh, exc, prev; gc.collect()
    prices_m, spells_m, _ = universe.load_market(DRY_RUN, SYNTH)
    res = {}
    for label, kw in (('top 100', dict(top_n=100)), ('ranks 101-200', dict(top_n=100, skip=100))):
        pan = final.load_or_build_panel(CACHE, DRY_RUN, SYNTH, END, **kw)
        ret = geometry.build_returns(prices_m, spells_m, pd.Index(pan['stock_id'].unique()))
        geo = geometry.build_geometry(pan, ret)
        assert (geo['date'].to_numpy() == pan['date'].to_numpy()).all() and (geo['stock_id'].to_numpy() == pan['stock_id'].to_numpy()).all()
        for c in geometry.FEATURES:
            pan[c] = geo[c].to_numpy()
        comp = regimes.compression_series(pan, ret)
        xc = tensors.add_inputs_and_target(pan, label=f'fwd_{H}')
        dd3 = tensors.pack_panel(pan, xc)
        days3 = np.flatnonzero(dd3.sessions.year.isin(YEARS))
        ic3 = evaluate.ic_series(dd3, dd3.pack(-pan['disloc_250'].to_numpy()), days3)
        cz = comp['compression_z'].reindex(ic3.index)
        sel = cz.notna() & ic3.notna()
        dlt, lo3, hi3 = evaluate.block_bootstrap_group_diff(ic3[sel], (cz > 0)[sel])
        res[label] = dict(diff=dlt, ci_low=lo3, ci_high=hi3, days=int(sel.sum()))
        del pan, ret, geo, dd3; gc.collect()
    s4 = pd.DataFrame(res).T
    display(s4)
    se4 = (s4['ci_high'] - s4['ci_low']) / (2 * norm.ppf(0.975))
    p4 = float((2 * (1 - norm.cdf(np.abs(s4['diff'] / se4)))).max())
    s4_row = dict(test='S4', question='compression effect, both universes (smaller diff shown)', diff=float(s4['diff'].min()),
                  ci_low=float(s4.loc[s4['diff'].idxmin(), 'ci_low']), ci_high=float(s4.loc[s4['diff'].idxmin(), 'ci_high']), days=int(s4['days'].min()))
    both = pd.concat([secondary, pd.DataFrame([s4_row])], ignore_index=True)
    sec_all = holm(both, p_override={len(both) - 1: p4})
    # S4 needs both universes positive (its p-value is the larger of the two)
    sec_all.loc[sec_all['test'] == 'S4', 'confirmed_holm'] &= bool((s4['diff'] > 0).all())
    s4.to_csv(f'{OUT}/s4_compression.csv')
    save(sec_all)
    print(f'S4 done in {time.time() - t0:.0f}s')
except Exception as err:
    print(f'S4 not run: {type(err).__name__}: {err}. The results above stand (S4 counted with p = 1).')
    save(holm(pd.concat([secondary, pd.DataFrame([S4_PENDING])], ignore_index=True), p_override={len(secondary): 1.0}))
    with open(f'{OUT}/RESULTS.md', 'a') as fh:
        fh.write(f'\nS4 (lesson 3 compression) not run: {type(err).__name__}: {err}\n')
