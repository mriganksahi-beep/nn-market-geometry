# %% [markdown]
# # Live paper trading: the weekly run
#
# *nn-market-geometry · run once a week, on Saturday or Sunday (or on Monday before the 3:30 pm close)*
#
# This notebook keeps every idea of the project trading on paper. Each run it:
#
# 1. **updates the data**: downloads the new NSE daily files and rebuilds adjusted prices (the data layer's own scripts);
# 2. **makes sure this year's models exist**: on the first run of a year it trains them by exactly the research's recipe
#    (about an hour on a T4 GPU); on every other run it reloads them (CPU is fine);
# 3. **records this week's decisions** for every book, at the close of the week's last session, and never edits past ones;
# 4. **recomputes the results** from the decision log and the prices, and writes the tracker page (`live/README.md`);
# 5. **publishes** the tracker and the log to GitHub, if a token is set (see below).
#
# **Run time:** about 30–45 minutes on CPU; about an hour more on the first run of each year (use a GPU runtime then).
#
# **Publishing to GitHub (one-time setup).** On github.com: Settings → Developer settings → Fine-grained personal access
# tokens → Generate a token with access to *only* the `nn-market-geometry` repository and *Contents: Read and write*.
# In Colab: the key icon (Secrets) in the left bar → Add a secret named `GITHUB_TOKEN` with the token as its value, and
# allow this notebook to read it. Without it, everything still runs and is saved to Drive; only the push is skipped.

# %%
# ---- settings ----
DRY_RUN = False
DRY_VARIANT = 'ohlc'
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
PUBLISH = True                           # push live/ to GitHub (needs the GITHUB_TOKEN secret)
NB_VERSION = '2026-12-22a'               # must match nmg.NOTEBOOK_VERSIONS['live_weekly']
TRAIN_ON_CPU = False                     # the yearly training takes hours on CPU: allowed only if set to True
ALLOW_MODEL_CHANGE = False               # True only to accept new models mid-year (recorded in runs.csv)
TODAY = None                             # None = today; a date string only for testing
SIM_END = None                           # dry run only: pretend the data end on this date
RECORD_FROM = '2026-11-27'               # first run only: the record starts at the first week after the holdout's data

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
IMVF = f'{os.path.dirname(ROOT)}/india-ml-vs-factors'
for p in (f'{ROOT}/src', f'{IMVF}/src'):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ['IMVF_DATA_ROOT'] = DATA
import nmg
if nmg.NOTEBOOK_VERSIONS['live_weekly'] != NB_VERSION:
    raise RuntimeError('This copy of the notebook is out of date. Close it and open the latest from GitHub: '
                       'https://colab.research.google.com/github/mriganksahi-beep/nn-market-geometry/blob/main/notebooks/live_weekly.ipynb')

import time, glob, shutil
import numpy as np, pandas as pd, torch
from IPython.display import display, Markdown
from nmg import pipeline4, portfolio, universe, final, live, livemodels

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
SYNTH = DRY_VARIANT if DRY_RUN else 'basic'
TODAY = pd.Timestamp(TODAY) if TODAY else pd.Timestamp.now(tz='Asia/Kolkata').tz_localize(None).normalize()
PROJECT_DIR = f'{ROOT}/results' if DRY_RUN else f'{DATA}/nn-market-geometry'
LIVE = f'{PROJECT_DIR}/live{"_dry_run" if DRY_RUN else ""}'           # the log's home (Drive): the source of truth
CACHE = f'{LIVE}/cache'
PAGE = f'{ROOT}/live' if not DRY_RUN else f'{LIVE}/page'               # the published copy (the repository)
os.makedirs(f'{LIVE}/data', exist_ok=True); os.makedirs(CACHE, exist_ok=True)
print(f'today {TODAY:%Y-%m-%d} | device {DEVICE} | commit {COMMIT} | dry run {DRY_RUN}')

# %% [markdown]
# ## 1. Update the data (new NSE daily files, corporate actions, adjusted prices)

# %%
t0 = time.time()
if not DRY_RUN:
    env = dict(os.environ, IMVF_DATA_ROOT=DATA, PYTHONPATH=f'{IMVF}/src')
    def step(name, args):
        r = subprocess.run([sys.executable] + args, cwd=IMVF, env=env, capture_output=True, text=True)
        tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
        print(f'{name}: {"ok" if r.returncode == 0 else "FAILED"}  ' + ' | '.join(tail))
        if r.returncode != 0:
            raise RuntimeError(f'{name} failed; nothing was recorded this week. Rerun later (NSE sometimes publishes late).')
    log_path = f'{DATA}/raw/bhavcopy/fetch_log.csv'
    flog = pd.read_csv(log_path, dtype=str)
    recent = pd.to_datetime(flog['date']) >= TODAY - pd.Timedelta(days=10)
    flog[~(recent & (flog['status'] == 'missing'))].to_csv(log_path, index=False)    # retry recent "no file" days: NSE publishes late
    last_ok = pd.to_datetime(flog.loc[flog['status'] == 'ok', 'date']).max()
    fetch_start = min(last_ok - pd.Timedelta(days=7), TODAY - pd.Timedelta(days=21))
    out = subprocess.run([sys.executable, 'scripts/fetch_bhavcopy.py', '--start', f'{fetch_start:%Y-%m-%d}', '--end', f'{TODAY:%Y-%m-%d}'],
                         cwd=IMVF, env=env, capture_output=True, text=True)
    print('download NSE daily files: ' + (out.stdout.strip().splitlines() or ['(no output)'])[-1])
    import re
    m_err = re.search(r'errors=(\d+)', out.stdout.strip().splitlines()[-1] if out.stdout.strip() else '')
    if out.returncode != 0 or (m_err and int(m_err.group(1)) > 0):
        raise RuntimeError('some NSE daily files failed to download; nothing was recorded this week. Rerun later.')
    step('download corporate actions', ['scripts/fetch_pr_archive.py'])
    step('cache the new files', ['scripts/cache_raw.py'])
    step('rebuild adjusted prices', ['scripts/build_prices.py'])
    flog = pd.read_csv(log_path, dtype=str)
    flog['date'] = pd.to_datetime(flog['date'])
    no_file = flog[(flog['status'] == 'missing') & (flog['date'] >= TODAY - pd.Timedelta(days=21)) & (flog['date'].dt.dayofweek < 5)]
    HOLIDAYS = ', '.join(f'{d:%a %d %b}' for d in no_file['date'])
    if HOLIDAYS:
        print(f'weekdays with no NSE file in the last three weeks (treated as exchange holidays): {HOLIDAYS}')
    # Nifty 500 membership is carried forward from the last checked list; it needs a manual refresh after each review
    ev = pd.read_csv(f'{IMVF}/data/reference/nifty500_events.csv')
    last_event = pd.to_datetime(ev['effective_date'], errors='coerce').max()
    MEMBERSHIP_AS_OF = f'{last_event:%d %B %Y}'
    reviews = [pd.Timestamp(f'{y}-{m}-28') for y in (TODAY.year - 1, TODAY.year) for m in (3, 9)]
    missed = [r for r in reviews if last_event < r <= TODAY]
    if missed:
        print(f'NOTE: the Nifty 500 was reviewed around {missed[-1]:%B %Y} but the membership file ends {last_event:%d %b %Y}. '
              'The universe is carried forward; refresh the membership in the data layer when convenient.')
else:
    HOLIDAYS, MEMBERSHIP_AS_OF = '', None
END = final.data_end(DRY_RUN, SYNTH)
if SIM_END:
    END = min(END, pd.Timestamp(SIM_END))
print(f'data to {END:%Y-%m-%d} ({time.time() - t0:.0f}s)')

# %% [markdown]
# ## 2. Build this week's inputs

# %%
t0 = time.time()
for f in glob.glob(f'{CACHE}/final_panel_*') + glob.glob(f'{CACHE}/panel_*_wide*') + glob.glob(f'{CACHE}/global_yahoo.parquet'):
    if f'{END:%Y%m%d}' not in os.path.basename(f):                     # last week's inputs; the overseas data are re-downloaded
        os.remove(f)
D = final.build_top200(CACHE, DRY_RUN, SYNTH, END)
dd, panel = D['dd'], D['panel']
fwd = dd.pack(panel[f'fwd_{final.H}'].to_numpy())
cost = portfolio.liquidity_cost(dd, dd.pack(panel['tv126'].to_numpy()))
if DRY_RUN:
    symbols = {}
else:
    sym = universe.load_prices(columns=['date', 'stock_id', 'symbol'])[0].sort_values('date').groupby('stock_id')['symbol'].last()
    symbols = sym.to_dict()
print(f'{dd.D} sessions, {int(dd.exists[-1].sum())} stocks on {dd.sessions[-1]:%Y-%m-%d} ({time.time() - t0:.0f}s)')

# %% [markdown]
# ## 3. The log so far, and the weeks to decide

# %%
def read(name, repo_copy=True, **kw):
    p = f'{LIVE}/data/{name}'
    if not os.path.exists(p) and repo_copy and os.path.exists(f'{ROOT}/live/data/{name}') and not DRY_RUN:
        shutil.copy(f'{ROOT}/live/data/{name}', p)                     # first run on a new Drive: start from the published log
    return pd.read_csv(p, **kw) if os.path.exists(p) else None
decisions = read('decisions.csv')
runs = read('runs.csv', dtype=str)
decisions = decisions if decisions is not None else pd.DataFrame(columns=live.DECISION_COLS)
if runs is not None and len(runs):
    assert live.ledger_hash(decisions) == runs['ledger_hash'].iloc[-1], 'the decision log differs from the one the last run left: stop and check'
week_ends = live.week_end_sessions(dd.sessions, TODAY)
if runs is not None and len(runs):
    START = pd.Timestamp(runs['start'].iloc[0])
else:
    START = min([d for d in week_ends if d >= pd.Timestamp(RECORD_FROM)], default=week_ends[-1]) if RECORD_FROM else week_ends[-1]
decided = {(b, pd.Timestamp(d)) for b, d in decisions[['book', 'signal_date']].drop_duplicates().itertuples(index=False)}
pending = [d for d in week_ends if d >= START and any((b['name'], d) not in decided for b in live.BOOKS)]
print(f'live since {START:%Y-%m-%d}; weeks to decide: {[d.date().isoformat() for d in pending] or "none"}')

# %% [markdown]
# ## 4. This year's models and the scores (trains only on the first run of a year)

# %%
t0 = time.time()
S = pipeline4.settings(DRY_RUN)
MODELS_HASH = livemodels.models_hash(S)
scores = {}
for year in sorted({d.year for d in pending}):
    # the models of a year are fixed once that year has decisions: a code change mid-year is refused unless allowed
    if runs is not None and 'models_hash' in runs and len(decisions):
        decided_years = {pd.Timestamp(d).year for d in decisions['signal_date']}
        before = runs['models_hash'].dropna()
        if year in decided_years and len(before) and before.iloc[-1] != MODELS_HASH and not ALLOW_MODEL_CHANGE:
            raise RuntimeError(f'the models code changed ({before.iloc[-1]} -> {MODELS_HASH}) in {year}, which already has decisions. '
                               'Set ALLOW_MODEL_CHANGE = True only if this is intended; the change is recorded in runs.csv.')
    trained = glob.glob(f'{LIVE}/models_{year}_{MODELS_HASH}/wide/tuned/tuned_{year}_seed*.pt')
    if DEVICE == 'cpu' and not DRY_RUN and not trained and not TRAIN_ON_CPU:
        raise RuntimeError(f'the {year} models are not trained yet: switch to a GPU runtime (about an hour), '
                           'or set TRAIN_ON_CPU = True (several hours; resumable).')
    sc = livemodels.year_scores(D, year, S, DEVICE, LIVE, ROOT, CACHE, DRY_RUN, SYNTH, END, fwd, cost)
    for k, v in sc.items():
        scores[k] = np.where(np.isfinite(v), v, scores.get(k, np.full_like(v, np.nan)))
print(f'scores ready ({time.time() - t0:.0f}s)')

# %% [markdown]
# ## 5. Record this week's decisions (append-only)

# %%
rows = live.new_decisions(live.BOOKS, decisions, pd.DatetimeIndex(pending), dd, scores, cost, symbols, START, recorded_on=TODAY) if pending else []
decisions = live.append_decisions(decisions, rows)
print(f'{len(rows)} new positions recorded across {len({(r["book"], r["signal_date"]) for r in rows})} book-weeks')

# %% [markdown]
# ## 6. Results, recomputed from the log and the prices

# %%
need = sorted(set(decisions['stock_id']) | {s for d in pd.to_datetime(decisions['signal_date'].unique())
                                              for s in dd.ids[dd.sessions.get_loc(d)][dd.exists[dd.sessions.get_loc(d)]]})
px = universe.load_market(DRY_RUN, SYNTH, stock_ids=need)[0]
close = px[px['date'] <= END].pivot_table(index='date', columns='stock_id', values='adj_close')
uni = {d: list(dd.ids[dd.sessions.get_loc(d)][dd.exists[dd.sessions.get_loc(d)]]) for d in pd.to_datetime(decisions['signal_date'].unique())}
perf = live.performance(decisions, close, uni, close.index)
summ = live.summary(perf, live.BOOKS)
display(summ.drop(columns=['title']))

# %% [markdown]
# ## 7. Save the log, write the tracker, publish

# %%
decisions.to_csv(f'{LIVE}/data/decisions.csv', index=False)
saved = pd.read_csv(f'{LIVE}/data/decisions.csv')                       # the fingerprint is taken from what was saved
assert live.ledger_hash(saved) == live.ledger_hash(decisions), 'the saved log does not match the log in memory'
run_row = pd.DataFrame([dict(run_time=f'{pd.Timestamp.now():%Y-%m-%d %H:%M}', today=TODAY.date(), data_end=END.date(), commit=COMMIT,
                             start=START.date(), weeks_added=len({r['signal_date'] for r in rows}), ledger_hash=live.ledger_hash(saved),
                             models_hash=MODELS_HASH, model_change_allowed=ALLOW_MODEL_CHANGE, membership_as_of=MEMBERSHIP_AS_OF,
                             assumed_holidays=HOLIDAYS)])
runs = pd.concat([runs, run_row], ignore_index=True) if runs is not None else run_row
for name, obj in (('performance.csv', perf), ('runs.csv', runs)):
    obj.to_csv(f'{LIVE}/data/{name}', index=False)
os.makedirs(f'{PAGE}/data', exist_ok=True)
for name in ('decisions.csv', 'performance.csv', 'runs.csv'):
    shutil.copy(f'{LIVE}/data/{name}', f'{PAGE}/data/{name}')
note = f'{len({r["signal_date"] for r in rows})} new week(s) recorded this run.' if rows else 'No new week to record this run.'
live.write_tracker(PAGE, live.BOOKS, perf, summ, decisions, END, note, membership_as_of=MEMBERSHIP_AS_OF)
display(Markdown(open(f'{PAGE}/README.md').read()))

pushed = False
if PUBLISH and not DRY_RUN and IN_COLAB:
    try:
        from google.colab import userdata
        token = userdata.get('GITHUB_TOKEN')
    except Exception:
        token = None
    if not token:
        print('No GITHUB_TOKEN secret: the log and tracker are saved on Drive; add the secret to publish them (see the top of the notebook).')
    else:
        g = lambda *a: subprocess.run(['git', '-C', ROOT, *a], capture_output=True, text=True)
        g('config', 'user.name', 'live paper trader'); g('config', 'user.email', 'live@nn-market-geometry')
        g('add', 'live')
        c = g('commit', '-m', f'Live paper trading: data to {END:%Y-%m-%d}')
        if c.returncode != 0 and 'nothing to commit' not in c.stdout + c.stderr:
            raise RuntimeError('git commit failed: ' + (c.stdout + c.stderr)[-300:])
        url = f'https://x-access-token:{token}@github.com/mriganksahi-beep/nn-market-geometry.git'
        for attempt in (1, 2):
            subprocess.run(['git', '-C', ROOT, 'pull', '--rebase', '-q', url, 'main'], capture_output=True, text=True)
            r = subprocess.run(['git', '-C', ROOT, 'push', url, 'HEAD:main'], capture_output=True, text=True)
            if r.returncode == 0:
                pushed = True
                break
        if not pushed:
            raise RuntimeError('PUBLISH FAILED (the log is safe on Drive; rerun this cell): ' + r.stderr.replace(token, '***')[-300:])
        print('published to GitHub')
print(f'done: log has {decisions["signal_date"].nunique()} weeks; published {pushed}')
