# %% [markdown]
# # Lesson 3: Stocks as points on a sphere
#
# *nn-market-geometry · lesson 3 of 7 · the 100 most liquid Nifty 500 stocks · 2011–2023 (2024+ sealed)*
#
# Lessons 1–2b showed that ten numbers describing each stock on its own contain some predictive information,
# and that a straight line already captures all of it. If anything more is to be found, it has to come from
# information a stock's own features do not hold. This lesson builds the first such information: **where each
# stock sits relative to the others.**
#
# Each stock becomes a point on a unit sphere, built from its residual returns (the market removed) over a
# window. The cosine of the angle between two points is the correlation of the two stocks' residual returns.
# Four windows give four views of the same market: 3 months, 1 year, 2 years and 3 years. In each, a stock's
# 15 nearest points are its peers. From these come the quantities tested here: how far a stock moved this week
# relative to its peers (**dislocation**), what its peers did (**peer move**), and how much its recent peer
# group differs from its long-run one (**migration**).
#
# There is no neural network in this lesson. It is rung 1 of the ladder in `docs/PLAN.md`: does the geometry
# carry information at all? Concepts are in [`docs/lessons/03_embeddings_and_geometry.md`](../docs/lessons/03_embeddings_and_geometry.md).
#
# **Run time.** About 10 minutes on CPU (no GPU needed). Dry run first: it uses a synthetic market with sectors
# and a planted peer-relative effect.

# %% [markdown]
# ## Written down before running (pre-registration)
#
# **Definitions** (code in `nmg.geometry`):
# - **Residual returns:** each stock's daily return minus beta × the market return, where the market is the
#   equal-weighted return of that day's Nifty 500 members and beta is estimated over the trailing 250 sessions.
#   A return that follows a missing trading day is treated as missing.
# - **Own move `z5`:** the 5-day residual return through day t, divided by the stock's trailing 60-session
#   residual volatility × √5.
# - **Anchor graphs:** for windows of 63, 250, 500 and 750 sessions, correlations of in-window residual returns
#   among the day's universe (a stock needs returns on 80% of the window). Peers: the 15 most correlated, weighted
#   by positive correlation. Rebuilt at least every 5 sessions and whenever the universe changes, from data up to
#   the rebuild day.
# - **Peer move** `peer_W`: the weighted average of the peers' `z5`. **Dislocation** `disloc_W` = `z5` − `peer_W`.
# - **Migration:** 1 − overlap (Jaccard) of the 3-month and 3-year peer sets, both chosen from the stocks placed in both windows
#   (so a recent listing, which can only be a 3-month peer, cannot inflate it). **Twist:** the average fall in
#   correlation with 3-year peers, from the 3-year to the 3-month window.
# - **Compression:** the average correlation of *raw* returns across the universe over 3 months, and the same
#   standardised against its values over the trailing 500 sessions.
# - Target and test years as before: Gaussian-ranked 5-day return entered at the close of t+1; IC over 2016–2023.
#
# **Primary questions** (decided by the rule shown; nothing else is a primary result):
#
# | | Question | Decided yes only if |
# |---|---|---|
# | **P1** | Rung-1 verdict: does the geometry add information beyond the ten features? Ridge with six geometry inputs against ridge without, same walk-forward as lessons 1–2 | the 95% CI of the daily IC difference is above zero |
# | **P2** | The core idea: does dislocation revert more when a stock's neighbourhood is stable? IC of reversing 1-year dislocation among the third of stocks with the *least* migration, minus the same among the third with the *most*, each day (ties in migration broken at random) | the 95% CI of the difference is above zero |
#
# **Secondary questions** (reported in full, read with caution: several tests):
#
# | | Question | Measure |
# |---|---|---|
# | S1 | Do peers beat the stock's own past? | IC of −`disloc_250` minus IC of −`z5`, same stocks each day |
# | S2 | Do stocks catch up with their peers? | IC of `peer_250` |
# | S3 | Which anchor? | IC of −`disloc_750` minus IC of −`disloc_63`, same stocks each day |
# | S4 | Does reversal depend on market compression? | IC of −`disloc_250` on days with compression above vs below its own two-year norm (descriptive) |
#
# **What P1 can detect.** In the dry run, geometry that truly added about +0.012 IC was *not* detected at 95%
# (the comparison is noisy because both models' ICs swing from year to year). So on NSE data P1 can only detect
# gains larger than roughly 0.013–0.015; a "no evidence" verdict means "no gain that large", not "no gain".
#
# **My priors, stated so they can be wrong:** P1 a small gain whose CI may include zero (large caps are hard);
# P2 genuinely uncertain; S1 a positive difference (research on US stocks finds industry-relative reversal
# stronger than raw reversal); S2 near zero (lead–lag mostly runs from large to small stocks, and these are all
# large); S3 the 3-month anchor is the noisiest.
#
# **Corrections after independent review (10 December 2026, before any NSE run):** migration now compares peer sets
# drawn from the same candidates; P2 breaks ties at random; S1 and S3 compare signals on the same stocks; compression
# is standardised over 500 sessions; nothing from 2024 onward is printed; the geometry cache is keyed to the code.
#
# **The lens** (descriptive, all data up to 2023): what the main statistical factors of the market are and how
# stable they are; a 2D map of the sphere; whether correlation peers recover NSE industries (expected: at least
# twice the share expected by chance); and the stocks whose peer groups changed most each year. NSE industry
# labels are today's labels and are used only to *name* things in these descriptions, never as a model input.
#
# **Dry run checks:** peers recover the planted sectors (at least three times chance), and S1 holds (the planted
# effect is peer-relative). The synthetic market has a fixed structure, so P2 should *not* hold there.

# %%
# ---- settings ----
DRY_RUN = True
DATA = '/content/drive/MyDrive/india-ml-vs-factors-data'
H = 5
TOP_N = 100
TRAIN_START = '2011-01-01'
LENS_DATES = ['2016-12-30', '2019-12-31', '2023-12-29']     # map snapshots (last session on or before each)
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
OUT = OUT or (f'{PROJECT_DIR}/lesson3_dry_run' if DRY_RUN else f'{PROJECT_DIR}/lesson3')
CACHE = f'{ROOT}/.cache' if DRY_RUN else f'{PROJECT_DIR}/cache'
os.makedirs(OUT, exist_ok=True)

import time, hashlib, inspect, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from imvf.research.models import RIDGE_ALPHAS, cross_sectional_ranks
from imvf.research.metrics import block_bootstrap_ci
from imvf.research.panel import DEV_END
from nmg import universe, tensors, metrics, train, evaluate, interactions, geometry

COMMIT = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
pd.options.display.float_format = '{:.4f}'.format
SYNTH = 'sectors'
print(f'dry run {DRY_RUN} | commit {COMMIT or "none"} | outputs → {OUT}')

# %% [markdown]
# ## 1. Data: the panel, and every stock's daily residual returns
#
# The panel (universe, features, labels) is the same as in lessons 1–2. The geometry needs more: each stock's
# full daily return history, including days before it entered the top 100, and the market return.

# %%
t0 = time.time()
prices, spells, industry = universe.load_market(DRY_RUN, SYNTH)
panel = universe.load_or_build_panel(CACHE, DRY_RUN, start=TRAIN_START, top_n=TOP_N, horizons=(H, 20), synthetic=SYNTH)
ret = geometry.build_returns(prices, spells, panel['stock_id'].unique())
print(f'panel {len(panel):,} stock-days; returns for {len(ret.stocks)} stocks over {len(ret.sessions)} sessions '
      f'({ret.sessions[0].date()} → {ret.sessions[-1].date()}); {time.time() - t0:.0f}s')
dev = (ret.sessions.year >= 2011) & (ret.sessions <= pd.Timestamp(DEV_END))   # never look at 2024+ (sealed)
zs = ret.z5[dev]
print(f'own move z5: mean {np.nanmean(zs):+.3f}, sd {np.nanstd(zs):.3f} (should be near 0 and near 1); '
      f'median beta {np.nanmedian(ret.beta[dev]):.2f}')

# %% [markdown]
# ## 2. Why an angle is a correlation
#
# Take two stocks' residual returns over a year, subtract each one's mean, divide by its standard deviation,
# and scale each list of numbers to length one. Each stock is now a point on a sphere with as many dimensions as
# days. The dot product of two such points (the cosine of the angle between them) is exactly their correlation.

# %%
t = ret.sessions.get_loc(ret.sessions[ret.sessions <= pd.Timestamp('2019-12-31')][-1])
complete = [ret.stocks.get_loc(s) for s in panel.loc[panel['date'] == ret.sessions[t], 'stock_id']
            if np.isfinite(ret.R[t - 249:t + 1, ret.stocks.get_loc(s)]).all()]
a, b = complete[:2]                                           # two stocks with a full year of returns
X = ret.R[t - 249:t + 1][:, [a, b]]
mm = ret.m[t - 249:t + 1]
X = X - (np.array([np.cov(X[:, i], mm, bias=True)[0, 1] for i in range(2)]) / np.var(mm)) * mm[:, None]
P = (X - X.mean(0)) / X.std(0)
P = P / np.linalg.norm(P, axis=0)
cosine = float(P[:, 0] @ P[:, 1])
print(f'{ret.stocks[a]} and {ret.stocks[b]}, 250 days to {ret.sessions[t].date()}: |p| = {np.linalg.norm(P[:, 0]):.3f}, '
      f'{np.linalg.norm(P[:, 1]):.3f}; cosine {cosine:+.4f}; correlation {np.corrcoef(X.T)[0, 1]:+.4f}; '
      f'angle {np.degrees(np.arccos(cosine)):.1f}°')

# %% [markdown]
# ## 3. The anchor graphs, and the daily geometry features
#
# Built once and cached; later lessons reuse them. The cache file name includes a fingerprint of the geometry code and
# settings, so any change to either builds the features afresh.

# %%
t0 = time.time()
GEO_SETTINGS = {'windows': geometry.WINDOWS, 'k': geometry.K, 'every': geometry.EVERY, 'min_cover': geometry.MIN_COVER,
                'beta': geometry.BETA_WIN, 'vol': geometry.VOL_WIN, 'panel': [str(panel['date'].min()), str(panel['date'].max()), len(panel)],
                'stocks': len(ret.stocks), 'sessions': [str(ret.sessions[0]), str(ret.sessions[-1]), len(ret.sessions)]}
key = hashlib.sha1((json.dumps(GEO_SETTINGS, default=str) + inspect.getsource(geometry)).encode()).hexdigest()[:10]
gpath = f"{CACHE}/geometry_{'synthetic-' + SYNTH if DRY_RUN else 'nse'}_top{TOP_N}_{key}.parquet"   # any change of code or settings -> new file
if os.path.exists(gpath):
    geo = pd.read_parquet(gpath)
    print(f'geometry loaded from cache: {gpath}')
else:
    geo = geometry.build_geometry(panel, ret)
    os.makedirs(CACHE, exist_ok=True)
    geo.to_parquet(gpath, index=False)
assert (geo['date'].to_numpy() == panel['date'].to_numpy()).all() and (geo['stock_id'].to_numpy() == panel['stock_id'].to_numpy()).all()
for c in geometry.FEATURES:
    panel[c] = geo[c].to_numpy()
cover = panel.groupby(panel['date'].dt.year)[[f'peer_{W}' for W in geometry.WINDOWS] + ['migration']].apply(lambda g: g.notna().mean())
print(f'{time.time() - t0:.0f}s. Share of stock-days with each feature, by year:'); display(cover.round(2))

# %% [markdown]
# ## 4. The lens
#
# ### 4a. Do correlation peers recover industries?
# For each year-end, the share of a stock's 15 one-year peers that share its NSE industry, against the share
# expected if peers were picked at random from the same universe. Nothing about industries was given to the
# geometry, so agreement here is an independent check that it measures something real.

# %%
panel_days = pd.Series(panel['date'].unique())
year_ends = list(panel_days.groupby(panel_days.dt.year).max())
share = geometry.same_industry_share(panel, ret, industry, year_ends, W=250)
share['ratio_to_chance'] = share['same_industry_share'] / share['chance']
share['date'] = share['date'].dt.date.astype(str)
display(share.round(3))
known = industry.reindex(panel['stock_id'].unique()).notna().mean()
print(f'{known:.0%} of the stocks ever in the universe have a current NSE industry label')

# %% [markdown]
# ### 4b. What are the market's main statistical factors, and how stable are they?
# Principal components of the raw 1-year correlation matrix at each year-end: the share of variance each
# explains, and how much the space spanned by the top k factors stays the same from one year-end to the next
# (1 = identical; about k/100 for unrelated directions). Then, for the last year-end, the stocks that load most
# at each end of factors 2–4, with their industries.

# %%
pcs = {}
for d in year_ends:
    t = ret.sessions.get_loc(d)
    uni = np.sort([ret.stocks.get_loc(s) for s in panel.loc[panel['date'] == d, 'stock_id']])
    cols, rho = geometry.window_correlation(ret, t, 250, uni, residual=False)
    pcs[d] = (cols, rho)
var_share = pd.DataFrame({d.year: geometry.pca_of_correlation(rho)[0] for d, (cols, rho) in pcs.items()},
                         index=[f'PC{i}' for i in range(1, 6)]).T
display(var_share.round(3))
stab = []
for d1, d2 in zip(year_ends[:-1], year_ends[1:]):
    (c1, r1), (c2, r2) = pcs[d1], pcs[d2]
    common = np.intersect1d(c1, c2)
    i1, i2 = np.searchsorted(c1, common), np.searchsorted(c2, common)
    _, U = geometry.pca_of_correlation(r1[np.ix_(i1, i1)])
    _, V = geometry.pca_of_correlation(r2[np.ix_(i2, i2)])
    stab.append({'from': d1.year, 'to': d2.year, **{f'top {k}': geometry.subspace_overlap(U[:, :k], V[:, :k]) for k in range(1, 6)}})
stab = pd.DataFrame(stab)
display(stab.round(2))
cols, rho = pcs[year_ends[-1]]
_, vecs = geometry.pca_of_correlation(rho)
for k in (1, 2, 3):
    v = vecs[:, k]
    order = np.argsort(v)
    name = lambda i: f"{ret.stocks[cols[i]]} ({industry.get(ret.stocks[cols[i]], '?')})"
    print(f"PC{k + 1}  one end: {', '.join(name(i) for i in order[:5])}\n      other end: {', '.join(name(i) for i in order[-5:])}")

# %% [markdown]
# ### 4c. A map of the sphere
# Classical multidimensional scaling places each stock in 2D so that distances best preserve the chords between
# points on the 1-year residual sphere. Maps from different years are rotated to line up (a map has no natural
# orientation). Colours are the eight most common NSE industries; grey is everything else.

# %%
fig, axes = plt.subplots(1, len(LENS_DATES), figsize=(6 * len(LENS_DATES), 6))
snap = {}
for d in LENS_DATES:
    d = panel['date'][panel['date'] <= pd.Timestamp(d)].max()
    uni = np.sort([ret.stocks.get_loc(s) for s in panel.loc[panel['date'] == d, 'stock_id']])
    cols, rho = geometry.window_correlation(ret, ret.sessions.get_loc(d), 250, uni)
    snap[d] = (cols, geometry.mds_2d(rho))
last_d = max(snap)
top_inds = industry.reindex(ret.stocks[snap[last_d][0]]).value_counts().index[:8]
palette = dict(zip(top_inds, plt.cm.tab10.colors[:8]))
for ax, d in zip(axes, sorted(snap)):
    cols, Y = snap[d]
    common = np.intersect1d(cols, snap[last_d][0])
    if d != last_d and len(common) > 5:                     # rotate to line up with the last map, on shared stocks
        A = Y[np.searchsorted(cols, common)]
        B = snap[last_d][1][np.searchsorted(snap[last_d][0], common)]
        U, _, Vt = np.linalg.svd((A - A.mean(0)).T @ (B - B.mean(0)))
        Y = (Y - A.mean(0)) @ (U @ Vt)
    lab = industry.reindex(ret.stocks[cols]).to_numpy()
    for i, (x, y) in enumerate(Y):
        ax.scatter(x, y, color=palette.get(lab[i], 'lightgrey'), s=40, edgecolor='white', lw=0.5)
        ax.annotate(ret.stocks[cols[i]][:10], (x, y), fontsize=6, alpha=0.7)
    ax.set_title(f'1-year residual sphere, {d.date()}'); ax.set_xticks([]); ax.set_yticks([])
handles = [plt.Line2D([], [], marker='o', ls='', color=c, label=k) for k, c in palette.items()]
fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=8)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f'{OUT}/lens_market_map.png', dpi=120); plt.show()

# %% [markdown]
# ### 4d. Which stocks changed neighbourhoods most?
# For each year, the five stocks with the highest average migration, with their closest 3-year and 3-month peers
# at the year-end. Read these against what you know happened to these companies: a re-rating should show up as a
# stock leaving its old peers for new ones.

# %%
mig_rows = []
for y, g in panel[panel['date'].dt.year.between(2014, 2023)].groupby(panel['date'].dt.year):
    d = g['date'].max()
    top = g.groupby('stock_id')['migration'].agg(['mean', 'count'])
    in_at_end = set(g.loc[(g['date'] == d) & g['migration'].notna(), 'stock_id'])   # still placed in both anchors at year-end
    top = top[(top['count'] >= 60) & top.index.isin(in_at_end)].sort_values('mean', ascending=False).head(5)
    t = ret.sessions.get_loc(d)
    uni = np.sort([ret.stocks.get_loc(s) for s in g.loc[g['date'] == d, 'stock_id']])
    peers = {}
    for W in (63, 750):
        cols, rho = geometry.window_correlation(ret, t, W, uni)
        idx, _ = geometry.neighbours(rho)
        peers[W] = {ret.stocks[c]: [ret.stocks[cols[j]] for j in idx[i][:3]] for i, c in enumerate(cols)}
    for s, r in top.iterrows():
        mig_rows.append({'year': y, 'stock': s, 'industry': industry.get(s, '?'), 'avg_migration': r['mean'],
                         '3-year peers': ', '.join(peers[750].get(s, [])), '3-month peers': ', '.join(peers[63].get(s, []))})
migrations = pd.DataFrame(mig_rows)
display(migrations)

# %% [markdown]
# ### 4e. Market compression over time
# The average correlation of raw returns across the universe (3-month window). High values mean stocks are moving
# together; individual behaviour matters less.

# %%
comp = panel.groupby('date')['compression'].first()
fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(comp.index, comp.values)
ax.set_ylabel('average correlation'); ax.set_title('Market compression: average 3-month correlation of the top 100')
fig.tight_layout(); fig.savefig(f'{OUT}/lens_compression.png', dpi=120); plt.show()

# %% [markdown]
# ## 5. The tests
#
# Single signals first (no fitting: each is used as it is), then ridge with and without the geometry inputs on
# the same walk-forward as lessons 1–2.

# %%
x_cols = tensors.add_inputs_and_target(panel, label=f'fwd_{H}')
dd = tensors.pack_panel(panel, x_cols)
TEST = np.flatnonzero(dd.sessions.year.isin(train.TEST_YEARS))
signals = {'own_reversal (-z5)': -panel['z5'], 'own_raw_reversal (-rev_1w)': -panel['rev_1w']}
for W in geometry.WINDOWS:
    signals[f'disloc_reversal_{W} (-disloc_{W})'] = -panel[f'disloc_{W}']
for W in geometry.WINDOWS:
    signals[f'peer_move_{W}'] = panel[f'peer_{W}']
scores = {k: dd.pack(v.to_numpy()) for k, v in signals.items()}
single = pd.DataFrame([evaluate.summarize(dd, scores, k, TEST) for k in scores])
display(single)

# %% [markdown]
# ### P1. Does the geometry add information beyond the ten features?
# Six geometry inputs, each as a daily rank centred on zero (missing = 0): own move, peer moves at the 1-year and
# 3-year anchors, migration, twist, and compression × dislocation (does reversal change when stocks move
# together?). The 3-month peer move is left out as the noisiest and the 2-year one as redundant with 1 and 3 years:
# every extra input lets ridge fit a little more noise.

# %%
geo_rank_cols = ['z5', 'peer_250', 'peer_750', 'migration', 'twist', 'disloc_250']
gr = cross_sectional_ranks(panel, geo_rank_cols)
G = np.stack([np.nan_to_num(dd.pack(gr[f'r_{c}'].to_numpy()) - 0.5) for c in geo_rank_cols[:-1]], axis=-1)
cz = np.nan_to_num(np.clip(dd.pack(panel['compression_z'].to_numpy()), -3, 3))
G = np.concatenate([G, (cz * np.nan_to_num(dd.pack(gr['r_disloc_250'].to_numpy()) - 0.5))[..., None]], axis=-1)
XG = np.concatenate([dd.X, G], axis=-1)
GEO_NAMES = geo_rank_cols[:-1] + ['compression_z x disloc_250']
blank = lambda: np.full((dd.D, dd.nmax), np.nan, 'float32')
scores['ridge'], scores['ridge_plus_geometry'] = blank(), blank()
coef = []
for year in train.TEST_YEARS:
    tr, va, te = train.fold_days(dd, year, H, TRAIN_START)
    b0, _ = interactions.ridge_fit_on(dd.X, dd, tr, va, RIDGE_ALPHAS)
    b1, a1 = interactions.ridge_fit_on(XG, dd, tr, va, RIDGE_ALPHAS)
    scores['ridge'][te], scores['ridge_plus_geometry'][te] = dd.X[te] @ b0, XG[te] @ b1
    coef.append(pd.Series(b1[dd.F:], index=GEO_NAMES, name=year))
coef = pd.DataFrame(coef)
p1 = evaluate.compare(dd, scores, 'ridge_plus_geometry', 'ridge', TEST)
display(pd.DataFrame([evaluate.summarize(dd, scores, s, TEST) for s in ('ridge_plus_geometry', 'ridge')]))
display(pd.DataFrame([p1]))
print('Geometry coefficients by test year (sign and stability matter more than size):'); display(coef.round(3))

# %% [markdown]
# ### P2. Does dislocation revert more when a stock's neighbourhood is stable?
# Each day, stocks are split into thirds by migration (ties broken at random). The IC of reversing 1-year dislocation
# is measured within the least-migrating third and within the most-migrating third, and the two are compared day by day.

# %%
mig = dd.pack(panel['migration'].to_numpy())
q = np.full(mig.shape, np.nan)
tiebreak = np.random.default_rng(0)                            # migration takes few distinct values: break ties at random,
for d in range(dd.D):                                          # not by ticker order (fixed seed, so the run is reproducible)
    m = np.isfinite(mig[d])
    if m.sum() >= 30:
        order = np.lexsort((tiebreak.random(m.sum()), mig[d, m]))
        third = np.empty(m.sum()); third[order] = np.floor(3 * np.arange(m.sum()) / m.sum())
        q[d, m] = third
s_disloc = scores['disloc_reversal_250 (-disloc_250)']
ic_low = metrics.daily_ic(s_disloc, dd.Y, dd.labelled & (q == 0), dd.sessions, days=TEST, min_names=25)
ic_high = metrics.daily_ic(s_disloc, dd.Y, dd.labelled & (q == 2), dd.sessions, days=TEST, min_names=25)
diff = (ic_low - ic_high).dropna()
p2 = dict(zip(['diff', 'ci_low', 'ci_high'], block_bootstrap_ci(diff)), days=len(diff), comparison='low − high migration')
lo_s, hi_s = block_bootstrap_ci(ic_low.dropna()), block_bootstrap_ci(ic_high.dropna())
print(f"IC of dislocation reversal, least-migrating third {lo_s[0]:+.4f} [{lo_s[1]:+.4f}, {lo_s[2]:+.4f}]; "
      f"most-migrating third {hi_s[0]:+.4f} [{hi_s[1]:+.4f}, {hi_s[2]:+.4f}]")
display(pd.DataFrame([p2]))

# %% [markdown]
# ### Secondary questions
# S1 and S3 compare two signals on exactly the same stocks each day (a signal needing a longer history would otherwise
# be scored on a different, older set of stocks).

# %%
def same_stocks(a, b):
    # compare two signals on exactly the same stocks each day: where either is missing, both are dropped
    both = np.isfinite(scores[a]) & np.isfinite(scores[b])
    return {a: np.where(both, scores[a], np.nan), b: np.where(both, scores[b], np.nan)}
s1 = evaluate.compare(dd, same_stocks('disloc_reversal_250 (-disloc_250)', 'own_reversal (-z5)'),
                      'disloc_reversal_250 (-disloc_250)', 'own_reversal (-z5)', TEST)
s2 = evaluate.summarize(dd, scores, 'peer_move_250', TEST)
s3 = evaluate.compare(dd, same_stocks('disloc_reversal_750 (-disloc_750)', 'disloc_reversal_63 (-disloc_63)'),
                      'disloc_reversal_750 (-disloc_750)', 'disloc_reversal_63 (-disloc_63)', TEST)
czd = panel.groupby('date')['compression_z'].first().reindex(dd.sessions[TEST])
ic_d = evaluate.ic_series(dd, s_disloc, TEST)
s4 = {g: block_bootstrap_ci(ic_d[sel].dropna()) for g, sel in
      [('compressed (above norm)', czd > 0), ('dispersed (below norm)', czd <= 0)]}
display(pd.DataFrame([s1, s3]))
print(f"S2 peer move IC {s2['mean_ic']:+.4f} [{s2['ci_low']:+.4f}, {s2['ci_high']:+.4f}]")
for g, (e, lo, hi) in s4.items():
    print(f"S4 dislocation reversal IC on {g} days: {e:+.4f} [{lo:+.4f}, {hi:+.4f}]")

yr = evaluate.by_year(dd, scores, ['ridge_plus_geometry', 'ridge', 'disloc_reversal_250 (-disloc_250)', 'own_reversal (-z5)', 'peer_move_250'], TEST)
print('Mean IC by year'); display(yr.round(3))

# %% [markdown]
# ## 6. Checking, saving, logging

# %%
fmt = lambda x: f"{x['diff']:+.4f} [{x['ci_low']:+.4f}, {x['ci_high']:+.4f}]"
share_ratio = share['ratio_to_chance'].median()
lines = []
lines.append(f"P1  geometry adds information beyond the ten features: {'YES' if p1['ci_low'] > 0 else 'NO EVIDENCE'}  {fmt(p1)}")
lines.append(f"P2  dislocation reverts more when the neighbourhood is stable: {'YES' if p2['ci_low'] > 0 else 'NO EVIDENCE'}  {fmt(p2)}")
lines.append(f"S1  peers beat the stock's own reversal: {fmt(s1)}")
lines.append(f"S2  peer move IC: {s2['mean_ic']:+.4f} [{s2['ci_low']:+.4f}, {s2['ci_high']:+.4f}]")
lines.append(f"S3  3-year minus 3-month anchor: {fmt(s3)}")
lines.append('S4  ' + '; '.join(f"{g}: {e:+.4f} [{lo:+.4f}, {hi:+.4f}]" for g, (e, lo, hi) in s4.items()))
lines.append(f"LENS peers share industry {share['same_industry_share'].median():.0%} vs chance {share['chance'].median():.0%} "
             f"(ratio {share_ratio:.1f}; expected at least {'3' if DRY_RUN else '2'})")
if DRY_RUN:
    lines.append(f"DRY RUN  peers recover planted sectors (≥3x chance): {'HOLDS' if share_ratio >= 3 else 'FAILS'}")
    lines.append(f"DRY RUN  S1 holds (CI above 0): {'HOLDS' if s1['ci_low'] > 0 else 'FAILS'}")
    lines.append(f"DRY RUN  P2 does not hold (fixed structure): {'HOLDS' if p2['ci_low'] <= 0 else 'FAILS'}")
print('\n'.join(lines))

single.to_csv(f'{OUT}/single_signals.csv', index=False)
pd.DataFrame([dict(p1, question='P1'), dict(p2, question='P2'), dict(s1, question='S1'), dict(s3, question='S3')]).to_csv(f'{OUT}/tests.csv', index=False)
coef.to_csv(f'{OUT}/ridge_geometry_coefficients.csv')
share.to_csv(f'{OUT}/lens_industry_share.csv', index=False)
var_share.to_csv(f'{OUT}/lens_pca_variance.csv'); stab.to_csv(f'{OUT}/lens_pca_stability.csv', index=False)
migrations.to_csv(f'{OUT}/lens_migrations.csv', index=False)
cover.to_csv(f'{OUT}/feature_coverage.csv')
config = {'lesson': 3, 'commit': COMMIT, 'dry_run': DRY_RUN, 'horizon': H, 'windows': geometry.WINDOWS, 'k': geometry.K,
          'rebuild_every': geometry.EVERY, 'min_cover': geometry.MIN_COVER, 'beta_window': geometry.BETA_WIN, 'vol_window': geometry.VOL_WIN}
tests_as_rows = pd.DataFrame([{'signal': f'{q} difference: {r["comparison"]}', 'mean_ic': r['diff'], 'ci_low': r['ci_low'],
                                'ci_high': r['ci_high'], 'days': r['days']} for q, r in [('P1', p1), ('P2', p2), ('S1', s1), ('S3', s3)]])
log_rows = pd.concat([single, pd.DataFrame([evaluate.summarize(dd, scores, s, TEST) for s in ('ridge_plus_geometry', 'ridge')]), tests_as_rows])
evaluate.log_trials(f'{PROJECT_DIR}/trial_log.csv', 3, log_rows, config, note='DRY RUN (synthetic sectors)' if DRY_RUN else '')
with open(f'{OUT}/RESULTS.md', 'w') as fh:
    fh.write(f'# Lesson 3 results ({"dry run, synthetic market with sectors" if DRY_RUN else "NSE data"})\n\n')
    fh.write(f'Commit `{COMMIT}`, run {pd.Timestamp.now():%Y-%m-%d %H:%M}.\n\n## Verdicts\n\n```\n' + '\n'.join(lines) + '\n```\n\n')
    fh.write('## Single signals, daily 5-day IC, 2016–2023\n\n' + single.round(4).to_markdown(index=False) + '\n\n')
    fh.write('## Ridge with and without geometry\n\n' + pd.DataFrame([evaluate.summarize(dd, scores, s, TEST) for s in ('ridge_plus_geometry', 'ridge')]).round(4).to_markdown(index=False)
             + '\n\nGeometry coefficients by year\n\n' + coef.round(3).to_markdown() + '\n\n')
    fh.write('## Mean IC by year\n\n' + yr.round(3).to_markdown() + '\n\n')
    fh.write('## Lens\n\nPeers sharing an industry\n\n' + share.round(3).to_markdown(index=False) + '\n\nPCA variance shares\n\n'
             + var_share.round(3).to_markdown() + '\n\nPCA subspace stability\n\n' + stab.round(2).to_markdown(index=False)
             + '\n\nLargest migrations\n\n' + migrations.round(3).to_markdown(index=False) + '\n')
print(f'\nSaved to {OUT}')
