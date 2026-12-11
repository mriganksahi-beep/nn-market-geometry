"""The research universe: the N most liquid point-in-time Nifty 500 members.

Rule (docs/PLAN.md): on the first session of each January and July, rank that day's
Nifty 500 members by their average traded value over the previous 126 sessions, measured
at the close of the session before, and keep the top N. A selected stock stays in the
universe for six months while it remains a Nifty 500 member and trades. All inputs are
known before the first day the selection is used.

``make_synthetic`` builds an NSE-like market with one planted effect, used to check that
a model can find a signal we know is there before trusting it on real data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from imvf.config import REPO_ROOT, load_config, repo_path
from imvf.data.membership import Membership
from imvf.research.features import compute_features
from imvf.research.labels import forward_returns

PRICE_COLS = ["date", "stock_id", "adj_close", "ret", "turnover_inr"]
OHLCV_COLS = ["open", "high", "low", "close", "volume"]      # raw (unadjusted) bar; adj_close / close is the adjustment factor


def load_prices(ohlcv: bool = False, stock_ids=None, columns=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adjusted NSE prices of every stock ever in the Nifty 500, and the membership spells.

    With ``ohlcv`` the raw open, high, low, close and volume are kept too (lesson 4). With ``stock_ids`` only
    those stocks are read from disk, which keeps memory low.
    Needs IMVF_DATA_ROOT pointing at the data folder written by india-ml-vs-factors.
    """
    spells = pd.read_csv(REPO_ROOT / "data/reference/nifty500_membership.csv", parse_dates=["start", "end"])
    interim = repo_path(load_config()["paths"]["interim"])
    keep = spells["stock_id"] if stock_ids is None else pd.Index(stock_ids)
    columns = columns or PRICE_COLS + (OHLCV_COLS if ohlcv else [])
    prices = pd.read_parquet(interim / "prices.parquet", columns=columns,
                             filters=[("stock_id", "in", sorted(set(keep)))])
    prices = prices[prices["stock_id"].isin(spells["stock_id"])]      # ever-members only: saves memory
    return prices.reset_index(drop=True), spells


def make_synthetic(n_stocks: int = 300, start: str = "2010-01-01", end: str = "2026-11-30",
                   seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic prices with one planted effect: weekly reversal, but only in less liquid stocks.

    Each stock has a fixed liquidity level. Stocks below the 80th percentile of liquidity
    mean-revert (so, inside a top-100-of-300 universe, roughly the less liquid 40%); the rest
    do not. A linear model can only learn the average reversal; a model that captures
    interactions can learn "reversal only when less liquid".
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    T, N = len(dates), n_stocks
    level = rng.uniform(16, 22, N)                          # log traded value (Rs)
    reverts = level < np.quantile(level, 0.80)              # the planted condition
    k = np.where(reverts, 0.30, 0.0)                        # reversal strength
    beta = rng.uniform(0.6, 1.4, N)
    ivol = rng.uniform(0.012, 0.025, N)
    mkt = rng.normal(0.0003, 0.010, T)
    e = np.zeros((T, N))
    for t in range(T):
        past = e[max(0, t - 5):t].sum(axis=0)
        e[t] = -k * past / 5 + rng.normal(0, ivol)
    r = beta * mkt[:, None] + e
    close = 100 * np.cumprod(1 + r, axis=0)
    tv = np.exp(level + 0.3 * rng.standard_normal((T, N)))
    ids = [f"S{i:03d}" for i in range(N)]
    prices = pd.DataFrame({"date": np.repeat(dates, N), "stock_id": np.tile(ids, T),
                           "adj_close": close.ravel(), "ret": r.ravel(), "turnover_inr": tv.ravel()})
    spells = pd.DataFrame({"stock_id": ids, "start": pd.Timestamp(start), "end": pd.NaT})
    return prices, spells


def reconstitution_dates(sessions: pd.DatetimeIndex, end: pd.Timestamp) -> pd.Series:
    """First session of each January and July after the first session, up to ``end``."""
    s = pd.Series(sessions, index=sessions)
    recon = s.groupby([sessions.year, sessions.month > 6]).first()
    return recon[(recon > sessions[0]) & (recon <= end)].sort_values().reset_index(drop=True)


def select_universe(prices: pd.DataFrame, spells: pd.DataFrame, end, top_n: int, skip: int = 0):
    """The selection rule alone: (picks, liq). Needs only stock_id, date and turnover_inr.

    picks: stock_id, from, until, ranked_on, sel_rank for each six-month spell. liq: each row's 126-session
    average traded value and point-in-time membership. Each stock's average uses only its own history, so
    running this on a subset of stocks that contains every stock ever picked gives the same picks.
    """
    end = pd.Timestamp(end)
    p = prices[["stock_id", "date", "turnover_inr"]].sort_values(["stock_id", "date"])
    tv126 = (p.groupby("stock_id", sort=False)["turnover_inr"]
              .rolling(126, min_periods=100).mean().reset_index(level=0, drop=True))
    liq = p[["stock_id", "date"]].assign(tv126=tv126.reindex(p.index).to_numpy())
    m = Membership(spells.rename(columns={"stock_id": "symbol"}), pd.Timestamp("2010-01-01"),
                   prices["date"].max(), None)
    liq["member"] = m.mask(liq[["stock_id", "date"]]).to_numpy()
    sessions = pd.DatetimeIndex(sorted(liq["date"].unique()))
    recon = reconstitution_dates(sessions, end)
    by_date = liq[liq["member"] & liq["tv126"].notna()].groupby("date")
    picks = []
    for i, r in enumerate(recon):
        prev = sessions[sessions.get_loc(r) - 1]                       # ranked on the session before
        pool = by_date.get_group(prev) if prev in by_date.groups else liq.iloc[:0]
        chosen = pool.nlargest(skip + top_n, "tv126")["stock_id"].iloc[skip:]
        until = recon.iloc[i + 1] if i + 1 < len(recon) else end + pd.Timedelta(days=1)
        picks.append(pd.DataFrame({"stock_id": chosen.to_numpy(), "from": r, "until": until, "ranked_on": prev,
                                   "sel_rank": np.arange(skip + 1, skip + 1 + len(chosen))}))
    return pd.concat(picks, ignore_index=True), liq


def build_top_n_panel(prices: pd.DataFrame, spells: pd.DataFrame, start, end, top_n: int = 100,
                      horizons=(5, 20), skip: int = 0) -> pd.DataFrame:
    """Features, forward-return labels and the top-N universe, signal dates ``start``..``end``.

    ``sel_rank`` records each stock's liquidity rank at its selection (1 = most liquid), so
    sub-universes (e.g. the top 100 inside a top-200 panel) can be read from the same panel.

    With ``skip`` > 0 the universe is the next ``top_n`` after the ``skip`` most liquid (e.g. skip=100,
    top_n=100 gives ranks 101-200), chosen by the same rule on the same dates.

    Labels needing a price after ``end`` are NaN (the purge at the edge of the development
    period), so nothing after ``end`` can reach a model.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    feats = compute_features(prices)
    labels = forward_returns(prices, horizons=horizons, label_end=end)
    labels = labels[["stock_id", "date"] + [f"fwd_{h}" for h in horizons]]
    picks, liq = select_universe(prices, spells, end, top_n, skip)
    df = (feats.merge(labels, on=["stock_id", "date"], validate="1:1")
               .merge(liq, on=["stock_id", "date"], validate="1:1"))
    x = df.merge(picks, on="stock_id")
    x = x[(x["date"] >= x["from"]) & (x["date"] < x["until"]) & x["member"]]
    panel = x[(x["date"] >= start) & (x["date"] <= end)]
    panel = panel.drop(columns=["from", "until", "ranked_on"]).sort_values(["date", "stock_id"]).reset_index(drop=True)
    assert not panel.duplicated(["date", "stock_id"]).any()
    assert panel["date"].max() <= end, "panel reaches past the development period"
    market = pd.DatetimeIndex(sorted(prices.loc[(prices["date"] >= panel["date"].min()) & (prices["date"] <= end), "date"].unique()))
    assert pd.DatetimeIndex(sorted(panel["date"].unique())).equals(market), \
        "panel sessions differ from market sessions: the purge counts sessions on the panel's calendar"
    assert (picks["ranked_on"] < picks["from"]).all(), "selection uses same-day information"
    return panel


def load_or_build_panel(cache_dir: str, dry_run: bool, start="2011-01-01", end=None, top_n: int = 100,
                        horizons=(5, 20), synthetic: str = "basic", skip: int = 0, market=None) -> pd.DataFrame:
    """The panel from build_top_n_panel, cached as parquet in ``cache_dir`` after the first build.

    ``market`` = (prices, spells) already loaded, to avoid reading them twice.
    The file name records every setting. Delete the file after the underlying price data are
    refreshed (india-ml-vs-factors' run_all.ipynb), or a stale panel will be reused.
    """
    import os
    from imvf.research.panel import DEV_END
    end = end or DEV_END
    source = ("synthetic" if synthetic == "basic" else f"synthetic-{synthetic}") if dry_run else "nse"
    size = f"top{top_n}" if skip == 0 else f"rank{skip + 1}-{skip + top_n}"
    name = (f"panel_{source}_{size}_{pd.Timestamp(start):%Y%m%d}_"
            f"{pd.Timestamp(end):%Y%m%d}_h{'-'.join(map(str, horizons))}.parquet")
    path = os.path.join(cache_dir, name)
    if os.path.exists(path):
        print(f"panel loaded from cache: {path}")
        return pd.read_parquet(path)
    if market is not None or dry_run:
        prices, spells = (market if market is not None else load_market(dry_run, synthetic))[:2]
        prices = prices[PRICE_COLS]                   # the panel needs only these; OHLCV is read separately
    else:
        # Two stages to keep memory low: rank liquidity for every Nifty 500 stock using traded value alone,
        # then load full prices only for the stocks the rule ever picks (same picks: see select_universe).
        light, spells = load_prices(columns=["date", "stock_id", "turnover_inr"])
        ids = select_universe(light, spells, end, top_n, skip)[0]["stock_id"].unique()
        del light
        prices, _ = load_prices(stock_ids=ids)
        print(f"universe rule picks {len(ids)} distinct stocks; building their features")
    panel = build_top_n_panel(prices, spells, start, end, top_n=top_n, horizons=horizons, skip=skip)
    os.makedirs(cache_dir, exist_ok=True)
    panel.to_parquet(path, index=False)
    print(f"panel built and cached: {path}")
    return panel


def make_synthetic_sectors(n_stocks: int = 300, n_sectors: int = 10, start: str = "2010-01-01", end: str = "2026-11-30",
                           seed: int = 0, reversal: float = 0.30, stress: bool = False, stress_reversal: float | None = None):
    """Synthetic prices with sector structure, for lesson 3's dry run.

    Return = beta x market + loading x own sector's factor + idiosyncratic part. The planted effect: the
    idiosyncratic part mean-reverts weekly (strength ``reversal``) in every stock, while the market and
    sector factors do not. A stock's own weekly move mixes the reverting part with its sector's move,
    which does not revert; subtracting its peers' move removes most of the sector part. So peer-relative
    dislocation should predict next week's return better than the stock's own move, and correlation
    peers should recover the sectors.

    With ``stress`` the market switches between calm and stressed spells (a two-state chain; stressed spells
    last about 100 sessions and calm ones about 250, like the months-long stress episodes of real markets). Stress raises market and sector volatility, so stocks
    move together more. The reversal strength is ``reversal`` when calm and ``stress_reversal`` when stressed
    (equal to ``reversal`` unless given): lesson 3b's planted effect, or its absence.

    Returns (prices, spells, industry): industry maps stock_id to its sector name.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    T, N = len(dates), n_stocks
    sector = rng.integers(0, n_sectors, N)
    level = rng.uniform(16, 22, N)                          # log traded value: decides the top-100 universe
    beta = rng.uniform(0.7, 1.3, N)
    load = rng.uniform(0.6, 1.4, N)
    ivol = rng.uniform(0.010, 0.018, N)
    if stress:
        regime = np.zeros(T, dtype=int)
        for t in range(1, T):
            stay = 0.99 if regime[t - 1] == 1 else 0.996       # stressed spells ~100 sessions, calm ~250
            regime[t] = regime[t - 1] if rng.random() < stay else 1 - regime[t - 1]
    else:
        regime = np.zeros(T, dtype=int)
    k_t = np.where(regime == 1, reversal if stress_reversal is None else stress_reversal, reversal)
    if stress:
        mkt = 0.0003 + rng.normal(0.0, 1.0, T) * np.where(regime == 1, 0.022, 0.008)
        fac = rng.normal(0.0, 1.0, (T, n_sectors)) * np.where(regime == 1, 0.016, 0.008)[:, None]
    else:                                             # unchanged from lesson 3, so its dry run stays reproducible
        mkt = rng.normal(0.0003, 0.010, T)
        fac = rng.normal(0.0, 0.010, (T, n_sectors))
    e = np.zeros((T, N))
    for t in range(T):
        past = e[max(0, t - 5):t].sum(axis=0)
        e[t] = -k_t[t] * past / 5 + rng.normal(0, ivol)
    r = beta * mkt[:, None] + load * fac[:, sector] + e
    close = 100 * np.cumprod(1 + r, axis=0)
    tv = np.exp(level + 0.3 * rng.standard_normal((T, N)))
    ids = [f"S{i:03d}" for i in range(N)]
    prices = pd.DataFrame({"date": np.repeat(dates, N), "stock_id": np.tile(ids, T),
                           "adj_close": close.ravel(), "ret": r.ravel(), "turnover_inr": tv.ravel()})
    spells = pd.DataFrame({"stock_id": ids, "start": pd.Timestamp(start), "end": pd.NaT})
    industry = pd.Series([f"Sector {s:02d}" for s in sector], index=ids, name="industry")
    return prices, spells, industry


def load_industries() -> pd.Series:
    """NSE industry of each stock in the current Nifty 500 list (stock_id -> industry).

    These are today's labels. They are used only to *name* groups in descriptive plots and checks,
    never as a model input, so they cannot leak information into any prediction. Stocks that have
    left the index since have no label (NaN) and are left out of industry comparisons.
    """
    c = pd.read_csv(REPO_ROOT / "data/reference/nifty500_constituents_2026-12-04.csv")
    return c.set_index("Symbol")["Industry"].rename("industry")


def make_synthetic_ohlc(n_stocks: int = 400, start: str = "2010-01-01", end: str = "2026-11-30",
                        seed: int = 0, plant: float = 0.15, window: int = 10):
    """Synthetic daily bars (open, high, low, close, volume) for lesson 4's dry runs.

    The planted effect: a stock's idiosyncratic return each day rises by ``plant`` x its volatility x the
    average, over its previous ``window`` sessions, of where the close sat within the day's range
    (close location (2c - h - l) / (h - l), from -1 at the low to +1 at the high). The ten canonical
    features use closing prices only and cannot see it; Alpha158 summarises only today's bar shape, which
    carries about a third of it with a 10-session window; a sequence model reading the raw bars can see all
    of it. ``plant=0`` is the null market.
    No corporate actions: adj_close equals close.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    T, N = len(dates), n_stocks
    level = rng.uniform(16, 22, N)                          # log traded value: decides the top-200 universe
    beta = rng.uniform(0.6, 1.4, N)
    ivol = rng.uniform(0.012, 0.025, N)
    mkt = rng.normal(0.0003, 0.010, T)
    close = np.empty((T, N)); open_ = np.empty((T, N)); high = np.empty((T, N)); low = np.empty((T, N))
    clv = np.zeros((T, N)); r = np.zeros((T, N))
    prev = np.full(N, 100.0)
    for t in range(T):
        drift = plant * ivol * clv[max(0, t - window):t].mean(axis=0) if t > 0 else 0.0
        r[t] = beta * mkt[t] + drift + rng.normal(0, ivol)
        close[t] = prev * (1 + r[t])
        open_[t] = prev * np.exp(rng.normal(0, 0.3 * ivol))
        up, dn = np.abs(rng.normal(0, 0.6 * ivol, N)), np.abs(rng.normal(0, 0.6 * ivol, N))
        high[t] = np.maximum(open_[t], close[t]) * np.exp(up)
        low[t] = np.minimum(open_[t], close[t]) * np.exp(-dn)
        clv[t] = (2 * close[t] - high[t] - low[t]) / (high[t] - low[t])
        prev = close[t]
    tv = np.exp(level + 0.3 * rng.standard_normal((T, N)))
    vwap = (high + low + close) / 3
    ids = [f"S{i:03d}" for i in range(N)]
    prices = pd.DataFrame({"date": np.repeat(dates, N), "stock_id": np.tile(ids, T),
                           "adj_close": close.ravel(), "ret": r.ravel(), "turnover_inr": tv.ravel(),
                           "open": open_.ravel(), "high": high.ravel(), "low": low.ravel(), "close": close.ravel(),
                           "volume": (tv / vwap).ravel()})
    spells = pd.DataFrame({"stock_id": ids, "start": pd.Timestamp(start), "end": pd.NaT})
    return prices, spells, pd.Series("Synthetic", index=ids, name="industry")


def load_market(dry_run: bool, synthetic: str = "basic", ohlcv: bool = False, stock_ids=None):
    """(prices, spells, industry) for a run: NSE data, or one of the synthetic markets (``stock_ids``: only these)."""
    if not dry_run:
        prices, spells = load_prices(ohlcv=ohlcv, stock_ids=stock_ids)
        return prices, spells, load_industries()
    if synthetic in ("ohlc", "ohlc-null"):            # lesson 4: bar-shape effect planted / nothing planted
        prices, spells, industry = make_synthetic_ohlc(plant=0.15 if synthetic == "ohlc" else 0.0)
        if stock_ids is not None:
            prices = prices[prices["stock_id"].isin(set(stock_ids))].reset_index(drop=True)
        return prices, spells, industry
    if synthetic == "sectors":
        return make_synthetic_sectors()
    if synthetic == "sectors-stress":                 # lesson 3b: reversal stronger in stressed spells (planted)
        return make_synthetic_sectors(stress=True, reversal=0.15, stress_reversal=0.60)
    if synthetic == "sectors-stress-null":            # lesson 3b: stressed spells, but reversal the same throughout
        return make_synthetic_sectors(stress=True, reversal=0.25, stress_reversal=0.25)
    prices, spells = make_synthetic()
    return prices, spells, pd.Series("Synthetic", index=spells["stock_id"], name="industry")
