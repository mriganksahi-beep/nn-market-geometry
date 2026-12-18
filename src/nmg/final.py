"""The freeze and the single opening of the holdout.

Frozen specification (docs/PLAN.md, 18–19 December 2026): the signal is the equal-weighted stack of three models
(the lesson 4c hybrid, lesson 7's tuned wide hybrid, lesson 5b's attention-v2); trading is lesson 9's learned no-trade
band with the rule that did best on the stack over 2016–2023. In the holdout every model is retrained for each test
year (2024, 2025, 2026) on all data before that year's validation block, by exactly the recipes used in development.

This module only reuses earlier lessons' code; nothing that their checkpoints fingerprint is modified.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os

import numpy as np
import pandas as pd

from nmg import hybrid, sequences, tensors, train, universe, wide
from nmg.portfolio import ANNUAL, HOLD

HOLDOUT_YEARS = (2024, 2025, 2026)
H, TRAIN_START, TOP_N = 5, "2011-01-01", 200


# ---------------------------------------------------------------------------------------------------------------------
# data through the end of the price history
# ---------------------------------------------------------------------------------------------------------------------
def data_end(dry_run: bool, synthetic: str) -> pd.Timestamp:
    """Last session in the price data (read from the session calendar only)."""
    if dry_run:
        prices = universe.load_market(True, synthetic)[0]
        return pd.Timestamp(prices["date"].max())
    light, _ = universe.load_prices(columns=["date", "stock_id"])
    return pd.Timestamp(light["date"].max())


def build_panel(prices, spells, start, end, top_n: int, horizons=(5, 20), skip: int = 0):
    """``universe.build_top_n_panel``'s rule and output (tested equal), one-to-one join (as ``wide.build_panel``), with
    ``skip`` for the ranks 101–200 universe."""
    from imvf.research.features import compute_features
    from imvf.research.labels import forward_returns
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    picks, liq = universe.select_universe(prices, spells, end, top_n, skip)
    df = (compute_features(prices)
          .merge(forward_returns(prices, horizons=horizons, label_end=end)[["stock_id", "date"] + [f"fwd_{h}" for h in horizons]],
                 on=["stock_id", "date"], validate="1:1")
          .merge(liq, on=["stock_id", "date"], validate="1:1"))
    df = df[(df["date"] >= start) & (df["date"] <= end) & df["member"]]
    froms = np.sort(picks["from"].unique())
    k = np.searchsorted(froms, df["date"].to_numpy(), side="right") - 1
    df = df[k >= 0].assign(**{"from": froms[k[k >= 0]]})
    x = df.merge(picks, on=["stock_id", "from"], validate="m:1")
    panel = x[x["date"] < x["until"]].drop(columns=["from", "until", "ranked_on"])
    panel = panel.sort_values(["date", "stock_id"]).reset_index(drop=True)
    assert not panel.duplicated(["date", "stock_id"]).any()
    market = pd.DatetimeIndex(sorted(prices.loc[(prices["date"] >= panel["date"].min()) & (prices["date"] <= end), "date"].unique()))
    assert pd.DatetimeIndex(sorted(panel["date"].unique())).equals(market), "panel sessions differ from market sessions"
    assert (picks["ranked_on"] < picks["from"]).all(), "selection uses same-day information"
    return panel


def load_or_build_panel(cache: str, dry_run: bool, synthetic: str, end, top_n: int, skip: int = 0) -> pd.DataFrame:
    """The panel through ``end``, cached (two-stage load on NSE data, as in ``universe.load_or_build_panel``)."""
    source = ("synthetic" if synthetic == "basic" else f"synthetic-{synthetic}") if dry_run else "nse"
    size = f"top{top_n}" if skip == 0 else f"rank{skip + 1}-{skip + top_n}"
    path = os.path.join(cache, f"final_panel_{source}_{size}_{pd.Timestamp(TRAIN_START):%Y%m%d}_{pd.Timestamp(end):%Y%m%d}_h{H}-20.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    if dry_run:
        prices, spells = universe.load_market(True, synthetic)[:2]
        prices = prices[universe.PRICE_COLS]
    else:
        light, spells = universe.load_prices(columns=["date", "stock_id", "turnover_inr"])
        ids = universe.select_universe(light, spells, end, top_n, skip)[0]["stock_id"].unique()
        del light
        prices, _ = universe.load_prices(stock_ids=ids)
    panel = build_panel(prices, spells, TRAIN_START, end, top_n, horizons=(H, 20), skip=skip)
    del prices
    os.makedirs(cache, exist_ok=True)
    panel.to_parquet(path, index=False)
    return panel


def build_top200(cache: str, dry_run: bool, synthetic: str, end) -> dict:
    """As ``pipeline4.load``'s data (top 200, inputs, sequences, hybrid inputs), through ``end``."""
    panel = load_or_build_panel(cache, dry_run, synthetic, end, TOP_N)
    x10 = tensors.add_inputs_and_target(panel, label=f"fwd_{H}")
    dd = tensors.attach_ids(tensors.pack_panel(panel, x10), panel)
    prices = universe.load_market(dry_run, synthetic, ohlcv=True, stock_ids=panel["stock_id"].unique())[0]
    ddseq = sequences.build_sequences(prices, dd, panel)
    del prices
    ddh = hybrid.hybrid_data(ddseq, dd)
    top100 = dd.pack(panel["sel_rank"].to_numpy() <= 100, fill=0).astype(bool)
    return dict(panel=panel, dd=dd, ddseq=ddseq, ddh=ddh, top100=top100)


def build_wide(cache: str, dry_run: bool, synthetic: str, end, sessions) -> tuple:
    """As ``wide.load_wide``, through ``end`` (its own cache name, so development's wide panel is untouched)."""
    source = ("synthetic" if synthetic == "basic" else f"synthetic-{synthetic}") if dry_run else "nse"
    path = os.path.join(cache, f"panel_{source}_wide{wide.WIDE_N}_{pd.Timestamp(TRAIN_START):%Y%m%d}_{pd.Timestamp(end):%Y%m%d}_h{H}-20.parquet")
    if os.path.exists(path):
        panel = pd.read_parquet(path)
    else:
        if dry_run:
            prices, spells = universe.load_market(True, synthetic)[:2]
            prices = prices[universe.PRICE_COLS]
        else:
            light, spells = universe.load_prices(columns=["date", "stock_id", "turnover_inr"])
            ids = universe.select_universe(light, spells, end, wide.WIDE_N)[0]["stock_id"].unique()
            del light
            prices, _ = universe.load_prices(stock_ids=ids)
        panel = build_panel(prices, spells, TRAIN_START, end, wide.WIDE_N, horizons=(H, 20))
        del prices
        os.makedirs(cache, exist_ok=True)
        panel.to_parquet(path, index=False)
    x = tensors.add_inputs_and_target(panel, label=f"fwd_{H}")
    dd = tensors.attach_ids(tensors.pack_panel(panel, x), panel)
    assert dd.sessions.equals(sessions), "wide and top-200 data must share sessions"
    prices = universe.load_market(dry_run, synthetic, ohlcv=True, stock_ids=panel["stock_id"].unique())[0]
    ddseq = sequences.build_sequences(prices, dd, panel)
    del prices
    return hybrid.hybrid_data(ddseq, dd), panel


def attention_inputs(D: dict, root: str, cache: str, dry_run: bool, synthetic: str) -> tuple[dict, pd.DataFrame, pd.DatetimeIndex]:
    """Lesson 5b's attention-v2 inputs rebuilt on the extended data (as ``pipeline4.load_attention_v2``)."""
    from nmg import attention, attention2, globalpeers
    dd, panel, ddh = D["dd"], D["panel"], D["ddh"]
    industry = universe.load_industries() if not dry_run else pd.Series("Synthetic", index=panel["stock_id"].unique())
    ind_codes, _ = pd.factorize(industry.dropna())
    codes = pd.Series(ind_codes, index=industry.dropna().index)
    industry_code = dd.pack(panel["stock_id"].map(codes).fillna(-1).to_numpy(), fill=-1).astype(int)
    group_code = attention2.group_codes(panel, dd, pd.read_csv(f"{root}/reference/business_groups.csv"))
    prices = universe.load_market(dry_run, synthetic, stock_ids=panel["stock_id"].unique())[0]
    sessions = pd.DatetimeIndex(sorted(prices["date"].unique()))
    sessions = sessions[sessions >= pd.Timestamp("2009-06-01")]
    rel = globalpeers.relative_wide(prices, panel, sessions)
    raw = globalpeers.synthetic(sessions) if dry_run else globalpeers.fetch(f"{cache}/global_yahoo.parquet")
    if not dry_run:
        assert raw.index.max() >= dd.sessions[-1] - pd.Timedelta(days=10), \
            f"the cached overseas data end on {raw.index.max():%Y-%m-%d}, before the holdout ends; stop and ask (deleting the cache would change lesson 5b's inputs)"
    m1, gval_s = globalpeers.moves(raw, sessions)
    inputs = dict(industry_code=industry_code, group_code=group_code, comove=globalpeers.comovement(rel, dd, panel),
                  gresp=globalpeers.to_slots(globalpeers.response(rel, m1), rel, dd),
                  gval=gval_s[rel.index.get_indexer(dd.sessions)], r=attention.relative_returns(ddh))
    assert (rel.index.get_indexer(dd.sessions) >= 0).all() and np.isfinite(inputs["gval"]).all()
    return inputs, prices, sessions


def checksum(*arrays) -> list:
    """Position-weighted sums: change when the data change (used in checkpoint folder names)."""
    out = []
    for a in arrays:
        a = np.nan_to_num(np.asarray(a, dtype="float64"))
        a = a.reshape(a.shape[0], a.shape[1], -1).sum(-1)
        w = (np.arange(a.shape[0])[:, None] % 97 + 1.0) * (np.arange(a.shape[1])[None, :] % 89 + 1.0) / 1e4
        out.append(round(float((a * w).sum()), 3))
    return out


def code_hash() -> str:
    """Hash of every module the holdout's numbers depend on (models, data, trading, statistics)."""
    import inspect as _i
    from imvf.research import costs as _costs, metrics as _imetrics
    from nmg import attention, attention2, evaluate, globalpeers, library, metrics, portfolio, trading9
    import nmg.final as _final
    mods = (hybrid, train, universe, tensors, sequences, library, metrics, wide, attention, attention2, trading9, evaluate,
            portfolio, globalpeers, _final, _costs, _imetrics)
    return hashlib.sha1("".join(_i.getsource(m) for m in mods).encode()).hexdigest()[:12]


def file_hash(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha1(fh.read()).hexdigest()[:12]


def check_development_unchanged(panel: pd.DataFrame, dev_path: str, dev_end) -> str:
    """The extended panel's development rows must equal the panel development used (same history, same universe):
    features, ids, ranks and traded value on every development date; the five-day label everywhere except the last
    sessions of the development period, whose labels were purged there."""
    if not os.path.exists(dev_path):
        return f"development panel {os.path.basename(dev_path)} not found: check skipped"
    dev = pd.read_parquet(dev_path)
    ext = panel[panel["date"] <= pd.Timestamp(dev_end)].reset_index(drop=True)
    assert len(dev) == len(ext) and (dev["date"].to_numpy() == ext["date"].to_numpy()).all() \
        and (dev["stock_id"].to_numpy() == ext["stock_id"].to_numpy()).all(), "the extended panel has different development rows"
    from imvf.research.features import FEATURES
    cols = [c for c in list(FEATURES) + ["sel_rank", "tv126"] if c in dev.columns]
    for c in cols:
        a, b = dev[c].to_numpy("float64"), ext[c].to_numpy("float64")
        assert np.allclose(a, b, equal_nan=True, rtol=1e-6, atol=1e-9), f"development history changed in {c}"
    last = np.sort(dev["date"].unique())[-10]
    keep = dev["date"] < last
    assert np.allclose(dev.loc[keep, f"fwd_{H}"], ext.loc[keep, f"fwd_{H}"], equal_nan=True), "development labels changed"
    return f"development history unchanged ({len(cols)} columns, {len(dev):,} rows)"


def fingerprint(settings: dict, years, *parts) -> str:
    from nmg import attention, attention2, library, metrics
    code = "".join(inspect.getsource(m) for m in (hybrid, train, universe, tensors, sequences, library, metrics, wide, attention, attention2))
    return hashlib.sha1(json.dumps([settings, list(years), train.HP_LESSON1, [list(p) if isinstance(p, (list, tuple)) else p for p in parts]],
                                   default=str).encode() + code.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------------------------------------------------
# the stack and its trading rule
# ---------------------------------------------------------------------------------------------------------------------
def stack(scores: list[np.ndarray], exists: np.ndarray) -> np.ndarray:
    """Equal-weighted mean of day-standardised scores, NaN where any model is missing, re-standardised."""
    from nmg.metrics import zscore_days
    zs = np.stack([zscore_days(s, exists) for s in scores])
    with np.errstate(all="ignore"):
        m = np.where(np.isfinite(zs).all(0), zs.mean(0), np.nan)
    return zscore_days(m, exists & np.isfinite(m))


def frozen_rule(runs: list[pd.DataFrame]) -> tuple[int, dict]:
    """The rule (index into ``trading9.GRID``) with the highest mean net excess over all development trading days."""
    from nmg.trading9 import GRID, net_excess
    means = [net_excess(r).mean() for r in runs]
    i = int(np.nanargmax(means))
    return i, dict(GRID[i])


# ---------------------------------------------------------------------------------------------------------------------
# robustness and power (development data only)
# ---------------------------------------------------------------------------------------------------------------------
def daily_pnl(p: pd.DataFrame) -> pd.Series:
    """Approximate daily return of the five staggered books: each day's cohort net excess divided by five."""
    from nmg.trading9 import net_excess
    return net_excess(p) / HOLD


def drawdown_stats(p: pd.DataFrame) -> dict:
    x = daily_pnl(p).dropna()
    cum = x.cumsum()
    by_year = x.groupby(x.index.year).sum()
    return {"max_drawdown": float((cum - cum.cummax()).min()), "worst_year": int(by_year.idxmin()),
            "worst_year_net_excess": float(by_year.min()), "positive_years": f"{int((by_year > 0).sum())}/{len(by_year)}"}


def book_beta(p: pd.DataFrame) -> float:
    """Beta of the long book's five-day returns to the universe's."""
    x, m = p["top"].to_numpy(), p["universe"].to_numpy()
    ok = np.isfinite(x) & np.isfinite(m)
    return float(np.cov(x[ok], m[ok])[0, 1] / np.var(m[ok], ddof=1))


def capacity(tv126: np.ndarray, exists: np.ndarray, days, names: int = 10, participation: float = 0.05, q: float = 0.10) -> float:
    """Rough capacity (rupees): each day one of the five books replaces positions of size AUM / (names x 5); requiring
    a new position to be at most ``participation`` of a stock's average daily traded value, at the ``q``-quantile of
    the universe's traded value (a conservative, less liquid name), gives AUM <= participation x names x 5 x tv."""
    v = np.where(exists[days], tv126[days], np.nan)
    return float(participation * names * HOLD * np.nanquantile(v, q))


def power(series: pd.Series, holdout_days: int, alpha: float, block: int = 60, n_boot: int = 2000, seed: int = 0) -> dict:
    """Detectable effect and the chance of confirming the development effect over ``holdout_days``.

    The standard error of the mean is estimated on development by a circular block bootstrap and scaled by
    sqrt(development days / holdout days); two-sided ``alpha``."""
    from scipy.stats import norm
    x = series.dropna().to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    ext = np.concatenate([x, x[:block]])
    means = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n, int(np.ceil(n / block)))
        means[i] = np.concatenate([ext[s:s + block] for s in starts])[:n].mean()
    se_h = means.std(ddof=1) * np.sqrt(n / holdout_days)
    z = norm.ppf(1 - alpha / 2)
    effect = x.mean()
    return {"dev_effect": float(effect), "se_holdout": float(se_h), "detectable_effect": float(z * se_h),
            "power_if_dev_effect_holds": float(norm.cdf(effect / se_h - z)),
            "power_if_half_holds": float(norm.cdf(effect / 2 / se_h - z))}


def deflated_sharpe(sr: float, n_obs: int, n_trials: int, sr_std: float, skew: float = 0.0, kurt: float = 3.0) -> float:
    """Bailey and López de Prado's deflated Sharpe ratio (per-period Sharpe ``sr``; ``sr_std`` the spread of the
    trials' Sharpe ratios): probability that the true Sharpe exceeds the maximum expected from ``n_trials`` noise trials."""
    from scipy.stats import norm
    g = 0.5772156649
    e_max = sr_std * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e)))
    return float(norm.cdf((sr - e_max) * np.sqrt(n_obs - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)))
