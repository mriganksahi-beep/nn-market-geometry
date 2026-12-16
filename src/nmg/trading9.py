"""Lesson 9: trade smarter.

Three ideas, one signal (the lesson 4c hybrid) and one reference portfolio (lesson 4b's buffer: enter the top 10%,
keep while in the top 30%, five staggered weekly books, costs by each stock's liquidity tercile):

    U1  uncertainty filter   the day's most uncertain third (where the five networks disagree most) may not be bought
    K1  learned no-trade band  72 rules (book size, keep band, stricter rules for the most expensive third), the best
                             on earlier years chosen each year
    K2  net-of-cost layer    the hybrid's final layer (43 weights) retrained to maximise a smooth portfolio's return
                             after costs, everything else frozen

``rule_portfolios`` generalises ``trading.buffered_portfolios`` and reproduces it exactly for the reference rule.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import torch

from imvf.research.costs import cost_per_side
from imvf.research.metrics import block_bootstrap_ci

from nmg.metrics import zscore_days
from nmg.portfolio import ANNUAL, HOLD
from nmg.tensors import DayData

REFERENCE = dict(enter=0.10, keep=0.30, keep_extra=0.0, enter_mult=1.0)
GRID = [dict(enter=e, keep=k, keep_extra=x, enter_mult=m)
        for e, k, x, m in itertools.product((0.05, 0.10, 0.15), (0.20, 0.30, 0.40, 0.50), (0.0, 0.10, 0.20), (1.0, 0.5))]


# ---------------------------------------------------------------------------------------------------------------------
# portfolios
# ---------------------------------------------------------------------------------------------------------------------
def _pick(order_ids: list, held, k: int, keep_n: dict, entry_ok: dict, n: int, enter_n: dict) -> set:
    """Held names still within their keep band are kept first (best first, at most k); the rest of the k places go to
    the best names not held that may be bought (allowed by ``entry_ok`` and, for expensive names under a strict rule,
    within their entry band)."""
    pos = {s: i for i, s in enumerate(order_ids)}
    if held is None:
        cands = [s for s in order_ids if entry_ok[s] and pos[s] < enter_n[s]]
        return set(cands[:k])
    kept = [s for s in order_ids if s in held and pos[s] < keep_n[s]][:k]
    ks = set(kept)
    fill = [s for s in order_ids if s not in ks and entry_ok[s] and pos[s] < enter_n[s]][: k - len(kept)]
    return ks | set(fill)


def rule_portfolios(dd: DayData, score: np.ndarray, fwd: np.ndarray, cost: np.ndarray, days, rule: dict = REFERENCE,
                    entry_ok: np.ndarray | None = None, min_names: int = 50) -> pd.DataFrame:
    """Weekly long and short books (five staggered copies) under a trading rule.

    rule: ``enter`` sets the book size (k = enter x names); a held name is kept while within the top ``keep``; free
    places go to the best names that may be bought, as in lesson 4b, so the book stays at k names. For the day's most
    expensive third of stocks (highest cost per side) the keep band is ``keep + keep_extra``, and with ``enter_mult``
    below 1 they may be bought only within the first ``k x enter_mult`` places (a skipped name's place goes to the next
    eligible name). ``entry_ok`` (D, N) bars names from being bought (held names are unaffected); their places also go
    to the next eligible names. With the reference rule and no ``entry_ok`` this is exactly
    ``trading.buffered_portfolios`` (tested).
    """
    days = np.asarray(days)
    ok_all = dd.exists & ~np.isnan(fwd)
    mid, top_cost = cost_per_side("mid"), np.nanmax(cost)
    rows, book = [], {}
    for j, d in enumerate(days):
        ok = ok_all[d] & ~np.isnan(score[d])
        if ok.sum() < min_names:
            continue
        idx = np.flatnonzero(ok)
        order = idx[np.argsort(-score[d, idx], kind="stable")]
        ids = dd.ids[d, order]
        n = len(idx)
        k = max(1, int(round(n * rule["enter"])))
        exp = cost[d, order] >= top_cost - 1e-12
        keep_n = {s: int(round(n * (rule["keep"] + (rule["keep_extra"] if e else 0.0)))) for s, e in zip(ids, exp)}
        strict = max(1, int(round(k * rule["enter_mult"]))) if rule["enter_mult"] < 1 else n
        enter_n = {s: (strict if e else n) for s, e in zip(ids, exp)}
        allow = {s: True for s in ids} if entry_ok is None else dict(zip(ids, entry_ok[d, order]))
        prev = book.get(days[j - HOLD]) if j >= HOLD else None
        ids_l = list(ids)
        top = _pick(ids_l, prev[0] if prev else None, k, keep_n, allow, n, enter_n)
        rev_enter = {s: v for s, v in enter_n.items()}
        bot = _pick(ids_l[::-1], prev[1] if prev else None, k, keep_n, allow, n, rev_enter)
        book[d] = (top, bot)
        slot_of = dict(zip(ids, order))
        day_cost = dict(zip(ids, cost[d, order]))
        r_top = np.mean([fwd[d, slot_of[s]] for s in top]) if top else np.nan
        r_bot = np.mean([fwd[d, slot_of[s]] for s in bot]) if bot else np.nan
        if prev is not None:
            def switch(now, before):
                return (sum(day_cost[s] for s in now - before) + sum(day_cost.get(s, mid) for s in before - now)) / k
            c_top, c_bot, turn = switch(top, prev[0]), switch(bot, prev[1]), len(top - prev[0]) / k
        else:
            c_top = c_bot = turn = np.nan
        rows.append({"date": dd.sessions[d], "top": r_top, "bottom": r_bot, "universe": np.nanmean(fwd[d, idx]),
                     "turnover": turn, "cost_top": c_top, "cost_bottom": c_bot, "names": len(top)})
    return pd.DataFrame(rows).set_index("date")


def net_excess(p: pd.DataFrame) -> pd.Series:
    """Daily long-only net excess (top − universe − cost), as in ``portfolio.summarize_portfolio``."""
    return p["top"] - p["universe"] - p["cost_top"].fillna(0)


def compare(a: pd.DataFrame, b: pd.DataFrame, alpha: float = 0.05, days=None) -> dict:
    """Annualised difference in net excess, a − b, on the dates both have (block-bootstrap interval)."""
    x, y = net_excess(a), net_excess(b)
    common = x.index.intersection(y.index)
    if days is not None:
        common = common.intersection(days)
    est, lo, hi = block_bootstrap_ci(x[common] - y[common], alpha=alpha)
    return {"diff": est * ANNUAL, "ci_low": lo * ANNUAL, "ci_high": hi * ANNUAL, "days": len(common)}


# ---------------------------------------------------------------------------------------------------------------------
# U1: disagreement between the networks
# ---------------------------------------------------------------------------------------------------------------------
def disagreement(seed_scores: dict, exists: np.ndarray) -> np.ndarray:
    """Standard deviation across networks of their day-standardised scores (NaN where no stock)."""
    z = np.stack([zscore_days(s, exists) for s in seed_scores.values()])
    with np.errstate(invalid="ignore"):
        return np.where(exists, np.nanstd(z, axis=0), np.nan)


def confident(u: np.ndarray, exists: np.ndarray, share: float = 1 / 3) -> np.ndarray:
    """True except for each day's ``share`` of stocks with the highest disagreement (days without scores: all True)."""
    out = np.ones(u.shape, bool)
    pct = pd.DataFrame(np.where(exists, u, np.nan)).rank(axis=1, pct=True).to_numpy()
    out[pct > 1 - share] = False
    return out


# ---------------------------------------------------------------------------------------------------------------------
# K1: the learned band
# ---------------------------------------------------------------------------------------------------------------------
def learn_band(runs: list[pd.DataFrame], years) -> tuple[pd.DataFrame, pd.DataFrame]:
    """For each test year after the first, the rule with the highest mean net excess over all earlier test years;
    returns the stitched portfolio (that rule's rows in that year) and the choices."""
    nets = [net_excess(r) for r in runs]
    picks, parts = [], []
    for y in list(years)[1:]:
        past = [n[n.index.year < y].mean() for n in nets]
        i = int(np.nanargmax(past))
        picks.append(dict(test_year=y, rule=i, **GRID[i], past_net_excess=past[i] * ANNUAL))
        parts.append(runs[i][runs[i].index.year == y])
    return pd.concat(parts), pd.DataFrame(picks)


# ---------------------------------------------------------------------------------------------------------------------
# K2: the final layer retrained on a smooth portfolio's return after costs
# ---------------------------------------------------------------------------------------------------------------------
HP_K2 = dict(lr=1e-3, max_steps=300, check_every=10, patience=5, temperature=0.10, top=0.90, clip=(0.01, 0.99))


def previous_slots(dd: DayData, lag: int = HOLD) -> np.ndarray:
    """(D, N) slot holding the same stock ``lag`` sessions earlier, or -1."""
    out = np.full((dd.D, dd.nmax), -1, "int64")
    for d in range(lag, dd.D):
        where = {s: j for j, s in enumerate(dd.ids[d - lag]) if s is not None}
        out[d] = [where.get(s, -1) if s is not None else -1 for s in dd.ids[d]]
    return out


def clipped_excess(dd: DayData, fwd: np.ndarray, clip=HP_K2["clip"]) -> np.ndarray:
    """Five-day returns clipped at each day's 1st and 99th percentiles, minus the day's mean (NaN where unknown)."""
    r = np.where(dd.exists, fwd, np.nan)
    with np.errstate(all="ignore"):
        lo, hi = np.nanquantile(r, clip[0], axis=1, keepdims=True), np.nanquantile(r, clip[1], axis=1, keepdims=True)
        r = np.clip(r, lo, hi)
        return r - np.nanmean(r, axis=1, keepdims=True)


class SmoothBook:
    """Differentiable stand-in for an equal-weighted top-10% book: weights ∝ sigmoid((z − q90) / temperature)."""

    def __init__(self, prof, exists, excess, cost, prev, hp=HP_K2, device="cpu"):
        t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
        self.P, self.E = t(prof), t(exists, torch.bool)
        self.R = t(np.nan_to_num(excess))
        self.L = t(exists & np.isfinite(excess), torch.bool)
        self.C, self.prev, self.hp = t(np.nan_to_num(cost)), t(prev, torch.long), hp

    def weights(self, head, days: torch.Tensor) -> torch.Tensor:
        s = head(self.P[days]).squeeze(-1)
        m = self.E[days]
        n = m.sum(1, keepdim=True).clamp(min=1)
        mu = (s * m).sum(1, keepdim=True) / n
        sd = (((s - mu) ** 2 * m).sum(1, keepdim=True) / n).sqrt() + 1e-6
        z = torch.where(m, (s - mu) / sd, torch.full_like(s, float("nan")))
        q = torch.nanquantile(z.detach(), self.hp["top"], dim=1, keepdim=True)
        g = torch.sigmoid((torch.nan_to_num(z, nan=-1e3) - q) / self.hp["temperature"]) * m
        return g / g.sum(1, keepdim=True).clamp(min=1e-9)

    def net(self, head, days) -> torch.Tensor:
        """Mean over ``days`` of: weights · excess return − Σ cost × |weights − weights 5 sessions earlier|.

        Simplifications (recorded in the plan): a stock that left the universe is not charged a sale, and a name with
        an unknown return still takes weight (its return counts as zero)."""
        days_np = np.asarray(days)
        allday = np.union1d(days_np, days_np - HOLD)                  # weights computed once per day
        pos = {d: i for i, d in enumerate(allday)}
        w_all = self.weights(head, torch.as_tensor(allday, dtype=torch.long, device=self.P.device))
        here = torch.as_tensor([pos[d] for d in days_np], dtype=torch.long, device=self.P.device)
        back = torch.as_tensor([pos[d - HOLD] for d in days_np], dtype=torch.long, device=self.P.device)
        w, w0 = w_all[here], w_all[back]
        days = torch.as_tensor(days_np, dtype=torch.long, device=self.P.device)
        pslot = self.prev[days]
        w_prev = torch.where(pslot >= 0, torch.gather(w0, 1, pslot.clamp(min=0)), torch.zeros_like(w))
        gross = (w * self.R[days] * self.L[days]).sum(1)
        cost = (self.C[days] * (w - w_prev).abs()).sum(1)
        return (gross - cost).mean()


def fit_head(head0: torch.nn.Linear, book: SmoothBook, train_days, val_days, seed: int, hp=HP_K2):
    """Retrain a copy of the final layer by maximising the smooth book's net excess; keep the best validation check
    (step 0, the unchanged layer, is a candidate). ``head0`` is never modified; the copy lives on the book's device."""
    import copy
    torch.manual_seed(seed)
    head = copy.deepcopy(head0).to(book.P.device)
    opt = torch.optim.Adam(head.parameters(), lr=hp["lr"])
    tr = np.asarray(train_days)
    tr = tr[tr >= HOLD]
    with torch.no_grad():
        best = float(book.net(head, val_days))
    best_state, best_step, wait, history = copy.deepcopy(head.state_dict()), 0, 0, [(0, best)]
    for step in range(1, hp["max_steps"] + 1):
        loss = -book.net(head, tr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % hp["check_every"] == 0:
            with torch.no_grad():
                v = float(book.net(head, val_days))
            history.append((step, v))
            if v > best:
                best, best_state, best_step, wait = v, copy.deepcopy(head.state_dict()), step, 0
            else:
                wait += 1
                if wait >= hp["patience"]:
                    break
    head.load_state_dict(best_state)
    return head, best_step, history


def checksum(*arrays) -> list:
    """Position-weighted sums of arrays (returns, costs): they change if the data are refreshed."""
    out = []
    for a in arrays:
        a = np.nan_to_num(np.asarray(a, dtype="float64"))
        w = (np.arange(a.shape[0])[:, None] % 97 + 1.0) * (np.arange(a.shape[1])[None, :] % 89 + 1.0) / 1e4
        out.append(round(float((a * w).sum()), 4))
    return out
