"""Lesson 5b: smarter relations. Lesson 5's relational layer with three additions (docs/PLAN.md, 14 December 2026):

    co-movement  now from 250 sessions of returns relative to the universe (59 days was mostly estimation noise)
    lead-lag     unchanged (last 59 days, lags 1-5)
    industry     unchanged (same NSE industry; a stock without a label hears itself)
    group        NEW: same Indian business group (Tata, Adani, Bajaj, ...; a stock outside any listed group hears itself)
    global       NEW: overseas series as speakers. A stock's link to a series is how its relative return has followed that
                 series' previous-night move over its last 250 sessions; each stock keeps its 3 strongest links (by
                 absolute correlation), re-weighted by a learned profile match, and hears the sign-adjusted average of
                 those series' recent moves ("crude rose last week, and I usually fall when crude rises").

Score = hybrid score + linear head on [four stock heads' reports ; own values ; global report]; the head starts at zero.
**Twin**: every stock head hears only the stock itself, and the global head hears nothing.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from nmg.attention import HP_RELATIONAL, LAGS, _unit, encode, relative_returns
from nmg.metrics import zscore_days

STOCK_HEADS = ("co-movement", "lead-lag", "industry", "group")
K_PEERS, K_GLOBAL = 15, 3


class RelX2:
    def __init__(self, t: dict):
        self.t = t

    def __getitem__(self, days):
        out = {k: v[days] for k, v in self.t.items()}
        out["comove"] = out["comove"].float()
        return out


class RelData2:
    """Inputs per (day, slot) for the v2 layer; ``torch`` returns (RelX2, Y, labelled) for the training loop."""

    def __init__(self, ddh, base, profile, industry_code, group_code, comove, gresp, gval, r=None):
        r = relative_returns(ddh) if r is None else r
        r5 = r[..., -5:].sum(-1)
        r5 = np.nan_to_num(zscore_days(np.where(ddh.exists, r5, np.nan), ddh.exists)) / 4
        self.arrays = dict(base=np.nan_to_num(base), profile=profile, r=r,
                           value=np.concatenate([ddh.X, r5[..., None].astype("float32")], -1),
                           present=ddh.exists, industry=industry_code.astype("int64"), group=group_code.astype("int64"),
                           comove=comove, gresp=gresp, gval=gval)
        self.Y, self.labelled, self.exists, self.sessions, self.D, self.nmax = ddh.Y, ddh.labelled, ddh.exists, ddh.sessions, ddh.D, ddh.nmax
        self.n_values, self.n_profile = self.arrays["value"].shape[-1], profile.shape[-1]
        self.n_global, self.n_moves = gresp.shape[-1], gval.shape[-1]
        self._cache = {}

    def fill(self, days, values) -> np.ndarray:
        out = np.full((self.D, self.nmax), np.nan, "float32")
        out[np.asarray(days)] = values
        return out

    def torch(self, device: str):
        if device not in self._cache:
            self._cache[device] = (RelX2({k: torch.tensor(v, device=device) for k, v in self.arrays.items()}),
                                   torch.tensor(self.Y, device=device), torch.tensor(self.labelled, device=device))
        return self._cache[device]


def stock_channels(x) -> list[torch.Tensor]:
    """Four (B, N, N) link strengths, row i = stock i."""
    r = x["r"]
    lead = torch.zeros_like(x["comove"])
    for l in LAGS:
        lead = lead + _unit(r[..., l:]) @ _unit(r[..., :-l]).transpose(1, 2)
    lead = lead / len(LAGS)
    def same(code):
        return ((code[:, :, None] == code[:, None, :]) & (code[:, :, None] >= 0)).float()
    return [x["comove"], lead, same(x["industry"]), same(x["group"])]


class RelationalAttentionV2(nn.Module):
    def __init__(self, n_profile: int, n_values: int, n_global: int, n_moves: int, d: int = 8, dropout: float = 0.2,
                 self_only: bool = False, start_scale: float = 4.0):
        super().__init__()
        self.self_only = self_only
        self.log_scale = nn.Parameter(torch.full((len(STOCK_HEADS) + 1,), float(np.log(start_scale))))
        self.q = nn.ModuleList(nn.Linear(n_profile, d, bias=False) for _ in range(len(STOCK_HEADS) + 1))
        self.k = nn.ModuleList(nn.Linear(n_profile, d, bias=False) for _ in STOCK_HEADS)
        self.k_global = nn.Parameter(torch.zeros(n_global, d))                # one learned key per overseas series
        for lin in self.q:
            nn.init.normal_(lin.weight, std=0.01)
        for lin in self.k:
            nn.init.zeros_(lin.weight)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear((len(STOCK_HEADS) + 1) * n_values + n_moves, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def attention(self, x):
        """Four (B, N, N) stock-head weight matrices and one (B, N, G) global weight matrix."""
        present, p = x["present"], x["profile"]
        B, N = present.shape
        eye = torch.eye(N, dtype=torch.bool, device=present.device)[None]
        if self.self_only:
            return [eye.expand(B, N, N).float() for _ in STOCK_HEADS], torch.zeros(B, N, x["gresp"].shape[-1], device=present.device)
        allowed = present[:, None, :] & present[:, :, None] & ~eye
        out = []
        for h, (name, ch) in enumerate(zip(STOCK_HEADS, stock_channels(x))):
            logits = self.log_scale[h].exp() * ch + self.q[h](p) @ self.k[h](p).transpose(1, 2)
            ok = allowed & (ch > 0) if name in ("industry", "group") else allowed
            logits = logits.masked_fill(~ok, float("-inf"))
            kth = logits.topk(min(K_PEERS, N - 1), dim=-1).values[..., -1:]
            a = torch.nan_to_num(torch.softmax(logits.masked_fill(logits < kth, float("-inf")), dim=-1))
            lonely = (a.sum(-1, keepdim=True) == 0).float()
            out.append(a + lonely * eye.float())
        g = x["gresp"]                                                         # (B, N, G) signed responses
        glog = self.log_scale[-1].exp() * g.abs() + self.q[-1](p) @ self.k_global.T
        kth = glog.topk(min(K_GLOBAL, g.shape[-1]), dim=-1).values[..., -1:]
        ga = torch.softmax(glog.masked_fill(glog < kth, float("-inf")), dim=-1) * present[..., None]
        return out, ga

    def forward(self, x, return_attention: bool = False):
        v = x["value"]
        a, ga = self.attention(x)
        heard = [w @ v for w in a]
        signed = ga * torch.sign(x["gresp"])                                   # follow or fade each series by its sign
        global_report = signed @ x["gval"]                                     # (B, N, 3) its series' recent moves
        score = x["base"] + self.head(self.drop(torch.cat(heard + [v, global_report], dim=-1))).squeeze(-1)
        return (score, (a, ga)) if return_attention else score


def run(ddh, hybrids: dict, inputs: dict, test_years, seeds, h: int, train_start, device: str,
        checkpoint: str | None = None, verbose: bool = True) -> dict:
    """One v2 attention layer and one v2 twin per frozen hybrid; as ``attention.run``. ``inputs``: industry_code,
    group_code, comove, gresp, gval, r."""
    from nmg import train
    out = {k: [np.full((ddh.D, ddh.nmax), np.nan, "float32"), {}, []] for k in ("attn", "twin")}
    for year in test_years:
        tr, va, te = train.fold_days(ddh, year, h, train_start)
        preds = {"attn": [], "twin": []}
        for seed in seeds:
            base, prof = encode(hybrids[(year, seed)], ddh, device, days=np.r_[tr, va, te])
            rd = RelData2(ddh, base, prof, **inputs)
            for tag in ("attn", "twin"):
                make = lambda: RelationalAttentionV2(rd.n_profile, rd.n_values, rd.n_global, rd.n_moves,
                                                     dropout=HP_RELATIONAL["dropout"], self_only=tag == "twin")
                path = None if checkpoint is None else f"{checkpoint}/{tag}_{year}_seed{seed}.pt"
                if path and os.path.exists(path):
                    model = make().to(device)
                    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["state"])
                else:
                    model, hst = train.fit(make, rd, tr, seed, HP_RELATIONAL, device, HP_RELATIONAL["max_epochs"],
                                           val_days=va, early_stop=True, patience=HP_RELATIONAL["patience"])
                    start = make().to(device)
                    if train.mean_ic(rd, va, train.predict(start, rd, va, device)) >= train.mean_ic(rd, va, train.predict(model, rd, va, device)):
                        model = start
                    out[tag][2].append(hst.assign(year=year, seed=seed, model=tag))
                    if path:
                        os.makedirs(checkpoint, exist_ok=True)
                        torch.save({"state": model.state_dict()}, path + ".tmp")
                        os.replace(path + ".tmp", path)
                out[tag][1][(year, seed)] = model
                preds[tag].append(zscore_days(train.predict(model, rd, te, device), ddh.exists[te]))
            del rd
            if device == "cuda":
                torch.cuda.empty_cache()
        for tag in ("attn", "twin"):
            out[tag][0][te] = np.nanmean(preds[tag], axis=0)
        if verbose:
            print(f"v2 relational layers {year}: {len(seeds)} attention + {len(seeds)} twins")
    return {k: (v[0], v[1], pd.concat(v[2]) if v[2] else pd.DataFrame()) for k, v in out.items()}


def group_codes(panel: pd.DataFrame, dd, groups: pd.DataFrame) -> np.ndarray:
    """(D, N) business-group code per stock-day (-1: not in a listed group, or before the group took control)."""
    g = groups.copy()
    g["code"] = pd.factorize(g["group"])[0]
    g["from"] = pd.to_datetime(g["from"]).fillna(pd.Timestamp("1900-01-01"))
    m = panel[["stock_id", "date"]].merge(g[["stock_id", "code", "from"]], on="stock_id", how="left")
    code = np.where(m["code"].notna() & (m["date"] >= m["from"]), m["code"], -1).astype(int)
    return dd.pack(code.astype(float), fill=-1).astype(int)
