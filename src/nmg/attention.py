"""Lesson 5: does information from other stocks help rank a stock? Relational attention on top of the hybrid.

Design, and why (the dry run in docs/PLAN.md showed that attention learned from scratch never becomes selective):

1. **Start from the best model.** Each test year's trained lesson 4c hybrid is frozen. It supplies every stock's
   score and its 42-number profile (GRU memory joined with the ten features). The new layer starts from exactly
   the hybrid's score and learns only a correction, from what each stock's peers say.

2. **Three relationship channels, each its own head**, built from the stocks' last 59 daily returns relative to
   the day's universe (each stock's returns centred and scaled to unit length: a point on a sphere):
     co-movement  corr(i, j): stocks that move with me (the cosine on lesson 3's sphere)
     lead-lag     mean over lags 1-5 of corr(my returns today, j's returns l days earlier): who has been moving first
     industry     same NSE industry (today's labels; stocks without a label have no industry links)
   In each head, a stock's link to stock j scores  s_h x channel_h(i, j) + (learned profile match, starting at 0);
   each stock keeps its 15 strongest links (never itself) and weights them by softmax. In the industry head all
   same-industry links start equal, so until the profile match learns to separate them every same-industry peer is
   kept; a stock with no industry label (or alone in its industry) hears itself, so its report is its own values.

3. **Peers report their checklists.** Each head returns the attention-weighted average of its peers' values: the ten
   ranked features plus each peer's last-5-day relative return. Score = hybrid score (standardised)
   + w . [co-movement peers ; leaders ; industry peers ; own values]. The output weights start at zero, so training
   begins exactly at the hybrid. After training the weights read directly: "a stock whose leaders rose last week
   scores higher by ...".

**Twin**: the same network in which every head may only attend to the stock itself, so each head returns the stock's
own values: identical parameters and inputs, no information from other stocks.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from nmg.metrics import zscore_days

LAGS = (1, 2, 3, 4, 5)
CHANNELS = ("co-movement", "lead-lag", "industry")


def relative_returns(ddh) -> np.ndarray:
    """(D, N, 59): each stock's last 59 daily log returns, minus that day's average across the universe."""
    logc = ddh.bars[:, 0][ddh.index]                                     # (D, N, 60) log adjusted close, oldest first
    r = np.diff(logc, axis=-1)
    ok = (ddh.valid & ddh.exists)[..., None]
    n = ok.sum(1, keepdims=True).clip(min=1)
    mean = np.where(ok, r, 0).sum(1, keepdims=True) / n
    return np.where(ok, r - mean, 0.0).astype("float32")


def encode(model, ddh, device: str, days=None, batch: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Run a frozen lesson 4c hybrid over ``days`` (default all): its standardised score (D, N) and 42-number profile
    (D, N, 42); other days are left at zero."""
    X = ddh.torch(device)[0]
    model = model.eval()
    D, N = ddh.D, ddh.nmax
    days = np.arange(D) if days is None else np.asarray(days)
    score, prof = np.zeros((D, N), "float32"), np.zeros((D, N, model.hidden + ddh.F), "float32")
    with torch.no_grad():
        for b in range(0, len(days), batch):
            ds = days[b:b + batch]
            bars, feats = X[torch.as_tensor(ds, device=device)]
            B = bars.shape[0]
            _, h = model.gru(bars.reshape(B * N, 60, -1))
            joined = torch.cat([h[-1].reshape(B, N, model.hidden), feats], dim=-1)
            score[ds] = model.head(joined).squeeze(-1).cpu().numpy()
            prof[ds] = joined.cpu().numpy()
    return zscore_days(np.where(ddh.exists, score, np.nan), ddh.exists).astype("float32"), prof


class RelX:
    def __init__(self, t: dict):
        self.t = t

    def __getitem__(self, days):
        return {k: v[days] for k, v in self.t.items()}


class RelData:
    """Everything the relational layer needs, per (day, slot); ``torch`` returns (RelX, Y, labelled) for the training loop."""

    def __init__(self, ddh, base, profile, industry_code, r=None):
        r = relative_returns(ddh) if r is None else r
        r5 = r[..., -5:].sum(-1)                                             # last 5 days' return relative to the universe
        r5 = np.nan_to_num(zscore_days(np.where(ddh.exists, r5, np.nan), ddh.exists)) / 4  # on the ranks' scale
        self.arrays = dict(base=np.nan_to_num(base), profile=profile, r=r,
                           value=np.concatenate([ddh.X, r5[..., None].astype("float32")], -1),
                           present=ddh.exists, industry=industry_code.astype("int64"))
        self.Y, self.labelled, self.exists, self.sessions, self.D, self.nmax = ddh.Y, ddh.labelled, ddh.exists, ddh.sessions, ddh.D, ddh.nmax
        self.n_values = self.arrays["value"].shape[-1]
        self.n_profile = profile.shape[-1]
        self._cache = {}

    def fill(self, days, values) -> np.ndarray:
        out = np.full((self.D, self.nmax), np.nan, "float32")
        out[np.asarray(days)] = values
        return out

    def torch(self, device: str):
        if device not in self._cache:
            self._cache[device] = (RelX({k: torch.tensor(v, device=device) for k, v in self.arrays.items()}),
                                   torch.tensor(self.Y, device=device), torch.tensor(self.labelled, device=device))
        return self._cache[device]


def _unit(x):
    x = x - x.mean(-1, keepdim=True)
    return x / (x.norm(dim=-1, keepdim=True) + 1e-8)


def channels(r: torch.Tensor, industry: torch.Tensor) -> list[torch.Tensor]:
    """(B, N, 59) relative returns, (B, N) industry codes -> three (B, N, N) link strengths, row i = stock i."""
    u = _unit(r)
    co = u @ u.transpose(1, 2)
    lead = torch.zeros_like(co)
    for l in LAGS:
        mine, theirs = _unit(r[..., l:]), _unit(r[..., :-l])           # my returns today vs j's l days earlier
        lead = lead + mine @ theirs.transpose(1, 2)
    lead = lead / len(LAGS)
    same = (industry[:, :, None] == industry[:, None, :]) & (industry[:, :, None] >= 0)
    return [co, lead, same.float()]


class RelationalAttention(nn.Module):
    def __init__(self, n_profile: int, n_values: int, k_peers: int = 15, d: int = 8, dropout: float = 0.2,
                 self_only: bool = False, start_scale: float = 4.0):
        super().__init__()
        self.k_peers, self.self_only = k_peers, self_only
        self.log_scale = nn.Parameter(torch.full((len(CHANNELS),), float(np.log(start_scale))))
        self.q = nn.ModuleList(nn.Linear(n_profile, d, bias=False) for _ in CHANNELS)
        self.k = nn.ModuleList(nn.Linear(n_profile, d, bias=False) for _ in CHANNELS)
        for lin in self.q:
            nn.init.normal_(lin.weight, std=0.01)                        # small, so the match can learn ...
        for lin in self.k:
            nn.init.zeros_(lin.weight)                                   # ... while starting at exactly 0 (pure channel)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear((len(CHANNELS) + 1) * n_values, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)                                   # starts exactly at the hybrid's score

    def attention(self, x) -> list[torch.Tensor]:
        """One (B, N, N) weight matrix per channel (rows sum to 1 over each present stock's 15 strongest links)."""
        present, p = x["present"], x["profile"]
        B, N = present.shape
        eye = torch.eye(N, dtype=torch.bool, device=present.device)[None]
        allowed = present[:, None, :] & present[:, :, None] & ~eye
        if self.self_only:
            return [eye.expand(B, N, N).float() for _ in CHANNELS]
        out = []
        for h, ch in enumerate(channels(x["r"], x["industry"])):
            logits = self.log_scale[h].exp() * ch + self.q[h](p) @ self.k[h](p).transpose(1, 2)
            ok = allowed & (ch > 0) if CHANNELS[h] == "industry" else allowed
            logits = logits.masked_fill(~ok, float("-inf"))
            k = min(self.k_peers, N - 1)
            kth = logits.topk(k, dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
            a = torch.nan_to_num(torch.softmax(logits, dim=-1))
            # a stock with no allowed link (no industry label, or alone in its industry) hears itself, so its report is
            # its own values: an empty report would mark "has no label", which depends on the future (today's labels)
            lonely = (a.sum(-1, keepdim=True) == 0).float()
            out.append(a + lonely * eye.float())
        return out

    def forward(self, x, return_attention: bool = False):
        v = x["value"]
        a = self.attention(x)
        heard = [w @ v for w in a]                                        # what each channel's peers report
        score = x["base"] + self.head(self.drop(torch.cat(heard + [v], dim=-1))).squeeze(-1)
        return (score, a) if return_attention else score


HP_RELATIONAL = dict(lr=1e-2, weight_decay=1e-3, batch_days=16, max_epochs=20, patience=8, dropout=0.2)


def run(ddh, hybrids: dict, industry_code: np.ndarray, test_years, seeds, h: int, train_start, device: str,
        checkpoint: str | None = None, verbose: bool = True) -> dict:
    """One attention layer and one twin per frozen hybrid (test year, seed). Returns {"attn": ..., "twin": ...}, each
    (scores (D, N), models, histories).

    Each layer trains on the hybrid's own training days with early stopping on the year's validation block (which the
    hybrid never trained on), then scores the test year. A year's five layers are standardised and averaged.
    """
    import os
    import pandas as pd
    from nmg import train
    out = {k: [np.full((ddh.D, ddh.nmax), np.nan, "float32"), {}, []] for k in ("attn", "twin")}
    r_all = relative_returns(ddh)
    for year in test_years:
        tr, va, te = train.fold_days(ddh, year, h, train_start)
        preds = {"attn": [], "twin": []}
        for seed in seeds:
            base, prof = encode(hybrids[(year, seed)], ddh, device, days=np.r_[tr, va, te])
            rd = RelData(ddh, base, prof, industry_code, r=r_all)
            for tag in ("attn", "twin"):
                make = lambda: RelationalAttention(rd.n_profile, rd.n_values, dropout=HP_RELATIONAL["dropout"], self_only=tag == "twin")
                path = None if checkpoint is None else f"{checkpoint}/{tag}_{year}_seed{seed}.pt"
                if path and os.path.exists(path):
                    model = make().to(device)
                    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["state"])
                else:
                    model, hst = train.fit(make, rd, tr, seed, HP_RELATIONAL, device, HP_RELATIONAL["max_epochs"],
                                           val_days=va, early_stop=True, patience=HP_RELATIONAL["patience"])
                    # early stopping compares epochs 1+; the untrained layer (exactly the hybrid) is also a candidate,
                    # so a layer that only hurts on the validation block falls back to the hybrid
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
            print(f"relational layers {year}: {len(seeds)} attention + {len(seeds)} twins")
    return {k: (v[0], v[1], pd.concat(v[2]) if v[2] else pd.DataFrame()) for k, v in out.items()}
