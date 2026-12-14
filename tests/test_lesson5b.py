"""Lesson 5b: overseas data never leaks forward, the relationship inputs are what they claim, the twin hears nothing."""
import numpy as np
import pandas as pd
import torch

from nmg import attention2, globalpeers


def test_global_moves_use_only_closes_dated_before_the_session():
    days = pd.bdate_range("2019-01-01", "2020-12-31")
    raw = pd.DataFrame({"A": np.exp(np.random.default_rng(0).normal(0, 0.01, len(days)).cumsum())}, index=days)
    sessions = days[days >= "2019-03-01"][::2]                           # Indian sessions on a different calendar
    m1, _ = globalpeers.moves(raw, sessions)
    for i in (5, 50, 200):
        t, t0 = sessions[i], sessions[i - 1]
        last, prev = raw.loc[raw.index < t, "A"].iloc[-1], raw.loc[raw.index < t0, "A"].iloc[-1]
        assert np.isclose(m1["A"].iloc[i], np.log(last / prev))
    # changing the close dated on the session itself cannot change that session's move
    raw2 = raw.copy(); raw2.loc[sessions[50], "A"] *= 2
    assert np.isclose(globalpeers.moves(raw2, sessions)[0]["A"].iloc[50], m1["A"].iloc[50])


def test_rolling_correlation_matches_numpy():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(300, 3)), rng.normal(size=(300, 2))
    x[:, 0] += y[:, 1]
    c = globalpeers._rolling_corr(x, y, 250)
    np.testing.assert_allclose(c[-1, 0, 1], np.corrcoef(x[-250:, 0], y[-250:, 1])[0, 1], atol=1e-10)
    assert np.isnan(c[248]).all() and np.isfinite(c[249]).all()


def test_group_codes_respect_the_date_control_changed():
    panel = pd.DataFrame({"stock_id": ["ACC", "ACC", "ADANIENT", "TCS"], "date": pd.to_datetime(["2022-09-15", "2022-09-16", "2022-09-15", "2022-09-15"])})
    groups = pd.DataFrame({"stock_id": ["ADANIENT", "ACC", "TCS"], "group": ["Adani", "Adani", "Tata"], "from": ["", "2022-09-16", ""]})
    class DD:                                                            # minimal packing stand-in
        def pack(self, v, fill=0):
            return np.asarray(v)
    code = attention2.group_codes(panel, DD(), groups)
    assert code[0] == -1 and code[1] == code[2] >= 0 and code[3] not in (-1, code[2])


def _x(B=2, N=20, G=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(base=torch.randn(B, N, generator=g), profile=torch.randn(B, N, 42, generator=g), r=torch.randn(B, N, 59, generator=g),
                value=torch.randn(B, N, 11, generator=g) * 0.3, present=torch.ones(B, N, dtype=torch.bool),
                industry=torch.randint(0, 3, (B, N), generator=g), group=torch.randint(-1, 2, (B, N), generator=g),
                comove=torch.rand(B, N, N, generator=g) * 2 - 1, gresp=torch.rand(B, N, G, generator=g) * 2 - 1,
                gval=torch.randn(B, G, 3, generator=g))


def test_v2_starts_at_hybrid_twin_hears_nothing_and_global_keeps_three():
    x = _x()
    for so in (False, True):
        assert torch.equal(attention2.RelationalAttentionV2(42, 11, 5, 3, self_only=so).eval()(x), x["base"])
    m = attention2.RelationalAttentionV2(42, 11, 5, 3).eval()
    with torch.no_grad():
        a, ga = m.attention(x)
    assert torch.all((ga > 0).sum(-1) <= 3) and torch.allclose(ga.sum(-1), torch.ones(2, 20))
    same = x["group"][:, :, None] == x["group"][:, None, :]
    assert torch.all(a[3][~same] == 0)                                   # group head stays in group
    twin = attention2.RelationalAttentionV2(42, 11, 5, 3, self_only=True).eval()
    with torch.no_grad():
        twin.head.weight.normal_()
        x2 = {k: v.clone() for k, v in x.items()}
        x2["gval"] += 1.0; x2["value"][:, 3] += 1.0
        others = torch.arange(20) != 3
        assert torch.allclose(twin(x)[:, others], twin(x2)[:, others])  # no overseas or other-stock information
