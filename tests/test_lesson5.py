"""Lesson 5: the relationship channels measure what they claim, the layer starts at the hybrid, the twin hears no one."""
import numpy as np
import torch
import pytest

from nmg import attention


def test_comovement_is_correlation_and_leadlag_finds_a_leader():
    g = torch.Generator().manual_seed(0)
    r = torch.randn(1, 4, 59, generator=g)
    r[0, 1, 2:] = r[0, 0, :-2] + 0.1 * torch.randn(57, generator=g)      # stock 1 follows stock 0 two days later
    co, lead, _ = attention.channels(r, torch.zeros(1, 4, dtype=torch.long))
    want = np.corrcoef(r[0].numpy())
    np.testing.assert_allclose(co[0].numpy(), want, atol=1e-5)
    assert lead[0, 1, 0] > 0.15 and lead[0, 1, 0] > 3 * abs(lead[0, 0, 1])   # 0 leads 1, not the reverse


def _batch(B=2, N=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(base=torch.randn(B, N, generator=g), profile=torch.randn(B, N, 42, generator=g),
                r=torch.randn(B, N, 59, generator=g), value=torch.randn(B, N, 11, generator=g) * 0.3,
                present=torch.ones(B, N, dtype=torch.bool), industry=torch.randint(0, 4, (B, N), generator=g))


def test_layer_starts_exactly_at_the_hybrid_score():
    x = _batch()
    for so in (False, True):
        m = attention.RelationalAttention(42, 11, self_only=so).eval()
        assert torch.equal(m(x), x["base"])


def test_attention_rows_are_15_peers_never_self_and_industry_stays_in_industry():
    x = _batch()
    x["present"][0, -3:] = False
    m = attention.RelationalAttention(42, 11).eval()
    with torch.no_grad():
        A = m.attention(x)
    for h, a in enumerate(A):
        diag = torch.diagonal(a, dim1=1, dim2=2)
        lonely = diag == 1
        assert torch.all((diag == 0) | lonely)                           # a stock hears itself only if it has no peers
        assert torch.all(a[0][:-3, -3:] == 0)                            # absent stocks are never heard
        nz = (a > 0).sum(-1)[x["present"]]
        assert nz.max() <= 15 or attention.CHANNELS[h] == "industry"
        rows = a.sum(-1)[x["present"]]
        assert torch.allclose(rows[rows > 0], torch.ones_like(rows[rows > 0]), atol=1e-5)
    ind = x["industry"]
    same = ind[:, :, None] == ind[:, None, :]
    assert torch.all(A[2][~same] == 0)


def test_twin_hears_only_itself():
    x = _batch()
    m = attention.RelationalAttention(42, 11, self_only=True).eval()
    with torch.no_grad():
        for a in m.attention(x):
            assert torch.equal(a[0], torch.eye(30))
    # changing another stock's values cannot move a twin's score, but can move an attention layer's
    m_att = attention.RelationalAttention(42, 11).eval()
    with torch.no_grad():
        for mod in (m, m_att):
            mod.head.weight.normal_(0, 1)
        x2 = {k: v.clone() for k, v in x.items()}
        x2["value"][:, 5] += 1.0
        others = torch.arange(30) != 5
        assert torch.allclose(m(x)[:, others], m(x2)[:, others])
        assert not torch.allclose(m_att(x)[:, others], m_att(x2)[:, others])


def test_profile_match_learns_and_unlabelled_stocks_hear_themselves():
    from nmg.metrics import ic_loss
    x = _batch()
    x["industry"][0, 0] = -1                                             # no label
    m = attention.RelationalAttention(42, 11)
    with torch.no_grad():
        m.head.weight.normal_(0, 1)
    y = torch.randn(2, 30)
    ic_loss(m(x), y, torch.ones(2, 30, dtype=torch.bool)).backward()
    assert all(k.weight.grad.abs().sum() > 0 for k in m.k)               # the match is not a gradient dead end
    with torch.no_grad():
        A = m.attention(x)
    assert A[2][0, 0, 0] == 1                                            # unlabelled: industry head hears itself


def test_news_spread_market_puts_news_in_leaders_first():
    from nmg import synthetic
    prices, _, ind = synthetic.make_news_spread(n_stocks=24, n_sectors=4, end="2010-06-30", seed=0)
    w = prices.pivot(index="date", columns="stock_id", values="ret")
    sec0 = [c for c in w.columns if ind[c] == "Sector0"]
    leaders, followers = w[sec0[:3]].mean(1), w[sec0[3:]].mean(1)
    lagged = np.corrcoef(leaders.rolling(5).mean().shift(1).dropna(), followers.iloc[5:])[0, 1]
    assert lagged > 0.2                                                  # followers trail their leaders
