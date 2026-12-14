"""Lesson 6: the gate learns regime-dependent trust when the state reveals the regime, and nothing when it does not;
the track record uses only completed outcomes; the twin and placebo are what they claim."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nmg import gating
from nmg.metrics import daily_ic


def _market(informative: bool, seed=0, D=1300, N=100):
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range("2016-01-01", periods=D)
    regime = (np.sin(np.arange(D) / 40) > 0)                             # long calm and stressed spells
    truth = rng.standard_normal((D, N))
    noise = lambda: rng.standard_normal((D, N))
    e1 = np.where(regime[:, None], truth + 3 * noise(), noise())        # works only in regime 1
    e2 = np.where(~regime[:, None], truth + 3 * noise(), noise())       # works only in regime 0
    Y = truth + 2 * noise()
    dd = SimpleNamespace(sessions=sessions, D=D, nmax=N, exists=np.ones((D, N), bool), labelled=np.ones((D, N), bool), Y=Y)
    sig = regime if informative else (rng.random(D) > 0.5)
    state = pd.DataFrame({"s": np.where(sig, 1.0, -1.0), "noise": rng.standard_normal(D)}, index=sessions)
    return dd, state, {"e1": e1, "e2": e2}


@pytest.mark.parametrize("informative", [True, False])
def test_gate_beats_twin_only_when_the_state_reveals_the_regime(informative):
    dd, state, experts = _market(informative)
    years = (2018, 2019, 2020)
    days = np.flatnonzero(dd.sessions.year.isin(years))
    ic = {}
    for mode in ("gate", "twin"):
        s, w, _ = gating.walk_forward(dd, state, experts, years, seeds=(0,), mode=mode)
        ic[mode] = daily_ic(s, dd.Y, dd.labelled, dd.sessions, days=days).mean()
    if informative:
        assert ic["gate"] > ic["twin"] + 0.03
    else:
        assert abs(ic["gate"] - ic["twin"]) < 0.01


def test_twin_ignores_the_state_and_placebo_breaks_the_link():
    dd, state, experts = _market(True)
    years = (2018, 2019)
    _, w_twin, _ = gating.walk_forward(dd, state, experts, years, seeds=(0,), mode="twin")
    w = w_twin.dropna()
    assert (w.std() < 1e-6).all()                                        # one fixed blend every day
    days = np.flatnonzero(dd.sessions.year.isin(years))
    s_g, _, _ = gating.walk_forward(dd, state, experts, years, seeds=(0,), mode="gate")
    s_p, _, _ = gating.walk_forward(dd, state, experts, years, seeds=(0,), mode="placebo")
    ic = lambda s: daily_ic(s, dd.Y, dd.labelled, dd.sessions, days=days).mean()
    assert ic(s_g) > ic(s_p) + 0.03


def test_track_record_uses_only_completed_outcomes():
    dd, _, experts = _market(True)
    days = np.arange(dd.D)
    base = gating.track_record(dd, {"e1": experts["e1"]}, days)
    Y2 = dd.Y.copy(); Y2[500:] = np.random.default_rng(9).standard_normal(Y2[500:].shape)
    dd2 = SimpleNamespace(**{**vars(dd), "Y": Y2})
    moved = gating.track_record(dd2, {"e1": experts["e1"]}, days)
    # changing outcomes of signal days >= 500 cannot change the track record before day 506 (= 500 + 6)
    pd.testing.assert_frame_equal(base.iloc[:506], moved.iloc[:506])
    assert not base.iloc[506:530].equals(moved.iloc[506:530])


def test_vix_timing():
    days = pd.bdate_range("2020-01-01", periods=10)
    raw = pd.DataFrame({"^INDIAVIX": np.arange(10.0), "^VIX": np.arange(10.0) + 100}, index=days)
    v = gating.vix_asof(raw, days[1:])
    assert (v["^INDIAVIX"].to_numpy() == np.arange(1, 10)).all()        # same-day Indian close
    assert (v["^VIX"].to_numpy() == np.arange(100, 109)).all()          # US close dated strictly before


def test_placebo_never_uses_a_later_state():
    S = np.arange(400, dtype="float32")[:, None]                         # each day's state is its own index
    train, te = np.arange(0, 300), np.arange(310, 400)
    out = gating.placebo_states(S, train, te, np.random.default_rng(0))
    days = np.r_[train, te]
    used = out[days, 0]
    assert np.all((used <= days - 30) | (used == 0))                     # always at least 30 sessions earlier


def test_gate_scores_do_not_depend_on_labels_from_the_purge_onwards():
    dd, state, experts = _market(True, D=900)
    s1, _, _ = gating.walk_forward(dd, state, experts, (2018,), seeds=(0,))
    start = np.flatnonzero(dd.sessions.year == 2018)[0]
    Y2 = dd.Y.copy(); Y2[start - 6:] = np.random.default_rng(3).standard_normal(Y2[start - 6:].shape)
    dd2 = SimpleNamespace(**{**vars(dd), "Y": Y2})
    s2, _, _ = gating.walk_forward(dd2, state, experts, (2018,), seeds=(0,))
    np.testing.assert_array_equal(s1, s2)
