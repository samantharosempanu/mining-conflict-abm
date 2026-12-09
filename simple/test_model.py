"""Verification tests for simple/model.py and simple/patterns.py: cases where
the right answer is known in advance, so a failure means a coding error.

Run from the repo root:   python -m pytest simple/test_model.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))      # archive/ holds an older model.py; use the one in simple/
import model as m
import patterns as pt
from model import Params, run, step, price_seen, attack_prob, neighbours, load_inputs

INP = load_inputs()


def with_changes(**changes):
    """A copy of the real inputs with some entries replaced (e.g. the price series)."""
    return {**INP, **changes}


def has_rival(owner, nbrs):
    """True for owned squares with at least one neighbour held by another faction."""
    return np.array([owner[i] >= 0 and any(owner[j] >= 0 and owner[j] != owner[i] for j in nbrs[i])
                     for i in range(len(owner))])


def some_states():
    """(owner map, last month's violence) at a few months of an ordinary run."""
    out = run(Params(alpha=0.3, bg_owned=0.03, bg_unowned=0.09), seed=1, inputs=INP)
    return [(out["owners"][:, t], out["Y"][:, t - 1] if t else np.zeros(104, int)) for t in (0, 30, 60, 90)]


# ---------- set-up checks ----------

def test_inputs():
    assert Path(m.__file__).resolve().parent == HERE and Path(pt.__file__).resolve().parent == HERE
    assert len(INP["owner"]) == 104 and (INP["owner"] < 0).sum() == 42
    assert len(INP["factions"]) == 10 and "fardc" not in INP["factions"]
    assert INP["Y"].shape == (104, 108) and len(INP["gold"]) == 108


def test_neighbours_on_a_3x3_grid():
    r, c = np.repeat([0, 1, 2], 3), np.tile([0, 1, 2], 3)
    nb = neighbours(r, c)
    assert len(nb[4]) == 8 and len(nb[0]) == 3 and len(nb[1]) == 5     # centre, corner, edge
    for i in range(104):                                               # real map: symmetric, never itself
        assert i not in INP["nbrs"][i] and all(i in INP["nbrs"][j] for j in INP["nbrs"][i])


def test_price_seen():
    g = INP["gold"]
    assert price_seen(g, 0, 3) == price_seen(g, 2, 3) == g[0]          # no earlier prices: use month 0
    assert price_seen(g, 10, 3) == g[7] and price_seen(g, 10, 0) == g[10]
    future_changed = np.concatenate([g[:72], np.full(36, 999.0)])      # price off never looks past 2014
    assert price_seen(future_changed, 100, 3, prices=False) == g[:72].mean()


def test_hand_worked_example():
    """README: FDLR square 20 attacks Raia Mutomboki (Shabunda) square 27 in Dec 2011 (month 35)."""
    i, j, alpha, own, names = 20, 27, 0.02631, INP["owner"], INP["factions"]
    assert names[own[i]] == "fdlr" and names[own[j]] == "raia|Shabunda"
    assert [k for k in INP["nbrs"][i] if own[k] >= 0 and own[k] != own[i]] == [j]   # j is i's only rival
    P = price_seen(INP["gold"], 35, 3)                                 # gold_idx for 2011-09
    assert round(P, 4) == 1.8212
    assert round(attack_prob(alpha, P, 0, 0.0), 4) == 0.0237           # 1 - exp(-0.02631 * 0.5 * 1.8212)
    assert np.isclose(attack_prob(1.0, 2.0, 1, 1.0), 1 - np.exp(-2.0))  # lock-in beta = 1 doubles the rate


# ---------- the pattern function ----------

def test_patterns_reproduce_the_observed_targets():
    border = pt.border_squares(INP["owner"], INP["nbrs"])
    got = pt.patterns(INP["Y"], border, INP["gold"])
    assert border.sum() == 52
    for k, (observed, lo, hi) in pt.read_observed().items():           # file is rounded to 5 decimals
        assert abs(got[k] - observed) < 1e-4, k


def test_T7_pairs_month_t_with_gold_three_months_earlier():
    fake_gold = np.random.default_rng(0).integers(0, 50, 108).astype(float)
    Y = np.zeros((104, 108), int)
    for t in range(3, 72):
        Y[: int(fake_gold[t - 3]), t] = 1                              # count in month t = gold[t - 3]
    any_border = np.arange(104) < 52                                   # irrelevant to T7
    assert np.isclose(pt.patterns(Y, any_border, fake_gold)["T7"], 1.0)


# ---------- extreme-condition tests ----------

def test_no_aggression_and_no_background_means_nothing_happens():
    out = run(Params(), seed=0, inputs=INP)
    assert out["Y"].sum() == 0 and (out["owners"] == out["owners"][:, :1]).all()


def test_background_only_gives_rate_q_on_every_square():
    q, seeds = 0.1, range(20)
    Ys = [run(Params(bg_owned=q, bg_unowned=q), seed=s, inputs=INP)["Y"] for s in seeds]
    rate = np.hstack(Ys).mean(axis=1)                                  # one rate per square
    band = 4 * np.sqrt(q * (1 - q) / (len(seeds) * 108))               # binomial interval
    assert (np.abs(rate - q) < band).all()


def test_zero_price_gives_background_only():
    p = Params(alpha=5.0, bg_owned=0.03, bg_unowned=0.09)
    zero = with_changes(gold=np.zeros(108))
    for s in range(5):
        a = run(p, seed=s, inputs=zero)
        b = run(Params(bg_owned=0.03, bg_unowned=0.09), seed=s, inputs=INP)
        assert (a["Y"] == b["Y"]).all() and (a["owners"] == a["owners"][:, :1]).all()


def test_huge_price_every_frontline_square_attacks():
    rng = np.random.default_rng(0)
    for owner, last in some_states():
        _, y, attacks = step(owner, last, 1e9, Params(alpha=1.0), INP["nbrs"], np.zeros(104), rng.random((5, 104)))
        assert sorted(i for i, _ in attacks) == list(np.flatnonzero(has_rival(owner, INP["nbrs"])))
        assert y.sum() == len({j for _, j in attacks})


def test_doubling_the_price_never_lowers_violence_in_a_month():
    rng = np.random.default_rng(0)
    p = Params(alpha=0.2, beta=1.0, bg_owned=0.03, bg_unowned=0.09)
    bg = np.where(INP["owner"] >= 0, p.bg_owned, p.bg_unowned)
    for owner, last in some_states():
        for _ in range(50):
            u = rng.random((5, 104))                                   # same luck for both prices
            _, y1, _ = step(owner, last, 1.4, p, INP["nbrs"], bg, u)
            _, y2, _ = step(owner, last, 2.8, p, INP["nbrs"], bg, u)
            assert (y2 >= y1).all()


def test_one_faction_owning_everything_means_no_attacks():
    one = with_changes(owner=np.zeros(104, int))
    out = run(Params(alpha=50.0), seed=0, inputs=one)
    assert out["Y"].sum() == 0 and (out["owners"] == 0).all()


def test_no_owners_means_background_only():
    none = with_changes(owner=-np.ones(104, int))
    a = run(Params(alpha=50.0, bg_unowned=0.1), seed=3, inputs=none)
    b = run(Params(bg_unowned=0.1), seed=3, inputs=none)
    assert (a["Y"] == b["Y"]).all() and (a["owners"] == -1).all()


def test_unowned_squares_never_change_and_owned_stay_owned():
    unowned = INP["owner"] < 0
    for s in range(5):
        owners = run(Params(alpha=1.0), seed=s, inputs=INP)["owners"]
        assert (owners[unowned] == -1).all() and (owners[~unowned] >= 0).all()
        assert (owners[:, -1] != owners[:, 0]).any()                    # captures do happen


def test_no_faction_attacks_itself():
    p, rng = Params(alpha=1.0, bg_owned=0.03, bg_unowned=0.09), np.random.default_rng(0)
    bg = np.where(INP["owner"] >= 0, p.bg_owned, p.bg_unowned)
    owner, last = INP["owner"].copy(), np.zeros(104, int)
    for t in range(108):
        new, last, attacks = step(owner, last, INP["gold"][t], p, INP["nbrs"], bg, rng.random((5, 104)))
        for i, j in attacks:
            assert j in INP["nbrs"][i] and owner[i] >= 0 and owner[j] >= 0 and owner[i] != owner[j]
        for j in np.flatnonzero(new != owner):                         # a capture goes to an attacker
            assert new[j] in {owner[i] for i, target in attacks if target == j}
        owner = new


def test_beta_zero_means_last_month_has_no_effect():
    def attacks(beta, last, u):
        return step(INP["owner"], last, 1.4, Params(alpha=0.3, beta=beta), INP["nbrs"], np.zeros(104), u)[2]
    rng, calm, hot = np.random.default_rng(0), np.zeros(104, int), np.ones(104, int)
    draws = [rng.random((5, 104)) for _ in range(50)]
    assert all(attacks(0.0, calm, u) == attacks(0.0, hot, u) for u in draws)
    assert any(attacks(2.0, calm, u) != attacks(2.0, hot, u) for u in draws)   # sanity: beta > 0 matters


def test_same_seed_gives_identical_output():
    p = Params(alpha=0.3, beta=1.0, bg_owned=0.03, bg_unowned=0.09)
    a, b, c = run(p, 7, inputs=INP), run(p, 7, inputs=INP), run(p, 8, inputs=INP)
    assert all((a[k] == b[k]).all() for k in a) and (a["Y"] != c["Y"]).any()   # other seeds differ


def test_constant_price_is_the_same_as_price_off():
    flat = with_changes(gold=np.full(108, INP["gold"][:72].mean()))
    p = Params(alpha=0.3, beta=1.0, bg_owned=0.03, bg_unowned=0.09)
    for s in range(5):
        on, off = run(p, s, prices=True, inputs=flat), run(p, s, prices=False, inputs=INP)
        assert all(np.allclose(on[k], off[k]) for k in on)


def test_revenue_is_price_times_squares_held():
    out = run(Params(alpha=0.3, bg_owned=0.03, bg_unowned=0.09), 2, inputs=INP)
    assert out["Y"].shape == (104, 108) and out["owners"].shape == (104, 109) and out["revenue"].shape == (10, 108)
    for t in (0, 5, 50, 107):
        P = price_seen(INP["gold"], t, 3)
        for f in range(10):
            assert np.isclose(out["revenue"][f, t], P * (out["owners"][:, t] == f).sum())
