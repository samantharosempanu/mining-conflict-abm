"""A simple model of armed groups, gold prices and violence around mining
squares in North and South Kivu (DRC), 2009-2017.

Read top to bottom:
  1. Params       the dials
  2. load_inputs  read the three data files (read only, already built)
  3. neighbours   which squares touch which (3 x 3 block)
  4. price_seen   the gold price a group reacts to in month t
  5. attack_prob  the chance one group attacks one rival square
  6. step         one month of the model
  7. run          108 months from the 2009 starting map
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"
N_TRAIN = 72        # months 0-71 = 2009-01 ... 2014-12 (training); 72-107 = test
WIN_CHANCE = 0.5    # Tullock contest, equal strength 1 vs 1: p = 1 / (1 + 1)


@dataclass
class Params:
    alpha: float = 0.0       # aggression: how readily groups attack (tuned to T0)
    bg_owned: float = 0.0    # background violence chance per month, owned squares (read from data)
    bg_unowned: float = 0.0  # background violence chance per month, unowned squares (read from data)
    beta: float = 0.0        # lock-in: fighting at a square last month raises the attack chance
    lag: int = 3             # months between a gold price and the groups' reaction to it


def neighbours(r, c):
    """For each square, the ids of the squares in its 3 x 3 block (not itself)."""
    where = {(r[i], c[i]): i for i in range(len(r))}
    nbrs = []
    for i in range(len(r)):
        block = [where.get((r[i] + dr, c[i] + dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
        nbrs.append([j for j in block if j is not None and j != i])
    return nbrs


def load_inputs():
    """Read the squares, the observed violence panel and the gold price index.

    Owners are stored as numbers: 0..9 for the ten factions, -1 for unowned.
    """
    cells = pd.read_csv(DATA / "cells.csv")
    panel = np.load(DATA / "cell_panel.npz", allow_pickle=True)
    prices = pd.read_csv(DATA / "prices.csv")
    assert (cells["cell"].to_numpy() == np.arange(len(cells))).all()      # rows are in id order
    assert (prices["month"].to_numpy() == panel["months"].astype(str)).all()  # same 108 months

    labels = cells["owner"].fillna("").to_numpy(str)                     # "" = unowned
    factions = sorted(set(labels) - {""})
    owner = np.array([factions.index(x) if x else -1 for x in labels])
    r, c = cells["r"].to_numpy(), cells["c"].to_numpy()
    return {"r": r, "c": c, "owner": owner, "factions": factions,
            "nbrs": neighbours(r, c),
            "Y": panel["Y"].astype(int), "months": panel["months"].astype(str),
            "gold": prices["gold_idx"].to_numpy(float)}


def price_seen(gold, t, lag, prices=True):
    """P(t) = gold_idx[t - lag]. Before month `lag` there are no earlier prices
    in the data, so the first month's price (gold_idx[0]) is used.
    With prices=False the price is flat: the mean over training months 0-71
    (so no post-2014 data is used)."""
    if not prices:
        return gold[:N_TRAIN].mean()
    return gold[max(t - lag, 0)]


def attack_prob(alpha, P, violent_last, beta):
    """a = 1 - exp(-alpha * p * P * (1 + beta * violent_last))"""
    return 1.0 - np.exp(-alpha * WIN_CHANCE * P * (1.0 + beta * violent_last))


def step(owner, violent_last, P, params, nbrs, bg, u):
    """One month. Every decision reads the start-of-month state (owner,
    violent_last); all changes are applied together at the end.

    u = this month's five rows of uniform random numbers, one per square:
    target pick, attack, win, winner tie-break, background.
    Returns (new owner map, this month's violence 0/1, list of attacks).
    """
    u_pick, u_attack, u_win, u_tie, u_bg = u
    n = len(owner)

    # b. Each owned square looks at its rival neighbours, picks one at
    #    random and attacks it with probability a.
    attacks = []                                    # (attacking square, target square)
    for i in range(n):
        if owner[i] < 0:                            # unowned squares never attack
            continue
        rivals = [j for j in nbrs[i] if owner[j] >= 0 and owner[j] != owner[i]]
        if not rivals:
            continue
        j = rivals[int(u_pick[i] * len(rivals))]
        if u_attack[i] < attack_prob(params.alpha, P, violent_last[j], params.beta):
            attacks.append((i, j))

    # c. Violence: every attacked square, plus background violence anywhere.
    y = (u_bg < bg).astype(int)
    for i, j in attacks:
        y[j] = 1

    # d. Contest: each attack wins with chance 0.5. If several attackers win
    #    the same square, one of them is picked at random to take it.
    new_owner = owner.copy()
    for j in sorted({j for _, j in attacks}):
        winners = [i for i, target in attacks if target == j and u_win[i] < WIN_CHANCE]
        if winners:
            w = winners[int(u_tie[j] * len(winners))]
            new_owner[j] = owner[w]
    return new_owner, y, attacks


def run(params, seed, prices=True, inputs=None):
    """Run all months from the 2009 starting map.

    Returns Y (squares x months, 1 = violent), owners (squares x months+1,
    column 0 = starting map) and revenue (factions x months).
    """
    if inputs is None:
        inputs = load_inputs()
    gold, nbrs, factions = inputs["gold"], inputs["nbrs"], inputs["factions"]
    owner = inputs["owner"].copy()
    n, T = len(owner), len(gold)
    # Owned squares stay owned (only their owner changes), so each square's
    # background chance is fixed by whether it is owned at the start.
    bg = np.where(owner >= 0, params.bg_owned, params.bg_unowned)

    rng = np.random.default_rng(seed)
    Y = np.zeros((n, T), int)
    owners = np.zeros((n, T + 1), int)
    owners[:, 0] = owner
    revenue = np.zeros((len(factions), T))
    violent_last = np.zeros(n, int)                 # no fighting before the first month

    for t in range(T):
        P = price_seen(gold, t, params.lag, prices)             # a. price seen this month
        u = rng.random((5, n))       # same draws every month, used or not (common luck)
        for f in range(len(factions)):                          # e. revenue, start-of-month holdings
            revenue[f, t] = P * np.sum(owner == f)
        owner, Y[:, t], _ = step(owner, violent_last, P, params, nbrs, bg, u)   # b-d
        owners[:, t + 1] = owner
        violent_last = Y[:, t]
    return {"Y": Y, "owners": owners, "revenue": revenue}
