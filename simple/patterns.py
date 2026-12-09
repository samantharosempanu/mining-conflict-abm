"""The patterns the model is judged on, computed the same way for observed and
simulated violence, over training months 0-71 (2009-2014) only.

  T0  violent square-month rate                        (used to tune alpha)
  T1  share of squares with no event
  T2  share of all event-months in the 10 squares with the most
  T3  repeat: (# square-months violent at t and t+1) / (# violent at t), t < 71
  T5  border premium: share of border squares with >= 1 event
      minus share of other squares with >= 1 event
  T7  Pearson r between the monthly number of violent squares and the gold
      index 3 months earlier (months 3-71). Never fitted: a prediction.
"""
from pathlib import Path

import numpy as np
import pandas as pd

N_TRAIN = 72
OBSERVED = Path(__file__).resolve().parent.parent / "outputs" / "targets_observed.csv"


def border_squares(owner, nbrs):
    """A square is 'border' if its 3 x 3 block (itself included) holds squares
    of at least two different factions on the starting map (owner -1 = none)."""
    border = np.zeros(len(owner), bool)
    for i in range(len(owner)):
        factions_here = {owner[j] for j in nbrs[i] + [i] if owner[j] >= 0}
        border[i] = len(factions_here) >= 2
    return border


def pearson(x, y):
    """Pearson correlation; NaN if either series is flat."""
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return np.corrcoef(x, y)[0, 1]


def patterns(Y, border, gold):
    """Y: squares x months (0/1). Only months 0-71 are used."""
    Y = Y[:, :N_TRAIN]
    events = Y.sum(axis=1)                        # event-months per square
    has_event = events > 0
    now, nxt = Y[:, :-1], Y[:, 1:]                # month t and month t+1, for t < 71
    monthly = Y.sum(axis=0)                       # number of violent squares each month
    return {
        "T0": Y.mean(),
        "T1": np.mean(events == 0),
        "T2": np.sort(events)[::-1][:10].sum() / events.sum() if events.sum() else np.nan,
        "T3": (now * nxt).sum() / now.sum() if now.sum() else np.nan,
        "T5": has_event[border].mean() - has_event[~border].mean(),
        "T7": pearson(monthly[3:], gold[:N_TRAIN - 3]),   # month t paired with gold[t - 3]
    }


def read_observed():
    """Observed value and bootstrap CI (lo, hi) for T0, T1, T2, T3 and T5.
    The file's T7 rows mix gold and tin, so they are not used: T7 is
    recomputed from the observed data with gold only."""
    df = pd.read_csv(OBSERVED).set_index("id")
    return {k: (df.loc[k, "observed"], df.loc[k, "boot_lo"], df.loc[k, "boot_hi"])
            for k in ["T0", "T1", "T2", "T3", "T5"]}
