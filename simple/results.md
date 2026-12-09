# Results: a simple model of gold prices and violence around mines in North and South Kivu

Written by `python simple/vv.py`; every number below comes from that run (seeds 0-29 unless stated).

## ODD summary
- **Purpose:** test whether a price-driven contest rule for armed groups reproduces the 2009-2014 pattern of violence around mining squares, and whether the gold price adds anything beyond a flat price.
- **Entities:** 104 mining squares (0.25° grid, passive); 10 armed factions (the agents; FARDC excluded); one clock and one gold price.
- **State variables:** square: id, row, column, owner (a faction or none), violent last month. Faction: id, strength 1 (never changes). Global: month 0-107, gold price index.
- **Schedule (monthly; every decision reads the start of the month, all changes applied together):** (a) price seen = gold index 3 months earlier; (b) each owned square picks a random rival neighbour and attacks it with chance a = 1 − exp(−α · 0.5 · P · (1 + β · violent last month)); (c) attacked squares are violent, and any square can also get background violence; (d) each attack wins with chance 0.5 and a winner takes the square; (e) record revenue (price × squares held) and the owner map.
- **Inputs:** starting owners from IPIS mine visits up to 2014; ACLED violence per square-month, 2009-2017; World Bank gold price index.
- **Parameters:** two background rates (read from data), α (tuned to the training violence rate T0), β = 0 (lock-in could not reach T3), lag 3 months, strength 1, win chance 0.5.
- **Outputs:** violence per square-month, owner map per month, revenue per faction-month.

![Figure 1](figs/1_map.png)

## 0. Verification: extreme-condition and unit tests (test_model.py)

| test | result |
|---|---|
| inputs | ✓ pass |
| neighbours on a 3x3 grid | ✓ pass |
| price seen | ✓ pass |
| hand worked example | ✓ pass |
| patterns reproduce the observed targets | ✓ pass |
| T7 pairs month t with gold three months earlier | ✓ pass |
| no aggression and no background means nothing happens | ✓ pass |
| background only gives rate q on every square | ✓ pass |
| zero price gives background only | ✓ pass |
| huge price every frontline square attacks | ✓ pass |
| doubling the price never lowers violence in a month | ✓ pass |
| one faction owning everything means no attacks | ✓ pass |
| no owners means background only | ✓ pass |
| unowned squares never change and owned stay owned | ✓ pass |
| no faction attacks itself | ✓ pass |
| beta zero means last month has no effect | ✓ pass |
| same seed gives identical output | ✓ pass |
| constant price is the same as price off | ✓ pass |
| revenue is price times squares held | ✓ pass |

**What it means:** 19 of 19 tests pass: the code follows the model's rules in every case where the right answer is known in advance, including the hand-worked example and the observed patterns.

**Limitation:** Tests check the code against the rules, not the rules against reality; the steps below do that.

## 1. Calibration

| dial | value | how it was set |
|---|---|---|
| background, unowned squares | 0.0880 | read: observed rate of the 42 unowned squares, 2009-2014 |
| background, owned squares | 0.0278 | read: observed rate of the 27 owned squares with no rival neighbour |
| α (R1, price on) | 0.02631 | bisection to T0 = 0.0574; simulated 0.0574 |

Lock-in search (T3 failed with β = 0; α re-tuned to T0 at every β):

| β | α | simulated T3 |
|---|---|---|
| 1 | 0.02476 | 0.075 |
| 2 | 0.02390 | 0.078 |
| 4 | 0.02169 | 0.084 |
| 8 | 0.01950 | 0.092 |
| 16 | 0.01495 | 0.105 |
| 32 | 0.01113 | 0.118 |
| 64 | 0.00705 | 0.130 |

Observed T3 = 0.429 (pass range 0.277–0.529). No β in the search reached it.

**What it means:** The two background rates are read straight from the data, and α is tuned so the simulated 2009-2014 violent rate matches the observed 5.74%. Background alone already gives 0.0525, so fighting adds only 9% of the violence. Lock-in was searched but cannot lift the repeat rate T3 to the observed level, so the main model keeps β = 0.

**Limitation:** The owned-square background comes from the 27 squares no rival can reach on the starting map; that set changes a little as squares change hands.

## 2. Pattern ladder (training 2009-2014, mean of 30 seeds)

| | T0 | T1 | T2 | T3 | T5 | T7 |
|---|---|---|---|---|---|---|
| **observed** | 0.057 | 0.490 | 0.653 | 0.429 | 0.212 | 0.240 |
| pass range | (fitted) | 0.394–0.587 | 0.529–0.749 | 0.277–0.529 | 0.019–0.390 | (prediction) |
| R0 constant rate | 0.057 | ✗ 0.015 | ✗ 0.185 | ✗ 0.059 | ✗ 0.002 | 0.003 |
| R1 contests + background | 0.057 | ✗ 0.046 | ✗ 0.223 | ✗ 0.071 | ✓ 0.038 | 0.018 |
| R2 + lock-in (β = 64, largest tried) | 0.057 | ✗ 0.061 | ✗ 0.229 | ✗ 0.130 | ✗ 0.011 | 0.051 |

R2 uses β = 64, the largest tried; no β reached T3.

**What it means:** Contests plus background (R1) pass only the border premium T5. A steady background chance spreads violence too evenly over squares and months, so concentration (T1, T2) and repetition (T3) fail, and lock-in (R2) does not fix this.

**Limitation:** Pass ranges are bootstrap intervals from only 104 squares, so they are wide, and R1 passes T5 near the bottom of its range.

![Figure 3](figs/3_ladder.png)

## 3. Sensitivity (one change at a time from the main model, same 30 seeds)

| | T0 | T1 | T2 | T3 | T5 | T7 | moves |
|---|---|---|---|---|---|---|---|
| **observed** | 0.057 | 0.490 | 0.653 | 0.429 | 0.212 | 0.240 |  |
| pass range | (fitted) | 0.394–0.587 | 0.529–0.749 | 0.277–0.529 | 0.019–0.390 | (prediction) |  |
| main model | 0.057 | ✗ 0.046 | ✗ 0.223 | ✗ 0.071 | ✓ 0.038 | 0.018 |  |
| α × 0.5 | 0.055 | ✗ 0.056 | ✗ 0.232 | ✗ 0.070 | ✓ 0.020 | 0.021 | T0, T1, T2, T5 |
| α × 1.5 | 0.059 | ✗ 0.040 | ✗ 0.217 | ✗ 0.073 | ✓ 0.044 | 0.022 | T0, T1, T2, T3 |
| background owned × 0.5 | 0.049 | ✗ 0.136 | ✗ 0.260 | ✗ 0.073 | ✓ 0.103 | 0.025 | T0, T1, T2, T5 |
| background owned × 1.5 | 0.065 | ✗ 0.018 | ✗ 0.198 | ✗ 0.074 | ✗ 0.015 | 0.022 | T0, T1, T2, T3, T5 |
| background unowned × 0.5 | 0.039 | ✗ 0.060 | ✗ 0.212 | ✗ 0.043 | ✓ 0.049 | 0.019 | T0, T1, T2, T3, T5 |
| background unowned × 1.5 | 0.075 | ✗ 0.046 | ✗ 0.237 | ✗ 0.104 | ✓ 0.038 | 0.026 | T0, T2, T3 |
| β = 1 | 0.058 | ✗ 0.046 | ✗ 0.223 | ✗ 0.076 | ✓ 0.038 | 0.023 | T0, T2, T3, T7 |
| β = 2 | 0.058 | ✗ 0.046 | ✗ 0.222 | ✗ 0.080 | ✓ 0.037 | 0.024 | T0, T2, T3, T7 |
| lag 0 | 0.057 | ✗ 0.046 | ✗ 0.223 | ✗ 0.071 | ✓ 0.038 | 0.010 | T7 |
| lag 6 | 0.057 | ✗ 0.048 | ✗ 0.224 | ✗ 0.071 | ✓ 0.038 | 0.018 | T0, T1, T2 |
| gold price × 2 | 0.061 | ✗ 0.037 | ✗ 0.212 | ✗ 0.075 | ✓ 0.049 | 0.022 | T0, T1, T2, T3, T5 |
| 10 seeds instead of 30 | 0.059 | ✗ 0.050 | ✗ 0.216 | ✗ 0.076 | ✓ 0.038 | 0.040 | — |
| 100 seeds instead of 30 | 0.057 | ✗ 0.051 | ✗ 0.223 | ✗ 0.069 | ✓ 0.028 | 0.036 | — |

'moves' = the mean change is larger than 2 standard errors of the seed-by-seed difference. Because every case shares the same luck, even tiny changes count, so look at the size too. Nothing is re-tuned, so T0 moves as well. With the gold price doubled for the whole run, total 2009-2017 violence was lower than in the main model in 0 of 30 seeds.

**What it means:** No single change makes T1, T2 or T3 pass, so these failures come from the model's structure, not from its dial settings. The two background rates move the patterns most; α, lag, lock-in and the gold price move them little. 10, 30 and 100 seeds give the same passes and fails.

**Limitation:** Changes are made one at a time, so interactions are not explored. The 0.25° grid (about 28 km squares) and the event rule (an ACLED event counts for a square if it falls anywhere inside it; no matching radius) are fixed at the data stage.

![Figure 4](figs/4_sensitivity.png)

## 4. Held-out test, 2015-2017 (never used for tuning; mean of 30 seeds)

| prediction | mean monthly rate | Spearman, event-months per square | log-loss | Brier |
|---|---|---|---|---|
| **observed** | 0.0772 | | | |
| baseline: one constant rate (training T0) | 0.0574 | n/a (all equal) | 0.2751 | 0.0716 |
| baseline: each square's own training rate | 0.0574 | 0.717 | 0.2162 | 0.0534 |
| model, price on | 0.0559 | 0.042 | 0.2673 | 0.0705 |
| model, price off | 0.0562 | 0.054 | 0.2671 | 0.0704 |

Higher Spearman is better; lower log-loss and Brier are better.

**What it means:** On 2015-2017 the model barely beats one constant rate and is far worse than each square's own past rate at ranking squares: violence sits in a few persistent squares, and who owns a square does not identify them.

**Limitation:** The test years are more violent than training for reasons outside the model, so the level-based scores (log-loss, Brier) partly measure that shift; the ranking (Spearman) is the fairer comparison.

![Figure 2](figs/2_per_square.png)

## 5. Price experiment: does the gold price add anything? (training, 30 seeds)

| | α | simulated T0 | T7 mean | T7, middle 90% of seeds |
|---|---|---|---|---|
| **observed** | | 0.0574 | 0.240 | |
| price on | 0.02631 | 0.0574 | 0.018 | -0.161 to 0.234 |
| price off | 0.02575 | 0.0574 | -0.024 | -0.186 to 0.179 |

T7 is higher with price on than price off in 30 of 30 seeds. Held-out scores for both versions are in section 4.

**What it means:** The gold price adds a consistent but tiny link between price and violence (T7 0.018 with price on against -0.024 off, far below the observed 0.240) and no held-out gain. In this model the gold price does not improve the fit.

**Limitation:** Simulated monthly counts lack the slow drifts of the real series, so the price-off T7 range understates how large a chance correlation can be; the observed T7 is not, on its own, evidence of a real price effect.

![Figure 5](figs/5_monthly.png)

## Future work (not done)
- A per-square "hotness" (frailty) term, so some squares stay violent month after month: the likeliest fix for T1, T2 and T3, and for the held-out ranking.
- Unequal strength (for example by squares held), and tin and coltan prices.
- Varying the grid size and the event rule (this needs the data rebuilt).

_Run time: 107 s._
