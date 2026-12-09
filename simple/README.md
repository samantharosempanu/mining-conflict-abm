# Simple model: gold prices and violence around mines, North and South Kivu

Armed groups hold mining squares (0.25° grid). Each month, a group next to a rival's square may attack it; attacks get likelier when the gold price (3 months earlier) is high. Every fight is a 50/50 coin flip and the winner takes the square. Any square can also get background violence unrelated to mines. The question: does this rule reproduce the real 2009-2014 pattern of violence, and does the gold price add anything beyond a flat price?

## How to run (from the repo root)

```bash
python3 -m pytest simple/test_model.py     # 19 verification tests, about 1 second
python3 simple/vv.py                       # all V&V, figures and results.md, about 2 minutes
```

Needs only NumPy, pandas, matplotlib and pytest. Reads `data/processed/` and `outputs/targets_observed.csv`; never writes outside `simple/`. Run pytest with the file path: a bare `pytest` also collects the old `archive/tests/test_model.py`, and the two same-named files clash.

## Files

| file | what it does |
|---|---|
| `model.py` | the model: `Params` (the dials), `load_inputs()`, `neighbours()`, `price_seen()`, `attack_prob()`, `step()` (one month), `run()` (108 months) |
| `patterns.py` | the patterns T0-T7, computed the same way for observed and simulated violence; `read_observed()` reads the pass ranges |
| `test_model.py` | extreme-condition and unit tests (verification), including the worked example below |
| `vv.py` | calibration → ladder → sensitivity → held-out test → price experiment → figures → `results.md` |
| `results.md` | every table, with a plain-English reading and a limitation for each step |
| `figs/` | 1 map, 2 per-square fit, 3 ladder, 4 sensitivity, 5 monthly series |

## Worked example: one attack decision, by hand

FDLR holds square 20 (row −13, column 111). Its only rival neighbour is square 27 (row −12, column 111), held by Raia Mutomboki (Shabunda). The month is December 2011 (month 35), so the price seen is the gold index for September 2011 (month 32): P = 1.8212. The calibrated aggression is α = 0.02631, the win chance is p = 0.5, and lock-in is off (β = 0).

```
a = 1 − exp(−α × p × P × (1 + β × violent last month))
  = 1 − exp(−0.02631 × 0.5 × 1.8212 × 1)
  = 1 − exp(−0.023958)
  = 1 − 0.976327
  = 0.0237
```

Square 27 is square 20's only rival, so there is no random pick to divide by: FDLR attacks it with a 2.4% chance this month. If it attacks, it wins with chance 0.5, so FDLR takes square 27 from square 20 with about a 1.2% chance. `test_hand_worked_example` checks that the code gives the same 0.0237.

## Decisions made while building (all agreed with the author)

- **Two background rates, both read from data, not tuned.** One rate taken from the unowned squares (8.8%) would already exceed the training violence rate T0 (5.7%), so α could never be calibrated. Unowned squares use 8.8%; owned squares use 2.8%, the rate of the 27 owned squares no rival can reach at the start.
- **Lock-in is off (β = 0).** No β up to 64 brings the repeat rate T3 into range, so the main model keeps β = 0.
- **Test wording.** "Huge price" checks that every owned square with a rival neighbour attacks (not that every such square is attacked). "Doubling the price never lowers violence" is exact within one month; over a whole run it is reported as a result.
- **Sensitivity.** β = 1 and 2 instead of β × 0.5 and × 1.5 (both 0); the two background rates are varied separately.
- **Line limit.** `vv.py` is over its 300-line target so that the figure code stays readable.
