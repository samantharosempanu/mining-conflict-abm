# Gold prices and violence around mines in North and South Kivu (DRC)

An agent-based model of armed groups contesting mining squares, 2009-2017. The project is the simple model in `simple/`: start with `simple/README.md`, and see the results in `simple/results.md`.

| folder or file | what is in it |
|---|---|
| `simple/` | the model, its tests, the V&V script, results and figures |
| `data/processed/` | the three input files the model reads: `cells.csv`, `cell_panel.npz`, `prices.csv` |
| `outputs/targets_observed.csv` | the observed patterns and pass ranges the model is scored against |
| `context/` | project proposal, intermediate report, final-project requirements |
| `archive/` | the earlier, larger model and everything else the simple model does not use |
| `requirements.txt` | the four packages the simple model needs |

```bash
python3 -m pytest simple/test_model.py     # verification tests, about 1 second
python3 simple/vv.py                       # all V&V, figures and results.md, about 2 minutes
```

The files in `data/processed/` were built from the raw ACLED, IPIS and World Bank data by the scripts now in `archive/` (`data_prep.py`, `sites.py`, `factions.py`, `cells.py`). `archive/` keeps the old folder layout, so those scripts still work if run from inside it (for example `cd archive && python3 cells.py`); they then read and write `archive/data/` and `archive/outputs/`, never the live `data/processed/`. The raw downloads are not redistributed; the three processed input files are not ignored by git, so they can be committed with the code and the model then runs from a fresh clone.
