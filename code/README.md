# Code: numerical experiments of the ASK 21 phugoid project

This folder holds all numerical experiments of the paper and the presentation (Experiments 1–14). Every result can be computed again from here.

## Requirements

- Python 3.11 or later
- Package versions are fixed in `requirements.txt` (`pip install -r requirements.txt`)

## Contents

- `model.py`: ASK 21 phugoid model in polar form and in dimensionless Cartesian form
- `experiments/common.py`: reference solution and helper functions that the experiment scripts share
- `methods/solvers.py`: six ODE solvers written from scratch (Euler, Modified Euler, RK4, ABM4, Trapezoidal, RKF45) and the geometric methods
- `experiments/model_pitch.py`: four-state model with pitch motion
- `experiments/exp1` to `exp14`: the experiment scripts
- `experiments/results.txt`: printed output of Experiments 1–5, 7 and 8
- `experiments/run_all.py`: runs or checks all experiments (`--force` first deletes the saved data of Experiments 9 and 12)
- `figures/`: figures (PNG), printed outputs (`*_output.txt`) and saved data (`.npz`)
- `tests/`: 37 tests (`test_model.py`, `test_methods.py`, `test_new_results.py`) and `test_log.txt`, the output of the last run

## How to run

```bash
# Quick numerical check of the main results (no figures)
python experiments/run_all.py --verify

# All tests
python -m pytest tests/ -v

# List of experiments
python experiments/run_all.py --list

# Core experiments (1, 3–8, 13, 14)
python experiments/run_all.py --quick

# One experiment or a few
python experiments/run_all.py --only exp13 exp14

# All experiments; --force computes the saved .npz data again
python experiments/run_all.py --all
python experiments/run_all.py --all --force
```
