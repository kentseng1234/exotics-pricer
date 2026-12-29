# Exotics pricer

[![tests](https://github.com/kentseng1234/exotics-pricer/actions/workflows/tests.yml/badge.svg)](https://github.com/kentseng1234/exotics-pricer/actions/workflows/tests.yml)

A pricing engine, written in Python from a blank folder, for three exotic equity options: a floating-strike lookback put, a ratchet put, and an autocallable note. Each is priced with up to three methods (Black-Scholes, a CRR binomial tree extended with a running-maximum state, and Monte Carlo), and each pricer is pinned by tests to a known answer. The thread running through the project: a vanilla option's value depends only on where the stock ends, so Black-Scholes is a formula; once the payoff depends on the path, the formula goes away, the tree needs extra state, and eventually only simulation works.

## What's implemented

| Module | Contents |
|---|---|
| `pricers/bs.py` | Black-Scholes call and put with dividend yield, plus delta, gamma, vega, theta and rho |
| `pricers/mc.py` | GBM path simulator with antithetic variates; `mc_estimate` returns (price, standard error) |
| `pricers/tree.py` | CRR binomial tree for European and American calls and puts |
| `pricers/lookback.py` | Floating-strike lookback put: closed form (Goldman-Sosin-Gatto, continuous monitoring) and Monte Carlo with discrete fixings, optionally with a Brownian bridge for continuous monitoring; CRR tree with a running-maximum state |
| `pricers/ratchet.py` | Ratchet put (strike resets to a fraction of the running high): Monte Carlo and a CRR tree with a reset-date high state |
| `pricers/autocall.py` | Autocallable note: Monte Carlo price, fair coupon, call and loss probabilities, expected life; memory coupons, non-call period, American knock-in; bump-and-reprice Greeks, including just before an observation date |

Base case throughout: S0 = 100, K = 100, r = 5%, sigma = 25%, T = 1 year, no dividends. Call 12.34, put 7.46, lookback put 18.72.

## Running the tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

`pytest.ini` puts the repo root on the import path, so the tests can `import pricers` without needing `python -m pytest`.

## Plots

Each phase has a script that writes PNGs to `outputs/` (run from the repo root):

```bash
python -m scripts.phase1   # lookback: tree convergence, MC convergence, monitoring frequency
python -m scripts.phase2   # ratchet: price vs reset ratio and frequency, one sample path
python -m scripts.phase3   # autocall: fair coupon vs vol, delta and gamma near an observation, vega, end-date probabilities
```
