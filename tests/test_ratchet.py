import itertools
from functools import lru_cache

import numpy as np
import pytest

from pricers.bs import bs_put
from pricers.lookback import lookback_put_tree
from pricers.ratchet import ratchet_put_mc, ratchet_put_tree
from pricers.tree import crr_params, crr_vanilla

S0, K0, R, Q, SIGMA, T = 100.0, 100.0, 0.05, 0.0, 0.25, 1.0
MONTHLY, DAILY = 12, 252
N_PATHS, SEED = 200_000, 7


@lru_cache(maxsize=None)
def mc(ratio, n_resets=MONTHLY):
    return ratchet_put_mc(S0, K0, R, Q, SIGMA, T, ratio, n_resets, DAILY, N_PATHS, SEED)


def test_ratio_zero_is_a_vanilla_put():
    price, se = mc(0.0)
    assert abs(price - bs_put(S0, K0, R, Q, SIGMA, T)) < 2 * se


def test_ratio_one_is_the_monthly_lookback():
    # With ratio 1 the final strike is the high over the 12 reset dates (and S0),
    # so the payoff is M - S_T: the 12-fixing lookback put, about 14.29.
    price, se = mc(1.0)
    assert abs(price - 14.29) < 3 * se


@pytest.mark.parametrize("ratio, expected", [(0.9, 9.03), (0.8, 7.61)])
def test_known_monthly_prices(ratio, expected):
    price, se = mc(ratio)
    assert abs(price - expected) < 3 * se


def test_price_never_falls_as_the_ratio_rises():
    # Same paths for every ratio, so the strike (and the payoff) is pathwise non-decreasing.
    prices = [mc(ratio)[0] for ratio in (0.0, 0.7, 0.8, 0.9, 1.0)]
    assert all(a <= b for a, b in zip(prices, prices[1:]))


def test_a_low_ratio_prices_the_same_as_the_vanilla():
    # At ratio 0.5 the strike only moves once a reset-date high passes K0 / 0.5 = 200. Several
    # hundred of these paths do get there, but the payoff only changes if the stock then falls
    # below half that high by expiry, which none of them do, so the two prices match exactly.
    assert mc(0.5)[0] == mc(0.0)[0]


@pytest.mark.parametrize("bad", [{"n_resets": 5}, {"n_resets": 0}, {"ratio": -0.1}])
def test_rejects_bad_schedules(bad):
    args = {"ratio": 0.9, "n_resets": MONTHLY} | bad
    with pytest.raises(ValueError):
        ratchet_put_mc(S0, K0, R, Q, SIGMA, T, args["ratio"], args["n_resets"], DAILY, 1_000, SEED)


def test_tree_ratio_zero_is_the_vanilla_tree():
    tree = ratchet_put_tree(S0, K0, R, Q, SIGMA, T, 0.0, MONTHLY, DAILY)
    assert tree == pytest.approx(crr_vanilla(S0, K0, R, Q, SIGMA, T, DAILY), abs=1e-10)


def test_tree_resetting_every_step_at_ratio_one_is_the_lookback_tree():
    n = 60
    tree = ratchet_put_tree(S0, S0, R, Q, SIGMA, T, 1.0, n, n)
    assert tree == pytest.approx(lookback_put_tree(S0, R, Q, SIGMA, T, n), abs=1e-10)


@pytest.mark.parametrize("ratio, n_resets, n", [(0.9, 3, 6), (0.95, 2, 8), (1.0, 4, 8)])
def test_tree_matches_brute_force_over_every_path(ratio, n_resets, n):
    _, u, d, p, disc = crr_params(R, Q, SIGMA, T, n)
    every = n // n_resets
    expected = 0.0
    for moves in itertools.product((0, 1), repeat=n):
        prices = S0 * np.cumprod([u if m else d for m in moves])
        observed = np.concatenate([[S0], prices[every - 1 :: every]])
        strike = max(K0, ratio * observed.max())
        payoff = max(strike - prices[-1], 0.0)
        expected += p ** sum(moves) * (1 - p) ** (n - sum(moves)) * payoff
    expected *= disc**n
    assert ratchet_put_tree(S0, K0, R, Q, SIGMA, T, ratio, n_resets, n) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("bad", [{"sigma": -SIGMA}, {"n": 0}])
def test_tree_rejects_a_negative_vol_and_zero_steps(bad):
    # A negative vol swaps u and d, so the recorded high became a low, the strike never
    # ratcheted, and the tree quietly priced a plain put (7.45, not 9.03). Zero steps passed
    # the multiple-of-resets check and then divided by zero.
    args = {"sigma": SIGMA, "n": DAILY} | bad
    with pytest.raises(ValueError, match="positive"):
        ratchet_put_tree(S0, K0, R, Q, args["sigma"], T, 0.9, MONTHLY, args["n"])


@pytest.mark.parametrize("ratio, expected", [(0.9, 9.03), (0.8, 7.61)])
def test_tree_known_monthly_prices_and_agreement_with_mc(ratio, expected):
    tree = ratchet_put_tree(S0, K0, R, Q, SIGMA, T, ratio, MONTHLY, DAILY)
    price, se = mc(ratio)
    assert tree == pytest.approx(expected, abs=0.01)
    assert abs(tree - price) < 0.05
