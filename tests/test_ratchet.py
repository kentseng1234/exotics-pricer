from functools import lru_cache

import pytest

from pricers.bs import bs_put
from pricers.ratchet import ratchet_put_mc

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


def test_low_ratios_never_ratchet():
    # The high has to pass K0 / ratio before the strike moves; at ratio 0.5 that is 200,
    # which a 25%-vol stock essentially never reaches in a year.
    assert mc(0.5)[0] == mc(0.0)[0]


@pytest.mark.parametrize("bad", [{"n_resets": 5}, {"n_resets": 0}, {"ratio": -0.1}])
def test_rejects_bad_schedules(bad):
    args = {"ratio": 0.9, "n_resets": MONTHLY} | bad
    with pytest.raises(ValueError):
        ratchet_put_mc(S0, K0, R, Q, SIGMA, T, args["ratio"], args["n_resets"], DAILY, 1_000, SEED)
