import itertools

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from pricers.bs import bs_put
from pricers.lookback import lookback_put_closed_form, lookback_put_mc, lookback_put_tree
from pricers.tree import crr_params, crr_vanilla

S0, R, Q, SIGMA, T = 100.0, 0.05, 0.0, 0.25, 1.0


def test_base_case():
    assert lookback_put_closed_form(S0, R, Q, SIGMA, T) == pytest.approx(18.72, abs=0.005)


def test_worth_more_than_the_at_the_money_put():
    # The payoff M - S_T is never below max(S0 - S_T, 0), since M >= S0 and M >= S_T.
    assert lookback_put_closed_form(S0, R, Q, SIGMA, T) > bs_put(S0, S0, R, Q, SIGMA, T)


def test_goes_to_zero_as_vol_vanishes():
    # With r > q and no vol the stock rises steadily, so the max is the final price.
    assert lookback_put_closed_form(S0, R, Q, 1e-4, T) == pytest.approx(0.0, abs=1e-4)


def test_goes_to_zero_as_expiry_shrinks():
    assert lookback_put_closed_form(S0, R, Q, SIGMA, 1e-8) == pytest.approx(0.0, abs=0.01)


def test_smooth_through_r_equals_q():
    below = lookback_put_closed_form(S0, R, R - 1e-4, SIGMA, T)
    at = lookback_put_closed_form(S0, R, R, SIGMA, T)
    above = lookback_put_closed_form(S0, R, R + 1e-4, SIGMA, T)
    assert np.isfinite(at)
    assert min(below, above) < at < max(below, above)


@pytest.mark.parametrize("s_max", [None, 120.0])
def test_r_equals_q_is_the_exact_limit_from_both_sides(s_max):
    # The r = q formula is the limit of the general one, so it must sit at the midpoint of the
    # general formula's values just either side (to within curvature, about 3e-9 here). The old
    # approach of moving q by 1e-6 was off by 4e-5 to 6e-5.
    at = lookback_put_closed_form(S0, R, R, SIGMA, T, s_max)
    below = lookback_put_closed_form(S0, R, R - 1e-5, SIGMA, T, s_max)
    above = lookback_put_closed_form(S0, R, R + 1e-5, SIGMA, T, s_max)
    assert at == pytest.approx(0.5 * (below + above), abs=1e-7)


def test_higher_running_max_is_worth_more():
    prices = [lookback_put_closed_form(S0, R, Q, SIGMA, T, s_max=m) for m in (100, 110, 130)]
    assert prices[0] < prices[1] < prices[2]


def test_very_high_running_max_is_a_forward():
    # If M is far above the stock it will almost surely stay the max: payoff M - S_T,
    # worth M e^{-rT} - S0 e^{-qT}.
    m = 1000.0
    expected = m * np.exp(-R * T) - S0 * np.exp(-Q * T)
    assert lookback_put_closed_form(S0, R, Q, SIGMA, T, s_max=m) == pytest.approx(expected, abs=1e-8)


def lookback_put_by_integration(s0, r, q, sigma, t, s_max):
    """The same price computed a second way, from the distribution of the running maximum.

    log(S_u / S0) = nu u + sigma W_u with nu = r - q - sigma^2 / 2. By the reflection principle
    its maximum X over [0, t] has, for x >= 0,

        P(X > x) = N((nu t - x) / (sigma sqrt t)) + e^{2 nu x / sigma^2} N((-nu t - x) / (sigma sqrt t)).

    With a = s_max / S0 the maximum at expiry is S0 max(a, e^X), and
    E[max(a, e^X)] = a + (integral from ln a to infinity of e^x P(X > x) dx).
    """
    a = s_max / s0
    nu = r - q - 0.5 * sigma**2
    sd = sigma * np.sqrt(t)

    def tail(x):
        return norm.cdf((nu * t - x) / sd) + np.exp(2 * nu * x / sigma**2) * norm.cdf((-nu * t - x) / sd)

    lo = np.log(a)
    hi = lo + 40 * sd + abs(nu) * t + 5  # the integrand is far below 1e-100 by here
    integral, _ = quad(lambda x: np.exp(x) * tail(x), lo, hi, limit=500, epsabs=1e-12, epsrel=1e-12)
    return np.exp(-r * t) * s0 * (a + integral) - s0 * np.exp(-q * t)


@pytest.mark.parametrize(
    "s0, r, q, sigma, t, s_max",
    [
        (100.0, 0.05, 0.00, 0.25, 1.0, 100.0),  # base case
        (100.0, 0.05, 0.03, 0.25, 1.0, 100.0),  # dividends
        (100.0, 0.02, 0.08, 0.25, 1.0, 100.0),  # q above r
        (100.0, 0.05, 0.05, 0.25, 1.0, 100.0),  # r = q
        (100.0, 0.05, 0.05, 0.25, 1.0, 120.0),  # r = q, running max above spot
        (100.0, 0.05, 0.00, 0.25, 1.0, 120.0),  # running max above spot
        (100.0, 0.01, 0.00, 0.40, 2.0, 105.0),  # high vol, two years
        (80.0, 0.05, 0.02, 0.15, 0.5, 95.0),  # low vol, six months
    ],
)
def test_closed_form_matches_direct_integration_of_the_running_max(s0, r, q, sigma, t, s_max):
    expected = lookback_put_by_integration(s0, r, q, sigma, t, s_max)
    assert lookback_put_closed_form(s0, r, q, sigma, t, s_max) == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("bad", [{"S0": 0.0}, {"sigma": 0.0}, {"T": -1.0}, {"s_max": 90.0}])
def test_rejects_bad_inputs(bad):
    args = {"S0": S0, "r": R, "q": Q, "sigma": SIGMA, "T": T} | bad
    with pytest.raises(ValueError):
        lookback_put_closed_form(**args)


def test_one_fixing_is_the_at_the_money_put():
    # max(S0, S_T) - S_T = max(S0 - S_T, 0)
    price, se = lookback_put_mc(S0, R, Q, SIGMA, T, n_fixings=1, n_paths=200_000, seed=11)
    assert abs(price - bs_put(S0, S0, R, Q, SIGMA, T)) < 2 * se


def test_price_rises_with_the_number_of_fixings():
    prices = [lookback_put_mc(S0, R, Q, SIGMA, T, n, 50_000, seed=11)[0] for n in (1, 2, 4, 12, 52)]
    assert all(a < b for a, b in zip(prices, prices[1:]))


def test_monthly_fixings():
    price, se = lookback_put_mc(S0, R, Q, SIGMA, T, n_fixings=12, n_paths=200_000, seed=11)
    assert abs(price - 14.29) < 3 * se


def test_daily_fixings_sit_below_the_continuous_formula():
    price, se = lookback_put_mc(S0, R, Q, SIGMA, T, n_fixings=252, n_paths=100_000, seed=11)
    closed = lookback_put_closed_form(S0, R, Q, SIGMA, T)
    assert abs(price - 17.67) < 3 * se
    assert price + 3 * se < closed
    assert 1 - price / closed == pytest.approx(0.056, abs=0.003)


@pytest.mark.parametrize("n_fixings", [1, 12, 52])
def test_bridge_recovers_the_continuous_formula_at_any_grid_size(n_fixings):
    price, se = lookback_put_mc(S0, R, Q, SIGMA, T, n_fixings, 200_000, seed=11, bridge=True)
    assert abs(price - lookback_put_closed_form(S0, R, Q, SIGMA, T)) < 2 * se


@pytest.mark.parametrize("n_fixings", [1, 12, 52])
def test_without_the_bridge_the_formula_is_never_reached(n_fixings):
    price, se = lookback_put_mc(S0, R, Q, SIGMA, T, n_fixings, 200_000, seed=11)
    assert price + 2 * se < lookback_put_closed_form(S0, R, Q, SIGMA, T)


def test_bridge_max_is_never_below_the_grid_max():
    # Same seed, same grid: the bridge can only add peaks between fixings.
    plain, _ = lookback_put_mc(S0, R, Q, SIGMA, T, 12, 20_000, seed=5)
    bridged, _ = lookback_put_mc(S0, R, Q, SIGMA, T, 12, 20_000, seed=5, bridge=True)
    assert bridged > plain


def test_tree_one_step_is_the_at_the_money_put():
    # Up: M = S = S0 u, payoff 0. Down: M = S0, S = S0 d, payoff S0 - S0 d.
    assert lookback_put_tree(S0, R, Q, SIGMA, T, 1) == pytest.approx(
        crr_vanilla(S0, S0, R, Q, SIGMA, T, 1), abs=1e-12
    )


@pytest.mark.parametrize("n", [3, 8])
def test_tree_matches_brute_force_over_every_path(n):
    # Enumerate all 2^n up/down sequences, weight by probability, and average M - S.
    _, u, d, p, disc = crr_params(R, Q, SIGMA, T, n)
    expected = 0.0
    for moves in itertools.product((0, 1), repeat=n):
        prices = S0 * np.cumprod([u if m else d for m in moves])
        payoff = max(S0, prices.max()) - prices[-1]
        expected += p ** sum(moves) * (1 - p) ** (n - sum(moves)) * payoff
    expected *= disc**n
    assert lookback_put_tree(S0, R, Q, SIGMA, T, n) == pytest.approx(expected, abs=1e-10)


def test_tree_rejects_a_negative_vol():
    # A negative vol swaps u and d, so the tracked max became the running min and the
    # payoff min - S_T is never positive: the 50-step tree used to return -19.22.
    with pytest.raises(ValueError, match="sigma must be positive"):
        lookback_put_tree(S0, R, Q, -SIGMA, T, 50)


def test_tree_converges_up_towards_the_formula():
    closed = lookback_put_closed_form(S0, R, Q, SIGMA, T)
    p200 = lookback_put_tree(S0, R, Q, SIGMA, T, 200)
    p800 = lookback_put_tree(S0, R, Q, SIGMA, T, 800)
    assert p200 == pytest.approx(17.7, abs=0.05)
    assert p800 == pytest.approx(18.2, abs=0.05)
    assert p200 < p800 < closed


def test_52_step_tree_is_worth_more_than_52_fixings():
    # A lattice walk's max is biased high relative to a Gaussian walk on the same dates.
    tree = lookback_put_tree(S0, R, Q, SIGMA, T, 52)
    mc, se = lookback_put_mc(S0, R, Q, SIGMA, T, 52, 200_000, seed=11)
    assert tree == pytest.approx(16.79, abs=0.01)
    assert abs(mc - 16.47) < 3 * se
    assert tree > mc + 3 * se
