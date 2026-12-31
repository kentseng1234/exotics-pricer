import numpy as np
import pytest

from pricers.bs import bs_put
from pricers.mc import mc_estimate, simulate_gbm

S0, K, R, Q, SIGMA, T = 100.0, 100.0, 0.05, 0.0, 0.25, 1.0


def test_paths_have_the_right_shape_and_start_at_spot():
    paths = simulate_gbm(S0, R, Q, SIGMA, T, n_steps=12, n_paths=1000, seed=1)
    assert paths.shape == (1000, 13)
    assert np.all(paths[:, 0] == np.log(S0))


def test_antithetic_paths_are_mirror_images():
    paths = simulate_gbm(S0, R, Q, SIGMA, T, n_steps=5, n_paths=10, seed=1)
    drift = (R - Q - 0.5 * SIGMA**2) * np.arange(6) * T / 5
    shock = paths - np.log(S0) - drift
    np.testing.assert_allclose(shock[:5], -shock[5:], atol=1e-12)


def test_same_seed_gives_same_paths():
    a = simulate_gbm(S0, R, Q, SIGMA, T, 10, 100, seed=7)
    b = simulate_gbm(S0, R, Q, SIGMA, T, 10, 100, seed=7)
    np.testing.assert_array_equal(a, b)


def test_odd_path_count_rejected_with_antithetic():
    with pytest.raises(ValueError):
        simulate_gbm(S0, R, Q, SIGMA, T, 10, 101, seed=1)


@pytest.mark.parametrize("q", [0.0, 0.02])
def test_mean_terminal_price_is_the_forward(q):
    paths = simulate_gbm(S0, R, q, SIGMA, T, n_steps=1, n_paths=200_000, seed=2)
    mean, se = mc_estimate(np.exp(paths[:, -1]))
    assert abs(mean - S0 * np.exp((R - q) * T)) < 2 * se


def test_vanilla_put_matches_black_scholes():
    paths = simulate_gbm(S0, R, Q, SIGMA, T, n_steps=1, n_paths=200_000, seed=3)
    payoff = np.maximum(K - np.exp(paths[:, -1]), 0.0)
    price, se = mc_estimate(payoff, discount=np.exp(-R * T))
    assert abs(price - bs_put(S0, K, R, Q, SIGMA, T)) < 2 * se
    assert se < 0.02


def test_quadrupling_paths_halves_the_error():
    def put_se(n):
        paths = simulate_gbm(S0, R, Q, SIGMA, T, 1, n, seed=4)
        return mc_estimate(np.maximum(K - np.exp(paths[:, -1]), 0.0), np.exp(-R * T))[1]

    ratio = put_se(400_000) / put_se(100_000)
    assert ratio == pytest.approx(0.5, abs=0.03)


@pytest.mark.parametrize(
    "bad",
    [{"n_steps": 0}, {"n_steps": 2.5}, {"n_paths": -10}, {"n_paths": 100.0}, {"T": 0.0}, {"sigma": -0.1}],
)
def test_rejects_bad_grid_and_inputs(bad):
    args = {"S0": S0, "r": R, "q": Q, "sigma": SIGMA, "T": T, "n_steps": 10, "n_paths": 100, "seed": 1} | bad
    with pytest.raises(ValueError):
        simulate_gbm(**args)


def test_uneven_grid_simulator_matches_the_even_one_on_an_even_grid():
    from pricers.mc import simulate_gbm_at

    even = simulate_gbm(S0, R, Q, SIGMA, T, 12, 1_000, seed=9)
    general = simulate_gbm_at(S0, R, Q, SIGMA, np.arange(1, 13) / 12, 1_000, seed=9)
    np.testing.assert_allclose(general, even, rtol=0, atol=1e-12)


def test_uneven_grid_simulator_has_the_right_forward_on_each_date():
    from pricers.mc import simulate_gbm_at

    times = np.array([1 / 252, 0.1, 0.35, 1.0])
    paths = simulate_gbm_at(S0, R, Q, SIGMA, times, 200_000, seed=10)
    for col, t in enumerate(times, start=1):
        mean, se = mc_estimate(np.exp(paths[:, col]))
        assert abs(mean - S0 * np.exp((R - Q) * t)) < 3 * se


@pytest.mark.parametrize("times", [[], [0.0, 1.0], [0.5, 0.4], [[0.1, 0.2]]])
def test_uneven_grid_simulator_rejects_bad_times(times):
    from pricers.mc import simulate_gbm_at

    with pytest.raises(ValueError):
        simulate_gbm_at(S0, R, Q, SIGMA, times, 10, seed=1)


@pytest.mark.parametrize(
    "bad", [{"n_paths": 0}, {"n_paths": -10}, {"n_paths": 100.0}, {"n_paths": 101}, {"sigma": -0.1}]
)
def test_uneven_grid_simulator_rejects_bad_path_counts_and_vol(bad):
    # The same checks as simulate_gbm. Before them, 0 paths quietly gave an empty array (and
    # a NaN autocall price) and a negative vol was accepted as if it were positive.
    from pricers.mc import simulate_gbm_at

    args = {"S0": S0, "r": R, "q": Q, "sigma": SIGMA, "times": [0.5, 1.0], "n_paths": 100, "seed": 1} | bad
    with pytest.raises(ValueError):
        simulate_gbm_at(**args)
