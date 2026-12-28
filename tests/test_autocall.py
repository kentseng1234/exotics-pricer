import numpy as np
import pytest

from pricers.autocall import AutocallTerms, simulate_observations

R, Q, SIGMA = 0.05, 0.015, 0.25
TERMS = AutocallTerms()


def test_default_terms_are_quarterly_over_three_years():
    assert TERMS.n_obs == 12
    np.testing.assert_allclose(TERMS.obs_times, np.arange(1, 13) * 0.25)


@pytest.mark.parametrize(
    "bad",
    [
        {"maturity": 3.1},
        {"periods_per_year": 0},
        {"knock_in_barrier": 0.8},
        {"coupon_barrier": 1.1},
    ],
)
def test_rejects_inconsistent_terms(bad):
    with pytest.raises(ValueError):
        AutocallTerms(**bad)


@pytest.mark.parametrize("steps_per_period", [1, 63])
def test_observations_land_on_the_grid(steps_per_period):
    obs, log_paths = simulate_observations(100.0, R, Q, SIGMA, TERMS, 1_000, 3, steps_per_period)
    assert obs.shape == (1_000, 12)
    assert log_paths.shape == (1_000, 12 * steps_per_period + 1)
    # Observation i is grid column (i + 1) * steps_per_period.
    np.testing.assert_allclose(np.log(obs[:, 0]), log_paths[:, steps_per_period])
    np.testing.assert_allclose(np.log(obs[:, -1]), log_paths[:, -1])


def test_observed_prices_have_the_right_forward():
    obs, _ = simulate_observations(100.0, R, Q, SIGMA, TERMS, 200_000, 4)
    forwards = 100.0 * np.exp((R - Q) * TERMS.obs_times)
    errors = obs.std(axis=0) / np.sqrt(len(obs))
    assert np.all(np.abs(obs.mean(axis=0) - forwards) < 3 * errors)
