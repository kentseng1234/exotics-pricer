import numpy as np
import pytest

from pricers.autocall import AutocallTerms, greeks, greeks_vs_spot, price_autocall, simulate_observations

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


@pytest.mark.parametrize(
    "bad", [{"periods_per_year": 0}, {"periods_per_year": 0, "first_obs": 0.1}, {"maturity": -1.0}]
)
def test_a_bad_schedule_is_reported_as_a_bad_schedule(bad):
    # Checked before anything that divides by the schedule or counts its periods.
    with pytest.raises(ValueError, match="whole number of periods"):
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


SPREAD = 0.01
TINY_VOL = 1e-8


def test_spot_at_initial_with_no_vol_is_called_on_the_first_date():
    # The stock drifts up from 100, so it is above the autocall barrier on date 1:
    # one coupon plus par, discounted a quarter at r + spread.
    result = price_autocall(100.0, R, Q, TINY_VOL, TERMS, 1_000, 1)
    expected = (100.0 + TERMS.coupon * 100.0) * np.exp(-(R + SPREAD) * 0.25)
    assert result.price == pytest.approx(expected, abs=1e-6)


def test_spot_at_40_with_no_vol_pays_nothing_and_takes_the_loss():
    # The stock creeps from 40 to 40 e^{(r - q) 3}, never near the 70% coupon barrier,
    # and finishes below the 60% knock-in: the investor gets 100 x S_T / 100.
    result = price_autocall(40.0, R, Q, TINY_VOL, TERMS, 1_000, 1)
    s_t = 40.0 * np.exp((R - Q) * 3.0)
    expected = 100.0 * s_t / 100.0 * np.exp(-(R + SPREAD) * 3.0)
    assert result.price == pytest.approx(expected, abs=1e-6)
    assert np.all(result.pv_coupon_units == 0.0)


def test_spot_at_65_with_no_vol_has_no_loss_but_no_coupons_until_it_crosses():
    # Between the knock-in (60) and coupon barrier (70) the note returns par at maturity.
    terms = AutocallTerms(coupon=0.0)
    result = price_autocall(65.0, 0.0, 0.0, TINY_VOL, terms, 1_000, 1)
    assert result.price == pytest.approx(100.0 * np.exp(-SPREAD * 3.0), abs=1e-6)


def test_price_is_linear_in_the_coupon():
    low = price_autocall(100.0, R, Q, SIGMA, AutocallTerms(coupon=0.01), 20_000, 5)
    high = price_autocall(100.0, R, Q, SIGMA, AutocallTerms(coupon=0.03), 20_000, 5)
    np.testing.assert_array_equal(low.pv_coupon_units, high.pv_coupon_units)
    slope = (high.price - low.price) / 0.02
    assert slope == pytest.approx(100.0 * low.pv_coupon_units.mean(), rel=1e-10)


def test_base_case_price_is_near_par_and_has_a_small_error():
    result = price_autocall(100.0, R, Q, SIGMA, TERMS, 200_000, 6)
    assert 95.0 < result.price < 105.0
    assert result.std_error < 0.05


@pytest.fixture(scope="module")
def base_case():
    return price_autocall(100.0, R, Q, SIGMA, TERMS, 200_000, 6)


def test_about_half_are_called_on_the_first_date(base_case):
    assert base_case.end_probabilities[0] == pytest.approx(0.50, abs=0.02)


def test_about_84_percent_are_called_early(base_case):
    assert base_case.prob_called_early == pytest.approx(0.84, abs=0.02)


def test_about_6_percent_lose_money_at_maturity(base_case):
    assert base_case.prob_loss == pytest.approx(0.06, abs=0.01)


def test_end_probabilities_add_up_and_life_is_sensible(base_case):
    probs = base_case.end_probabilities
    assert probs.sum() == pytest.approx(1.0, abs=1e-12)
    assert probs[-1] == pytest.approx(1.0 - base_case.prob_called_early, abs=1e-12)
    assert 0.25 < base_case.expected_life < 3.0


def test_zero_vol_cases_end_where_expected():
    called = price_autocall(100.0, R, Q, TINY_VOL, TERMS, 1_000, 1)
    assert called.end_probabilities[0] == 1.0 and called.expected_life == 0.25
    lost = price_autocall(40.0, R, Q, TINY_VOL, TERMS, 1_000, 1)
    assert lost.prob_loss == 1.0 and lost.expected_life == 3.0


def test_base_case_fair_coupon(base_case):
    assert base_case.fair_coupon == pytest.approx(0.0288, abs=0.0005)
    assert 4 * base_case.fair_coupon == pytest.approx(0.115, abs=0.002)


def test_repricing_at_the_fair_coupon_on_the_same_seed_gives_par(base_case):
    terms = AutocallTerms(coupon=base_case.fair_coupon)
    assert price_autocall(100.0, R, Q, SIGMA, terms, 200_000, 6).price == pytest.approx(100.0, abs=1e-6)


def test_repricing_at_the_fair_coupon_on_another_seed_is_par_within_error(base_case):
    terms = AutocallTerms(coupon=base_case.fair_coupon)
    other = price_autocall(100.0, R, Q, SIGMA, terms, 200_000, 99)
    # The fair coupon was itself estimated on seed 6, so both runs' errors count.
    combined = np.hypot(base_case.std_error, other.std_error)
    assert abs(other.price - 100.0) < 2 * combined


def discount(t):
    return np.exp(-(R + SPREAD) * np.asarray(t))


def test_memory_pays_missed_coupons_when_the_barrier_is_next_met():
    # From 65 with no vol the stock drifts at r - q and first reaches 70 between 2.0 and 2.25
    # years, so the first coupon is on date 9. With memory, date 9 also pays the 8 missed ones.
    times = TERMS.obs_times
    assert 65.0 * np.exp((R - Q) * times[7]) < 70.0 < 65.0 * np.exp((R - Q) * times[8])
    c = TERMS.coupon
    plain = price_autocall(65.0, R, Q, TINY_VOL, TERMS, 1_000, 1)
    memory = price_autocall(65.0, R, Q, TINY_VOL, AutocallTerms(memory=True), 1_000, 1)
    principal = 100.0 * discount(3.0)
    assert plain.price == pytest.approx(principal + c * 100.0 * discount(times[8:]).sum(), abs=1e-6)
    assert memory.price == pytest.approx(
        principal + c * 100.0 * (9 * discount(times[8]) + discount(times[9:]).sum()), abs=1e-6
    )


def test_non_call_period_delays_the_first_call():
    # From 100 with no vol the note is above the autocall level on every date, so with
    # four non-call periods it is called on date 5, after five coupons.
    terms = AutocallTerms(non_call_periods=4)
    result = price_autocall(100.0, R, Q, TINY_VOL, terms, 1_000, 1)
    times = TERMS.obs_times[:5]
    expected = 100.0 * discount(times[-1]) + TERMS.coupon * 100.0 * discount(times).sum()
    assert result.price == pytest.approx(expected, abs=1e-6)
    assert result.end_probabilities[4] == 1.0


def fair_annual(**changes):
    return 4 * price_autocall(100.0, R, Q, SIGMA, AutocallTerms(**changes), 200_000, 6).fair_coupon


def test_memory_lowers_the_fair_coupon(base_case):
    # Missed coupons are paid later, so each coupon unit is worth more and less is needed.
    assert fair_annual(memory=True) < 4 * base_case.fair_coupon - 0.005


def test_one_year_non_call_lowers_the_fair_coupon(base_case):
    # The investor collects coupons for at least a year even if the stock rallies.
    assert fair_annual(non_call_periods=4) < 4 * base_case.fair_coupon - 0.005


def test_knock_in_level_moves_the_fair_coupon_with_the_risk(base_case):
    # A higher knock-in means more losses at maturity, so the investor needs a higher coupon.
    assert fair_annual(knock_in_barrier=0.5) < 4 * base_case.fair_coupon < fair_annual(knock_in_barrier=0.7)


@pytest.mark.parametrize("bad", [{"non_call_periods": -1}, {"non_call_periods": 12}])
def test_rejects_bad_non_call_periods(bad):
    with pytest.raises(ValueError):
        AutocallTerms(**bad)


def test_american_knock_in_loses_on_every_path_the_european_one_does_and_more():
    # Same daily paths for both. A European knock-in (S_T below 60) implies the stock closed
    # below 60 and finished below 100, so the American loss set contains the European one.
    european = price_autocall(100.0, R, Q, SIGMA, TERMS, 50_000, 8, steps_per_period=63)
    american = price_autocall(100.0, R, Q, SIGMA, AutocallTerms(american_knock_in=True), 50_000, 8)
    assert np.all(american.loss_at_maturity[european.loss_at_maturity])
    assert american.prob_loss > european.prob_loss
    assert american.price < european.price


def test_american_knock_in_raises_the_fair_coupon(base_case):
    american = price_autocall(100.0, R, Q, SIGMA, AutocallTerms(american_knock_in=True), 100_000, 6)
    assert 4 * american.fair_coupon > 4 * base_case.fair_coupon + 0.005


@pytest.fixture(scope="module")
def trade_date_greeks():
    return greeks(100.0, R, Q, SIGMA, TERMS, 200_000, 6)


def test_trade_date_delta_is_between_zero_and_one(trade_date_greeks):
    # The investor is long the stock through the knock-in put, but capped by the autocall.
    assert 0.0 < trade_date_greeks.delta < 1.0


def test_trade_date_vega_is_negative(trade_date_greeks):
    # The investor has sold the knock-in put: more vol makes a loss more likely.
    assert trade_date_greeks.vega < 0.0


def test_same_seed_makes_greeks_stable():
    # Two different seeds should agree on delta to well within its size; without the
    # common seed each difference would be swamped by noise of order std_error / h.
    a = greeks(100.0, R, Q, SIGMA, TERMS, 100_000, 1)
    b = greeks(100.0, R, Q, SIGMA, TERMS, 100_000, 2)
    assert abs(a.delta - b.delta) < 0.05


ONE_DAY = 1 / 252


def test_shifted_observation_dates():
    terms = AutocallTerms(first_obs=ONE_DAY)
    np.testing.assert_allclose(terms.obs_times, ONE_DAY + 0.25 * np.arange(12))


@pytest.mark.parametrize("first_obs", [0.0, -0.1, 0.3])
def test_rejects_first_observation_outside_one_period(first_obs):
    with pytest.raises(ValueError):
        AutocallTerms(first_obs=first_obs)


def test_one_day_before_observation_with_no_vol_is_called_tomorrow():
    terms = AutocallTerms(first_obs=ONE_DAY)
    result = price_autocall(100.0, R, Q, TINY_VOL, terms, 1_000, 1)
    expected = (100.0 + TERMS.coupon * 100.0) * np.exp(-(R + SPREAD) * ONE_DAY)
    assert result.price == pytest.approx(expected, abs=1e-6)


def test_short_first_period_still_lands_on_the_grid_with_daily_steps():
    terms = AutocallTerms(first_obs=0.1)  # 25.2 days: rounded up to 26 daily steps
    obs, log_paths = simulate_observations(100.0, R, Q, SIGMA, terms, 1_000, 3, steps_per_period=63)
    assert log_paths.shape == (1_000, 26 + 63 * 11 + 1)
    np.testing.assert_allclose(np.log(obs[:, 0]), log_paths[:, 26])
    np.testing.assert_allclose(np.log(obs[:, 1]), log_paths[:, 26 + 63])
    np.testing.assert_allclose(np.log(obs[:, -1]), log_paths[:, -1])


# One day before an observation the coupon is a digital about to expire.
DAY_BEFORE = AutocallTerms(first_obs=ONE_DAY)
SIX_WEEKS_BEFORE = AutocallTerms(first_obs=30 / 252)


def test_delta_spikes_above_two_at_the_coupon_barrier_the_day_before():
    assert greeks(70.0, R, Q, SIGMA, DAY_BEFORE, 200_000, 6).delta > 2.0


def test_delta_vanishes_just_above_the_autocall_level_the_day_before():
    # Tomorrow it will almost surely be called: the note is fixed cash, 100 plus a coupon.
    assert abs(greeks(104.0, R, Q, SIGMA, DAY_BEFORE, 200_000, 6).delta) < 0.01


def test_gamma_flips_sign_across_the_coupon_barrier_the_day_before():
    below = greeks(69.0, R, Q, SIGMA, DAY_BEFORE, 200_000, 6).gamma
    above = greeks(71.0, R, Q, SIGMA, DAY_BEFORE, 200_000, 6).gamma
    assert below > 0.2 and above < -0.2


def test_six_weeks_before_everything_is_smooth():
    curve = greeks_vs_spot(np.arange(62.5, 80.0, 2.5), R, Q, SIGMA, SIX_WEEKS_BEFORE, 100_000, 6)
    assert curve["delta"].max() < 1.5
    assert np.abs(np.diff(curve["delta"])).max() < 0.2
    assert np.abs(curve["gamma"]).max() < 0.15


def test_vega_is_negative_across_spots_on_the_trade_date():
    curve = greeks_vs_spot([60.0, 75.0, 90.0, 100.0, 110.0], R, Q, SIGMA, TERMS, 100_000, 6)
    assert np.all(curve["vega"] < 0)
