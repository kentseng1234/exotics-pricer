"""Autocallable note: terms, simulation on the observation dates, pricing, and Greeks.

The note pays a coupon on each observation date where the stock is at or above the coupon
barrier, redeems early at par on the first date (before maturity) where the stock is at or
above the autocall barrier, and at maturity hands the investor the stock's loss if it has
fallen below the knock-in barrier. Barriers are fractions of the initial fixing level.
"""

from dataclasses import dataclass

import numpy as np

from pricers.mc import mc_estimate, simulate_gbm_at


@dataclass(frozen=True)
class AutocallTerms:
    """Contract terms. The defaults are the 3-year quarterly note used throughout.

    coupon is per period, as a fraction of notional (0.0288 = 2.88% a quarter).
    memory: missed coupons are paid later, when the coupon condition is next met.
    non_call_periods: no autocall check on the first this-many observation dates.
    american_knock_in: the loss is triggered by any daily close below the knock-in barrier
    during the life (plus S_T below the initial level), not just by the final price.
    first_obs: years until the first observation, the rest following every period. None
    (the default) is a new note, one full period away. Setting it to, say, one day prices
    the note just before an observation date.
    """

    maturity: float = 3.0
    periods_per_year: int = 4
    coupon: float = 0.0288
    autocall_barrier: float = 1.00
    coupon_barrier: float = 0.70
    knock_in_barrier: float = 0.60
    notional: float = 100.0
    initial_level: float = 100.0
    memory: bool = False
    non_call_periods: int = 0
    american_knock_in: bool = False
    first_obs: float | None = None

    def __post_init__(self):
        # The schedule comes first: the other checks divide by or compare against it.
        n = self.maturity * self.periods_per_year
        if self.maturity <= 0 or self.periods_per_year < 1 or abs(n - round(n)) > 1e-9:
            raise ValueError("maturity x periods_per_year must be a positive whole number of periods")
        if not 0 <= self.non_call_periods < n:
            raise ValueError("non_call_periods must be between 0 and the number of periods minus 1")
        if self.first_obs is not None and not 0 < self.first_obs <= 1.0 / self.periods_per_year:
            raise ValueError("first_obs must be in (0, one period]")
        if not 0 < self.knock_in_barrier <= self.coupon_barrier <= self.autocall_barrier:
            raise ValueError("barriers must satisfy 0 < knock-in <= coupon <= autocall")

    @property
    def n_obs(self):
        return int(round(self.maturity * self.periods_per_year))

    @property
    def obs_times(self):
        """Observation times in years: first_obs, first_obs + 1/f, ...; for a new note
        1/f, 2/f, ..., maturity."""
        period = 1.0 / self.periods_per_year
        first = period if self.first_obs is None else self.first_obs
        return first + np.arange(self.n_obs) * period


def simulate_observations(spot, r, q, sigma, terms, n_paths, seed, steps_per_period=1):
    """Stock prices on the observation dates, shape (n_paths, n_obs).

    The simulation grid has steps_per_period steps between observations (and a
    proportional number, at least one, before a shortened first one), so every observation
    date falls exactly on a grid point. Also returns the full log-price grid, which a
    daily-monitored knock-in needs.
    """
    if steps_per_period < 1:
        raise ValueError(f"steps_per_period must be at least 1, got {steps_per_period}")
    obs_times = terms.obs_times
    period = 1.0 / terms.periods_per_year
    first_steps = max(1, int(np.ceil(round(obs_times[0] / period * steps_per_period, 9))))
    grid = [np.linspace(0.0, obs_times[0], first_steps + 1)[1:]]
    for start, end in zip(obs_times[:-1], obs_times[1:]):
        grid.append(np.linspace(start, end, steps_per_period + 1)[1:])
    times = np.concatenate(grid)
    log_paths = simulate_gbm_at(spot, r, q, sigma, times, n_paths, seed)
    obs_columns = first_steps + steps_per_period * np.arange(terms.n_obs)
    obs = np.exp(log_paths[:, obs_columns])
    return obs, log_paths


@dataclass
class AutocallResult:
    """Output of price_autocall. price and std_error are per note (notional terms)."""

    price: float
    std_error: float
    pv_principal: np.ndarray  # per path: discounted principal repaid
    pv_coupon_units: np.ndarray  # per path: sum of discount factors on dates a coupon was paid
    discount_factors: np.ndarray  # per observation date
    end_index: np.ndarray  # per path: index of the observation date on which the note ended
    loss_at_maturity: np.ndarray  # per path: ran to maturity and finished below the knock-in
    obs_times: np.ndarray
    notional: float

    @property
    def end_probabilities(self):
        """Probability the note ends on each observation date (called early, or at maturity)."""
        return np.bincount(self.end_index, minlength=len(self.obs_times)) / len(self.end_index)

    @property
    def prob_called_early(self):
        return float(np.mean(self.end_index < len(self.obs_times) - 1))

    @property
    def prob_loss(self):
        return float(np.mean(self.loss_at_maturity))

    @property
    def fair_coupon(self):
        """Coupon per period that makes the note worth exactly its notional on these paths.

        The price is mean(pv_principal) + coupon x notional x mean(pv_coupon_units), and the
        coupon units don't depend on the coupon's size, so setting price = notional is one
        division on the same simulation.
        """
        return (self.notional - self.pv_principal.mean()) / (self.notional * self.pv_coupon_units.mean())

    @property
    def expected_life(self):
        """Average time in years until the note redeems."""
        return float(np.mean(self.obs_times[self.end_index]))


# Trading days per quarter, used to monitor an American knock-in on a daily grid.
DAILY_STEPS_PER_QUARTER = 63


def price_autocall(spot, r, q, sigma, terms, n_paths, seed, funding_spread=0.01, steps_per_period=None):
    """Monte Carlo price of the autocallable note.

    Walk through the observation dates keeping, for every path, whether the note is still
    alive, the present value of principal repaid, and the number of coupons paid, each
    weighted by its discount factor (pv_coupon_units). On each date:

      * alive and at or above the coupon barrier: a coupon is paid (with memory, plus any
        coupons missed since the last one paid).
      * inside the non-call period (the first non_call_periods dates): no autocall check.
      * alive, not the last date, at or above the autocall barrier: the note redeems at par
        and the path dies.
      * last date, still alive: redeem at notional x S_T / S_0 if below the knock-in
        barrier, otherwise at notional. With an American knock-in the loss applies instead
        if the stock closed below the barrier on any day and S_T is below S_0.

    steps_per_period defaults to 1 (only the observation dates are needed), or a daily grid
    for an American knock-in.

    Cash flows are discounted at r + funding_spread: the note is the issuer's debt.
    Price per path = pv_principal + coupon x notional x pv_coupon_units. The coupon only
    enters at the end, which is why the price is linear in it.
    """
    if steps_per_period is None:
        steps_per_period = (
            round(DAILY_STEPS_PER_QUARTER * 4 / terms.periods_per_year) if terms.american_knock_in else 1
        )
    obs, log_paths = simulate_observations(spot, r, q, sigma, terms, n_paths, seed, steps_per_period)
    levels = obs / terms.initial_level
    discount = np.exp(-(r + funding_spread) * terms.obs_times)

    alive = np.ones(n_paths, dtype=bool)
    pv_principal = np.zeros(n_paths)
    pv_coupon_units = np.zeros(n_paths)
    missed = np.zeros(n_paths)  # coupons owed under the memory feature
    last = terms.n_obs - 1
    end_index = np.full(n_paths, last)
    loss_at_maturity = np.zeros(n_paths, dtype=bool)
    for i in range(terms.n_obs):
        level = levels[:, i]
        pays_coupon = alive & (level >= terms.coupon_barrier)
        if terms.memory:
            # Pay this coupon plus every one missed since the last payment.
            pv_coupon_units[pays_coupon] += discount[i] * (1.0 + missed[pays_coupon])
            missed[pays_coupon] = 0.0
            missed[alive & ~pays_coupon] += 1.0
        else:
            pv_coupon_units[pays_coupon] += discount[i]
        if i < terms.non_call_periods:
            continue  # inside the non-call period: no autocall check yet
        if i < last:
            called = alive & (level >= terms.autocall_barrier)
            pv_principal[called] += terms.notional * discount[i]
            end_index[called] = i
            alive &= ~called
        else:
            if terms.american_knock_in:
                touched = np.exp(log_paths.min(axis=1)) < terms.knock_in_barrier * terms.initial_level
                knocked_in = touched & (level < 1.0)
            else:
                knocked_in = level < terms.knock_in_barrier
            redemption = np.where(knocked_in, terms.notional * level, terms.notional)
            pv_principal[alive] += redemption[alive] * discount[i]
            loss_at_maturity = alive & knocked_in

    values = pv_principal + terms.coupon * terms.notional * pv_coupon_units
    price, se = mc_estimate(values)
    return AutocallResult(
        price, se, pv_principal, pv_coupon_units, discount, end_index, loss_at_maturity, terms.obs_times,
        terms.notional,
    )


@dataclass(frozen=True)
class AutocallGreeks:
    price: float
    delta: float  # per 1.00 move in spot, on the note's notional
    gamma: float  # change in delta per 1.00 move in spot
    vega: float  # per 1 vol point (0.01)


def greeks(spot, r, q, sigma, terms, n_paths, seed, funding_spread=0.01, spot_bump=0.01, vol_bump=0.01):
    """Bump-and-reprice Greeks of the autocall.

    Spot is bumped up and down by spot_bump (1%) and vol up by vol_bump (one point); every
    reprice uses the same seed, so the same random numbers drive all four runs and the
    differences measure the bump rather than simulation noise.

        delta = (V(S + h) - V(S - h)) / 2h            central difference
        gamma = (V(S + h) - 2 V(S) + V(S - h)) / h^2  second difference
        vega  = V(sigma + 0.01) - V(sigma)            forward difference, per vol point
    """
    def value(s, vol):
        return price_autocall(s, r, q, vol, terms, n_paths, seed, funding_spread).price

    h = spot * spot_bump
    base = value(spot, sigma)
    up = value(spot + h, sigma)
    down = value(spot - h, sigma)
    vol_up = value(spot, sigma + vol_bump)
    return AutocallGreeks(
        price=base,
        delta=(up - down) / (2 * h),
        gamma=(up - 2 * base + down) / h**2,
        vega=(vol_up - base) * (0.01 / vol_bump),
    )


def greeks_vs_spot(spots, r, q, sigma, terms, n_paths, seed, funding_spread=0.01):
    """Price, delta, gamma and vega across a range of spots, as arrays (same seed for all)."""
    results = [greeks(s, r, q, sigma, terms, n_paths, seed, funding_spread) for s in spots]
    return {
        "spot": np.asarray(spots, dtype=float),
        "price": np.array([g.price for g in results]),
        "delta": np.array([g.delta for g in results]),
        "gamma": np.array([g.gamma for g in results]),
        "vega": np.array([g.vega for g in results]),
    }
