"""Autocallable note: terms, simulation on the observation dates, and pricing.

The note pays a coupon on each observation date where the stock is at or above the coupon
barrier, redeems early at par on the first date (before maturity) where the stock is at or
above the autocall barrier, and at maturity hands the investor the stock's loss if it has
fallen below the knock-in barrier. Barriers are fractions of the initial fixing level.
"""

from dataclasses import dataclass

import numpy as np

from pricers.mc import simulate_gbm


@dataclass(frozen=True)
class AutocallTerms:
    """Contract terms. The defaults are the 3-year quarterly note used throughout.

    coupon is per period, as a fraction of notional (0.0288 = 2.88% a quarter).
    memory and non_call_periods are variations handled by the pricer in a later step.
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

    def __post_init__(self):
        n = self.maturity * self.periods_per_year
        if self.maturity <= 0 or self.periods_per_year < 1 or abs(n - round(n)) > 1e-9:
            raise ValueError("maturity x periods_per_year must be a positive whole number of periods")
        if not 0 < self.knock_in_barrier <= self.coupon_barrier <= self.autocall_barrier:
            raise ValueError("barriers must satisfy 0 < knock-in <= coupon <= autocall")

    @property
    def n_obs(self):
        return int(round(self.maturity * self.periods_per_year))

    @property
    def obs_times(self):
        """Observation times in years: 1/f, 2/f, ..., maturity."""
        return np.arange(1, self.n_obs + 1) / self.periods_per_year


def simulate_observations(spot, r, q, sigma, terms, n_paths, seed, steps_per_period=1):
    """Stock prices on the observation dates, shape (n_paths, n_obs).

    The simulation grid has steps_per_period steps between observations, so every
    observation date falls exactly on a grid point. Also returns the full log-price grid,
    which a daily-monitored knock-in needs.
    """
    if steps_per_period < 1:
        raise ValueError(f"steps_per_period must be at least 1, got {steps_per_period}")
    n_steps = terms.n_obs * steps_per_period
    log_paths = simulate_gbm(spot, r, q, sigma, terms.maturity, n_steps, n_paths, seed)
    obs = np.exp(log_paths[:, steps_per_period::steps_per_period])
    return obs, log_paths
