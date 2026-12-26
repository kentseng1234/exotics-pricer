"""Ratchet put: a put whose strike resets upwards to a fraction of the running high.

The strike starts at K0. On each reset date it becomes

    max(current strike, ratio * highest price seen on reset dates so far),

so it can only go up. The payoff at T is max(K_T - S_T, 0). Reset dates are equally spaced,
n_resets of them over the life, the last one at T; the start date also counts as an
observation, so the running high is never below S0.

Two limits pin it down, since there is no closed form:
  ratio = 0: the strike never moves, so it is a vanilla put struck at K0.
  ratio = 1 (and K0 = S0): K_T is the high over the reset dates, so the payoff is
             M - S_T, a lookback put with n_resets fixings.
"""

import numpy as np

from pricers.mc import mc_estimate, simulate_gbm


def ratchet_put_mc(S0, K0, r, q, sigma, T, ratio, n_resets, n_steps, n_paths, seed):
    """Monte Carlo price of a ratchet put. Returns (price, standard error).

    Paths are simulated on n_steps equal steps (daily, say), and the reset dates are
    every n_steps / n_resets columns, starting from column 0.
    """
    if n_resets < 1 or n_steps % n_resets:
        raise ValueError(f"n_steps ({n_steps}) must be a positive multiple of n_resets ({n_resets})")
    if not 0.0 <= ratio:
        raise ValueError(f"ratio must be non-negative, got {ratio}")
    log_paths = simulate_gbm(S0, r, q, sigma, T, n_steps, n_paths, seed)
    reset_columns = log_paths[:, :: n_steps // n_resets]  # columns 0, m, 2m, ..., n_steps
    high = np.exp(reset_columns.max(axis=1))
    strike = np.maximum(K0, ratio * high)
    payoff = np.maximum(strike - np.exp(log_paths[:, -1]), 0.0)
    return mc_estimate(payoff, discount=np.exp(-r * T))
