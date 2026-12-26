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
from pricers.tree import crr_params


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


def ratchet_put_tree(S0, K0, r, q, sigma, T, ratio, n_resets, n):
    """Ratchet put on an n-step CRR tree with a "high on reset dates" state.

    Same state as the lookback tree: node (i, j, k) has stock S0 u^(2j - i) and recorded
    high S0 u^k. The difference is that k only updates when the step lands on a reset date,
    and then it updates on both branches, because the new price is observed whether the
    stock went up or down:

      step i -> i + 1 lands on a reset:   up   -> (j + 1, max(k, 2j + 1 - i))
                                          down -> (j,     max(k, 2j - 1 - i))
      otherwise:                          up   -> (j + 1, k),  down -> (j, k)

    The high can rise unobserved between resets and then dip; only reset-date prices count.
    Terminal value is max(max(K0, ratio S0 u^k) - S, 0). n must be a multiple of n_resets.
    """
    if n_resets < 1 or n % n_resets:
        raise ValueError(f"n ({n}) must be a positive multiple of n_resets ({n_resets})")
    if not 0.0 <= ratio:
        raise ValueError(f"ratio must be non-negative, got {ratio}")
    _, u, _, p, disc = crr_params(r, q, sigma, T, n)
    every = n // n_resets

    j = np.arange(n + 1)[:, None]
    k = np.arange(n + 1)[None, :]
    strike = np.maximum(K0, ratio * S0 * u**k)
    values = np.maximum(strike - S0 * u ** (2 * j - n), 0.0)  # indexed [j, k]

    for i in range(n - 1, -1, -1):
        j = np.arange(i + 1)[:, None]
        k = np.arange(i + 1)[None, :]
        if (i + 1) % every == 0:
            k_up = np.maximum(k, 2 * j + 1 - i)
            k_down = np.maximum(k, 2 * j - 1 - i)
        else:
            k_up = k_down = np.broadcast_to(k, (i + 1, i + 1))
        values = disc * (p * values[j + 1, k_up] + (1 - p) * values[j, k_down])
    return values[0, 0]
