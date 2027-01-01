"""Floating-strike lookback put, priced three ways: the Black-Scholes closed form (continuous
monitoring), Monte Carlo (discrete fixings, or continuous with a Brownian bridge), and a CRR
tree with a running-maximum state."""

import numpy as np
from scipy.stats import norm

from pricers.mc import mc_estimate, simulate_gbm
from pricers.tree import crr_params

# Below this gap between r and q, the r = q formula is used. The general formula's two a-terms
# grow like 1 / (r - q) and cancel, so closer than this they lose digits to rounding.
_RATE_GAP = 1e-8


def lookback_put_closed_form(S0, r, q, sigma, T, s_max=None):
    """Goldman-Sosin-Gatto price of a floating-strike lookback put (Hull, exotic options chapter).

    The payoff at T is M - S_T, where M is the highest price over the option's life.
    s_max is the maximum observed so far; at inception it is S0 (the default).

        b1 = [ln(M/S0) + (-r + q + sigma^2/2) T] / (sigma sqrt T)
        b2 = b1 - sigma sqrt T
        b3 = [ln(M/S0) + (r - q - sigma^2/2) T] / (sigma sqrt T)
        Y2 = 2 (r - q - sigma^2/2) ln(M/S0) / sigma^2
        a  = sigma^2 / (2 (r - q))

        price = M e^{-rT} [N(b1) - a e^{Y2} N(-b3)] + S0 e^{-qT} a N(-b2) - S0 e^{-qT} N(b2)

    When r = q, a is infinite, but the two terms containing it cancel to a finite limit
    (expand them to first order in r - q), which gives the exact r = q price:

        price = M e^{-rT} N(b1) - S0 e^{-qT} N(b2) + S0 e^{-qT} sigma sqrt(T) [phi(b2) - b2 N(-b2)]
    """
    for name, value in (("S0", S0), ("sigma", sigma), ("T", T)):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    M = S0 if s_max is None else s_max
    if M < S0:
        raise ValueError(f"s_max ({M}) cannot be below the current price S0 ({S0})")

    vol_sqrt_t = sigma * np.sqrt(T)
    log_m = np.log(M / S0)
    b1 = (log_m + (-r + q + 0.5 * sigma**2) * T) / vol_sqrt_t
    b2 = b1 - vol_sqrt_t
    if abs(r - q) < _RATE_GAP:
        return (
            M * np.exp(-r * T) * norm.cdf(b1)
            - S0 * np.exp(-q * T) * norm.cdf(b2)
            + S0 * np.exp(-q * T) * vol_sqrt_t * (norm.pdf(b2) - b2 * norm.cdf(-b2))
        )
    b3 = (log_m + (r - q - 0.5 * sigma**2) * T) / vol_sqrt_t
    y2 = 2.0 * (r - q - 0.5 * sigma**2) * log_m / sigma**2
    a = sigma**2 / (2.0 * (r - q))

    return (
        M * np.exp(-r * T) * (norm.cdf(b1) - a * np.exp(y2) * norm.cdf(-b3))
        + S0 * np.exp(-q * T) * a * norm.cdf(-b2)
        - S0 * np.exp(-q * T) * norm.cdf(b2)
    )


def lookback_put_mc(S0, r, q, sigma, T, n_fixings, n_paths, seed, bridge=False):
    """Monte Carlo price of a floating-strike lookback put. Returns (price, standard error).

    bridge=False: discrete monitoring. The maximum is taken over S0 and the n_fixings
    equally spaced dates T/n, ..., T. With one fixing the max is max(S0, S_T), so the
    payoff is max(S0 - S_T, 0): an at-the-money European put. More fixings raise the max.

    bridge=True: continuous monitoring. Between consecutive grid log-prices a and b, a
    distance dt apart, the path is a Brownian bridge, and the maximum of a Brownian bridge
    has a known distribution. Sampling U uniform on (0, 1),

        segment max = (a + b + sqrt((b - a)^2 - 2 sigma^2 dt log U)) / 2

    is an exact draw of that maximum. Taking the largest segment max over the path gives
    the true running max, so the price matches the closed form at any grid size.
    """
    log_paths = simulate_gbm(S0, r, q, sigma, T, n_fixings, n_paths, seed)
    if bridge:
        a, b = log_paths[:, :-1], log_paths[:, 1:]
        dt = T / n_fixings
        # A separate stream for the uniforms, so the paths are the same with or without the bridge.
        u = np.random.default_rng([seed, 1]).random(a.shape)
        u = 1.0 - u  # in (0, 1], so log(u) is finite
        segment_max = 0.5 * (a + b + np.sqrt((b - a) ** 2 - 2.0 * sigma**2 * dt * np.log(u)))
        log_max = segment_max.max(axis=1)
    else:
        log_max = log_paths.max(axis=1)
    payoff = np.exp(log_max) - np.exp(log_paths[:, -1])
    return mc_estimate(payoff, discount=np.exp(-r * T))


def lookback_put_tree(S0, r, q, sigma, T, n):
    """Floating-strike lookback put on an n-step CRR tree with a running-maximum state.

    A node after i steps is (j, k): j up-moves so far, stock S = S0 u^(2j - i), and running
    max M = S0 u^k. Since M >= S0 and M >= S, k runs from max(0, 2j - i) up to i.

    From (i, j, k):
      up-move   -> (j + 1, max(k, 2j + 1 - i))   the new price exponent is 2j + 1 - i
      down-move -> (j, k)                          the max cannot rise on a down-move

    Terminal value is M - S. Each backward step is one numpy expression over the whole
    (j, k) grid, using fancy indexing for the up-move lookup. Combinations of (j, k) that
    can't occur are computed too but never feed a reachable node, so they are harmless.

    Note: the tree monitors the max at every step, but a lattice walk's max is biased high
    compared with a Gaussian walk observed on the same dates, so an n-step tree is worth a
    little more than an n-fixing Monte Carlo contract.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    _, u, _, p, disc = crr_params(r, q, sigma, T, n)

    j = np.arange(n + 1)[:, None]
    k = np.arange(n + 1)[None, :]
    values = S0 * u**k - S0 * u ** (2 * j - n)  # shape (n + 1, n + 1), indexed [j, k]

    for i in range(n - 1, -1, -1):
        j = np.arange(i + 1)[:, None]
        k = np.arange(i + 1)[None, :]
        k_up = np.maximum(k, 2 * j + 1 - i)
        up = values[j + 1, k_up]
        down = values[j, k]
        values = disc * (p * up + (1 - p) * down)  # shape (i + 1, i + 1)
    return values[0, 0]
