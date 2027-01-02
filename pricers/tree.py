"""Cox-Ross-Rubinstein binomial tree for European and American vanilla options."""

import numpy as np


def crr_params(r, q, sigma, T, n):
    """Step size, up factor, down factor, risk-neutral up probability and one-step discount.

    u = exp(sigma sqrt(dt)), d = 1 / u, p = (exp((r - q) dt) - d) / (u - d).
    n must be a whole number of steps, and sigma and T must be positive: with no vol or no time
    u = d and p is undefined, and a negative vol swaps u and d, which the trees that track a
    running max can't handle.
    p must lie strictly between 0 and 1, otherwise the tree allows arbitrage.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    for name, value in (("sigma", sigma), ("T", T)):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(f"risk-neutral probability p = {p:.4f} is outside (0, 1); use more steps")
    return dt, u, d, p, np.exp(-r * dt)


def crr_vanilla(S0, K, r, q, sigma, T, n, kind="put", american=False):
    """Price a vanilla call or put on an n-step CRR tree by backward induction.

    Node (i, j) is after i steps with j up-moves, where the stock is S0 u^(2j - i).
    Vectorised over the nodes of each layer; the only Python loop is over the steps.
    """
    if kind == "call":
        sign = 1.0
    elif kind == "put":
        sign = -1.0
    else:
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    _, u, _, p, disc = crr_params(r, q, sigma, T, n)

    j = np.arange(n + 1)
    values = np.maximum(sign * (S0 * u ** (2 * j - n) - K), 0.0)
    for i in range(n - 1, -1, -1):
        values = disc * (p * values[1:] + (1 - p) * values[:-1])
        if american:
            j = np.arange(i + 1)
            exercise = np.maximum(sign * (S0 * u ** (2 * j - i) - K), 0.0)
            values = np.maximum(values, exercise)
    return values[0]
