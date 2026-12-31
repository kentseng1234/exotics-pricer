"""Monte Carlo engine: geometric Brownian motion paths and a price-with-error helper."""

import numpy as np


def _check_paths_and_vol(n_paths, sigma, antithetic):
    """Checks both simulators share: a whole, positive number of paths (even, so the mirror
    pairs work out, when antithetic=True) and a volatility that isn't negative."""
    if not isinstance(n_paths, (int, np.integer)) or n_paths < 1:
        raise ValueError(f"n_paths must be a positive integer, got {n_paths!r}")
    if antithetic and n_paths % 2:
        raise ValueError("n_paths must be even when antithetic=True")
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")


def simulate_gbm(S0, r, q, sigma, T, n_steps, n_paths, seed, antithetic=True):
    """Simulate log-prices of a GBM under the risk-neutral measure.

    Returns an array of shape (n_paths, n_steps + 1). Column 0 is log(S0) on every path;
    column i is the log-price at time i * T / n_steps.

    Each step adds (r - q - sigma^2 / 2) dt + sigma sqrt(dt) Z with Z standard normal.
    With antithetic=True the normals for the second half of the paths are the negatives
    of the first half, so path i and path i + n_paths / 2 are mirror images.
    """
    if not isinstance(n_steps, (int, np.integer)) or n_steps < 1:
        raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}")
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    _check_paths_and_vol(n_paths, sigma, antithetic)
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    if antithetic:
        half = rng.standard_normal((n_paths // 2, n_steps))
        z = np.vstack([half, -half])
    else:
        z = rng.standard_normal((n_paths, n_steps))
    increments = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.empty((n_paths, n_steps + 1))
    log_paths[:, 0] = np.log(S0)
    log_paths[:, 1:] = np.log(S0) + np.cumsum(increments, axis=1)
    return log_paths


def mc_estimate(values, discount=1.0, antithetic=True):
    """Discounted mean of per-path values and its standard error.

    With antithetic paths the two halves are not independent, so the error is computed
    from the n_paths / 2 averages of each mirror pair, which are independent.
    """
    values = discount * np.asarray(values, dtype=float)
    if antithetic:
        n = len(values) // 2
        values = 0.5 * (values[:n] + values[n:])
    return values.mean(), values.std(ddof=1) / np.sqrt(len(values))


def simulate_gbm_at(S0, r, q, sigma, times, n_paths, seed, antithetic=True):
    """Like simulate_gbm, but on any increasing grid of times (in years, after 0).

    Returns log-prices of shape (n_paths, len(times) + 1), column 0 being log(S0). Step k
    adds (r - q - sigma^2 / 2) dt_k + sigma sqrt(dt_k) Z with dt_k = times[k] - times[k - 1].
    With an equally spaced grid it draws the same normals as simulate_gbm for the same seed.
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) == 0 or times[0] <= 0 or np.any(np.diff(times) <= 0):
        raise ValueError("times must be a non-empty, strictly increasing array of positive times")
    _check_paths_and_vol(n_paths, sigma, antithetic)
    rng = np.random.default_rng(seed)
    dt = np.diff(times, prepend=0.0)
    if antithetic:
        half = rng.standard_normal((n_paths // 2, len(times)))
        z = np.vstack([half, -half])
    else:
        z = rng.standard_normal((n_paths, len(times)))
    increments = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.empty((n_paths, len(times) + 1))
    log_paths[:, 0] = np.log(S0)
    log_paths[:, 1:] = np.log(S0) + np.cumsum(increments, axis=1)
    return log_paths
