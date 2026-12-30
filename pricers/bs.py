"""Black-Scholes prices and Greeks (delta, gamma, vega, theta, rho) for European calls and puts
with a continuous dividend yield."""

import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, r, q, sigma, T):
    """d1 and d2 from the Black-Scholes formula.

    d1 = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T))
    d2 = d1 - sigma sqrt(T)
    """
    for name, value in (("S", S), ("K", K), ("sigma", sigma), ("T", T)):
        if np.any(np.asarray(value) <= 0):
            raise ValueError(f"{name} must be positive, got {value}")
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def bs_call(S, K, r, q, sigma, T):
    """European call: S e^{-qT} N(d1) - K e^{-rT} N(d2)."""
    d1, d2 = _d1_d2(S, K, r, q, sigma, T)
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put(S, K, r, q, sigma, T):
    """European put: K e^{-rT} N(-d2) - S e^{-qT} N(-d1)."""
    d1, d2 = _d1_d2(S, K, r, q, sigma, T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_delta(S, K, r, q, sigma, T, kind="call"):
    """Sensitivity of the price to the spot: e^{-qT} N(d1) for a call, -e^{-qT} N(-d1) for a put."""
    d1, _ = _d1_d2(S, K, r, q, sigma, T)
    if kind == "call":
        return np.exp(-q * T) * norm.cdf(d1)
    if kind == "put":
        return -np.exp(-q * T) * norm.cdf(-d1)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def bs_vega(S, K, r, q, sigma, T):
    """Sensitivity of the price to the volatility: S e^{-qT} phi(d1) sqrt(T), the same for calls and puts.

    Returned per unit of sigma, so divide by 100 for the change per vol point.
    """
    d1, _ = _d1_d2(S, K, r, q, sigma, T)
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def bs_gamma(S, K, r, q, sigma, T):
    """Sensitivity of delta to the spot: e^{-qT} phi(d1) / (S sigma sqrt(T)), the same for calls and puts."""
    d1, _ = _d1_d2(S, K, r, q, sigma, T)
    return np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))


def bs_theta(S, K, r, q, sigma, T, kind="call"):
    """Change in price per year of calendar time passing (minus the derivative in T).

    call: -S e^{-qT} phi(d1) sigma / (2 sqrt T) - r K e^{-rT} N(d2)  + q S e^{-qT} N(d1)
    put:  -S e^{-qT} phi(d1) sigma / (2 sqrt T) + r K e^{-rT} N(-d2) - q S e^{-qT} N(-d1)
    Divide by 365 for the change per day.
    """
    d1, d2 = _d1_d2(S, K, r, q, sigma, T)
    decay = -S * np.exp(-q * T) * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
    if kind == "call":
        return decay - r * K * np.exp(-r * T) * norm.cdf(d2) + q * S * np.exp(-q * T) * norm.cdf(d1)
    if kind == "put":
        return decay + r * K * np.exp(-r * T) * norm.cdf(-d2) - q * S * np.exp(-q * T) * norm.cdf(-d1)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def bs_rho(S, K, r, q, sigma, T, kind="call"):
    """Sensitivity of the price to the interest rate: K T e^{-rT} N(d2) for a call, -K T e^{-rT} N(-d2) for a put.

    Returned per unit of r, so divide by 100 for the change per percentage point.
    """
    _, d2 = _d1_d2(S, K, r, q, sigma, T)
    if kind == "call":
        return K * T * np.exp(-r * T) * norm.cdf(d2)
    if kind == "put":
        return -K * T * np.exp(-r * T) * norm.cdf(-d2)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
