"""Phase 3 plots: the autocallable note.

Run from the repo root:  python -m scripts.phase3
Writes PNGs to outputs/.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pricers.autocall import AutocallTerms, greeks_vs_spot, price_autocall
from scripts.phase1 import BLUE, INK, INK_SECONDARY, OUT, reference_line, style

# Base case for the note: 3 years, quarterly, barriers 100 / 70 / 60, 1.5% dividend yield,
# discounted at r plus a 1% funding spread.
SPOT, R, Q, SIGMA = 100.0, 0.05, 0.015, 0.25
SPREAD = 0.01
N_PATHS, SEED = 100_000, 2026

# Categorical slots 2 and 3 after blue, in fixed order
ORANGE = "#f47230"
AQUA = "#00b894"


def plot_fair_coupon_vs_vol():
    """Fair annual coupon against volatility for three knock-in levels, with the funding rate."""
    vols = np.arange(0.10, 0.4001, 0.025)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for knock_in, colour in ((0.70, ORANGE), (0.60, BLUE), (0.50, AQUA)):
        terms = AutocallTerms(knock_in_barrier=knock_in)
        coupons = [
            400 * price_autocall(SPOT, R, Q, v, terms, N_PATHS, SEED, SPREAD).fair_coupon for v in vols
        ]
        ax.plot(vols * 100, coupons, color=colour, linewidth=2, marker="o", markersize=4,
                label=f"knock-in {knock_in:.0%}")
        ax.annotate(f"{coupons[-1]:.1f}%", xy=(vols[-1] * 100, coupons[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    reference_line(ax, (R + SPREAD) * 100, "Funding rate r + spread (%):")
    ax.set_xlim(9, 42.5)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK_SECONDARY)
    style(ax, "Fair autocall coupon rises with vol: the investor is short the knock-in put",
          "Volatility (%)", "Fair coupon (% a year)")
    fig.tight_layout()
    path = OUT / "phase3_fair_coupon_vs_vol.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_delta_gamma_near_observation():
    """Delta and gamma against spot, one day before an observation date versus mid-period."""
    spots = np.arange(55.0, 130.5, 1.0)
    cases = (
        ("1 day before an observation", AutocallTerms(first_obs=1 / 252), ORANGE),
        ("Mid-period (1.5 months before)", AutocallTerms(first_obs=0.125), BLUE),
    )
    curves = [(label, greeks_vs_spot(spots, R, Q, SIGMA, terms, 200_000, SEED, SPREAD), colour)
              for label, terms, colour in cases]

    fig, (ax_d, ax_g) = plt.subplots(2, 1, figsize=(8, 7), dpi=150, sharex=True)
    for label, curve, colour in curves:
        ax_d.plot(curve["spot"], curve["delta"], color=colour, linewidth=2, label=label)
        ax_g.plot(curve["spot"], curve["gamma"], color=colour, linewidth=2, label=label)
    for ax in (ax_d, ax_g):
        for level in (70, 100):
            ax.axvline(level, color=INK_SECONDARY, linewidth=1, linestyle=":")
        ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    for level, name in ((70, "coupon barrier"), (100, "autocall level")):
        ax_d.annotate(name, xy=(level, 0), xycoords=("data", "axes fraction"), xytext=(4, 18),
                      textcoords="offset points", color=INK_SECONDARY, fontsize=9)
    day_before = curves[0][1]
    i = int(np.argmax(day_before["delta"]))
    ax_d.annotate(f"delta {day_before['delta'][i]:.2f} at {day_before['spot'][i]:.0f}",
                  xy=(day_before["spot"][i], day_before["delta"][i]), xytext=(10, -4),
                  textcoords="offset points", color=INK, fontsize=9)
    ax_d.legend(frameon=False, loc="center right", labelcolor=INK_SECONDARY)
    style(ax_d, "Autocall delta and gamma: a digital about to expire at 70, fixed cash above 100",
          "", "Delta (per 1.00 of spot)")
    style(ax_g, "", "Spot", "Gamma")
    fig.tight_layout()
    path = OUT / "phase3_delta_gamma_near_observation.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_vega_vs_spot():
    """Vega against spot on the trade date: negative everywhere, deepest around 75 to 80."""
    spots = np.arange(55.0, 130.5, 2.5)
    curve = greeks_vs_spot(spots, R, Q, SIGMA, AutocallTerms(), 200_000, SEED, SPREAD)
    i = int(np.argmin(curve["vega"]))

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(curve["spot"], curve["vega"], color=BLUE, linewidth=2, marker="o", markersize=4)
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    for level, name in ((60, "knock-in"), (70, "coupon"), (100, "autocall")):
        ax.axvline(level, color=INK_SECONDARY, linewidth=1, linestyle=":")
        ax.annotate(name, xy=(level, 0), xycoords=("data", "axes fraction"), xytext=(4, 6),
                    textcoords="offset points", color=INK_SECONDARY, fontsize=9)
    ax.annotate(f"{curve['vega'][i]:.2f} at spot {curve['spot'][i]:.1f}", xy=(curve["spot"][i], curve["vega"][i]),
                xytext=(10, -6), textcoords="offset points", color=INK, fontsize=9)
    style(ax, "Autocall vega on the trade date: negative everywhere (short the knock-in put)",
          "Spot", "Vega (price change per vol point)")
    fig.tight_layout()
    path = OUT / "phase3_vega_vs_spot.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_end_date_probabilities():
    """Probability of the note ending on each observation date, base case."""
    result = price_autocall(SPOT, R, Q, SIGMA, AutocallTerms(), 200_000, SEED, SPREAD)
    probs = result.end_probabilities * 100
    times = result.obs_times
    labels = [f"{t:g}" for t in times]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.bar(labels[:-1], probs[:-1], color=BLUE, width=0.7, edgecolor="white", linewidth=2)
    ax.bar(labels[-1:], probs[-1:], color=ORANGE, width=0.7, edgecolor="white", linewidth=2)
    for x, p in zip(labels, probs):
        ax.annotate(f"{p:.1f}%", xy=(x, p), xytext=(0, 3), textcoords="offset points", ha="center",
                    color=INK, fontsize=9)
    ax.annotate(
        f"Called early: {result.prob_called_early:.1%}   Loss at maturity: {result.prob_loss:.1%}"
        f"   Expected life: {result.expected_life:.2f} years",
        xy=(0.98, 0.92), xycoords="axes fraction", ha="right", color=INK, fontsize=9,
    )
    ax.annotate("held to maturity", xy=(labels[-1], probs[-1]), xytext=(0, 16), textcoords="offset points",
                ha="center", color=INK_SECONDARY, fontsize=9)
    style(ax, "When the autocall ends: half are called on the first date", "Observation date (years)",
          "Probability (%)")
    ax.grid(axis="x", visible=False)  # after style(), which turns the grid on
    fig.tight_layout()
    path = OUT / "phase3_end_date_probabilities.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    OUT.mkdir(exist_ok=True)
    print(plot_fair_coupon_vs_vol())
    print(plot_delta_gamma_near_observation())
    print(plot_vega_vs_spot())
    print(plot_end_date_probabilities())


if __name__ == "__main__":
    main()
