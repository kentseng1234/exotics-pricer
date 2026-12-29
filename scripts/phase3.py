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
        ("Mid-period (6 weeks before)", AutocallTerms(first_obs=0.125), BLUE),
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


def main():
    OUT.mkdir(exist_ok=True)
    print(plot_fair_coupon_vs_vol())
    print(plot_delta_gamma_near_observation())


if __name__ == "__main__":
    main()
