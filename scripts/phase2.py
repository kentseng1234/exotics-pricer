"""Phase 2 plots: the ratchet put.

Run from the repo root:  python -m scripts.phase2
Writes PNGs to outputs/.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pricers.bs import bs_put
from pricers.mc import simulate_gbm
from pricers.ratchet import ratchet_put_mc, ratchet_put_tree
from scripts.phase1 import BLUE, INK, INK_SECONDARY, OUT, reference_line, style

# Base case, monthly resets on a daily grid
S0, K0, R, Q, SIGMA, T = 100.0, 100.0, 0.05, 0.0, 0.25, 1.0
MONTHLY, DAILY = 12, 252

# Categorical slots 2 and 3 after blue, in fixed order
ORANGE = "#f47230"
AQUA = "#00b894"


def plot_price_vs_ratio():
    """Tree price against the ratchet ratio for monthly resets, with Monte Carlo checks."""
    ratios = np.round(np.arange(0.0, 1.0001, 0.025), 3)
    tree = [ratchet_put_tree(S0, K0, R, Q, SIGMA, T, x, MONTHLY, DAILY) for x in ratios]
    mc_ratios = [0.0, 0.5, 0.7, 0.8, 0.9, 1.0]
    mc = [ratchet_put_mc(S0, K0, R, Q, SIGMA, T, x, MONTHLY, DAILY, 100_000, seed=2026) for x in mc_ratios]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(ratios, tree, color=BLUE, linewidth=2, label="Tree, 252 steps")
    ax.errorbar(
        mc_ratios, [p for p, _ in mc], yerr=[1.96 * se for _, se in mc], fmt="o", markersize=7,
        color=ORANGE, markeredgecolor="white", markeredgewidth=1.5, elinewidth=1.5, label="Monte Carlo, 95% CI",
    )
    reference_line(ax, bs_put(S0, K0, R, Q, SIGMA, T), "Vanilla put")
    for x in (0.8, 0.9, 1.0):
        y = tree[int(round(x / 0.025))]
        ax.annotate(f"{x:.1f}: {y:.2f}", xy=(x, y), xytext=(-10, 6), textcoords="offset points",
                    ha="right", color=INK, fontsize=9)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK_SECONDARY)
    style(ax, "Ratchet put vs ratio (monthly resets): flat until ~75%, then steep",
          "Ratio (new strike = ratio x running high)", "Price")
    fig.tight_layout()
    path = OUT / "phase2_price_vs_ratio.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_price_vs_frequency():
    """Monte Carlo price against the number of resets per year, for three ratios."""
    resets = [1, 2, 4, 6, 12, 36, 84, 252]  # all divide the 252-day grid
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for ratio, colour in ((1.0, BLUE), (0.9, ORANGE), (0.8, AQUA)):
        prices = [ratchet_put_mc(S0, K0, R, Q, SIGMA, T, ratio, m, DAILY, 100_000, seed=2026)[0] for m in resets]
        ax.plot(resets, prices, color=colour, linewidth=2, marker="o", markersize=5, label=f"ratio {ratio:.1f}")
        ax.annotate(f"{prices[-1]:.2f}", xy=(resets[-1], prices[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(resets)
    ax.set_xticklabels([str(m) for m in resets])
    ax.minorticks_off()
    ax.set_xlim(0.8, 420)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK_SECONDARY)
    style(ax, "Ratchet put vs reset frequency: more resets, higher strike, higher price",
          "Resets per year (log scale)", "Price")
    fig.tight_layout()
    path = OUT / "phase2_price_vs_frequency.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_one_path(ratio=0.9, seed=30):
    """One simulated path with its strike ratcheting up on the monthly reset dates."""
    log_path = simulate_gbm(S0, R, Q, SIGMA, T, DAILY, 2, seed)[0]
    stock = np.exp(log_path)
    days = np.arange(DAILY + 1)
    every = DAILY // MONTHLY
    reset_days = days[::every]
    high = np.maximum.accumulate(stock[reset_days])
    strike_at_reset = np.maximum(K0, ratio * high)
    strike = np.repeat(strike_at_reset[:-1], every)
    strike = np.append(strike, strike_at_reset[-1])
    payoff = max(strike[-1] - stock[-1], 0.0)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(days, stock, color=BLUE, linewidth=1.5, label="Stock")
    ax.step(days, strike, where="post", color=ORANGE, linewidth=2, label=f"Strike (ratio {ratio:.1f})")
    ax.plot(reset_days, stock[reset_days], "o", color=BLUE, markersize=8, markeredgecolor="white",
            markeredgewidth=2, label="Reset-date prices")
    ax.annotate(f"At expiry: strike {strike[-1]:.1f}, stock {stock[-1]:.1f}, payoff {payoff:.2f}",
                xy=(1.0, 0.04), xycoords="axes fraction", ha="right", color=INK, fontsize=9)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK_SECONDARY)
    style(ax, "One path: the strike steps up to 90% of the high seen on reset dates", "Trading day", "Price")
    fig.tight_layout()
    path = OUT / "phase2_one_path.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    OUT.mkdir(exist_ok=True)
    print(plot_price_vs_ratio())
    print(plot_price_vs_frequency())
    print(plot_one_path())


if __name__ == "__main__":
    main()
