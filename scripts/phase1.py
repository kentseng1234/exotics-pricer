"""Phase 1 plots: the floating-strike lookback put, priced three ways.

Run from the repo root:  python -m scripts.phase1
Writes PNGs to outputs/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from pricers.lookback import lookback_put_closed_form, lookback_put_mc, lookback_put_tree

# Base case
S0, R, Q, SIGMA, T = 100.0, 0.05, 0.0, 0.25, 1.0

OUT = Path(__file__).resolve().parent.parent / "outputs"

# Colours: one data hue, a neutral for reference lines, text inks for labels.
BLUE = "#257de0"
BLUE_LIGHT = "#b6d5f8"
REFERENCE = "#666666"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e5e5e5"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    ax.set_xlabel(xlabel, color=INK_SECONDARY)
    ax.set_ylabel(ylabel, color=INK_SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY)


def reference_line(ax, value, label):
    ax.axhline(value, color=REFERENCE, linewidth=1.2, linestyle="--")
    ax.annotate(
        f"{label} {value:.2f}",
        xy=(1.0, value),
        xycoords=("axes fraction", "data"),
        xytext=(0, 5),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=INK_SECONDARY,
        fontsize=9,
    )


def plot_tree_convergence(closed):
    """Tree price against the number of steps, with the closed form as a horizontal line."""
    steps = np.unique(np.geomspace(4, 800, 45).astype(int))
    prices = [lookback_put_tree(S0, R, Q, SIGMA, T, int(n)) for n in steps]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(steps, prices, color=BLUE, linewidth=2, marker="o", markersize=4)
    reference_line(ax, closed, "Closed form (continuous)")
    ax.set_xscale("log")
    ax.set_xticks([4, 10, 25, 50, 100, 200, 400, 800])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.minorticks_off()
    ax.annotate(
        f"n = {steps[-1]}: {prices[-1]:.2f}",
        xy=(steps[-1], prices[-1]),
        xytext=(0, -24),
        textcoords="offset points",
        ha="right",
        color=INK,
        fontsize=9,
    )
    style(ax, "Lookback put on a CRR tree: price rises towards the formula", "Tree steps n (log scale)", "Price")
    fig.tight_layout()
    path = OUT / "phase1_tree_convergence.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_mc_convergence(closed):
    """Monte Carlo price (Brownian bridge, so continuous monitoring) against the number of
    paths, with a 95% confidence band. The band narrows like 1 / sqrt(paths)."""
    n_paths = np.unique((np.geomspace(1_000, 512_000, 19) // 2 * 2).astype(int))
    results = [lookback_put_mc(S0, R, Q, SIGMA, T, 12, int(n), seed=2026, bridge=True) for n in n_paths]
    prices = np.array([p for p, _ in results])
    half_width = 1.96 * np.array([se for _, se in results])

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.fill_between(n_paths, prices - half_width, prices + half_width, color=BLUE_LIGHT, linewidth=0)
    ax.plot(n_paths, prices, color=BLUE, linewidth=2, marker="o", markersize=4)
    reference_line(ax, closed, "Closed form")
    ax.set_xscale("log")
    ax.set_xticks([1_000, 4_000, 16_000, 64_000, 256_000])
    ax.set_xticklabels(["1k", "4k", "16k", "64k", "256k"])
    ax.minorticks_off()
    ax.annotate(
        "95% band",
        xy=(n_paths[2], prices[2] - half_width[2]),
        xytext=(0, -16),
        textcoords="offset points",
        ha="center",
        color=INK_SECONDARY,
        fontsize=9,
    )
    ax.annotate(
        f"{n_paths[-1] // 1000}k paths: {prices[-1]:.2f} ± {half_width[-1]:.2f}",
        xy=(n_paths[-1], prices[-1]),
        xytext=(0, -28),
        textcoords="offset points",
        ha="right",
        color=INK,
        fontsize=9,
    )
    style(
        ax,
        "Monte Carlo lookback put (Brownian bridge): error shrinks like 1/\u221an",
        "Simulated paths (log scale)",
        "Price",
    )
    fig.tight_layout()
    path = OUT / "phase1_mc_convergence.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_monitoring_frequency(closed):
    """Discrete-monitoring Monte Carlo price against the number of fixings, with the
    continuous closed form as the ceiling it approaches but never reaches."""
    fixings = [1, 2, 4, 12, 52, 252]
    results = [
        lookback_put_mc(S0, R, Q, SIGMA, T, n, 200_000 if n < 252 else 100_000, seed=2026) for n in fixings
    ]
    prices = np.array([p for p, _ in results])
    half_width = 1.96 * np.array([se for _, se in results])

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.errorbar(
        fixings, prices, yerr=half_width, color=BLUE, linewidth=2, marker="o", markersize=6,
        capsize=0, elinewidth=1.5,
    )
    reference_line(ax, closed, "Continuous monitoring (closed form)")
    # Two-line labels (count, then name) so neighbouring names don't collide on the log axis.
    labels = {
        1: "1\nATM put", 2: "2\nSemi-annual", 4: "4\nQuarterly", 12: "12\nMonthly", 52: "52\nWeekly", 252: "252\nDaily",
    }
    for n, price in zip(fixings, prices):
        ax.annotate(
            f"{price:.2f}", xy=(n, price), xytext=(8, -12), textcoords="offset points",
            color=INK, fontsize=9,
        )
    ax.set_xscale("log")
    ax.set_xticks(fixings)
    ax.set_xticklabels([labels[n] for n in fixings])
    ax.minorticks_off()
    ax.set_xlim(0.8, 400)
    ax.set_ylim(6, 20)
    style(
        ax,
        "Lookback put by monitoring frequency: more fixings, closer to the formula",
        "Fixings over one year (log scale)",
        "Price",
    )
    fig.tight_layout()
    path = OUT / "phase1_monitoring_frequency.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    OUT.mkdir(exist_ok=True)
    closed = lookback_put_closed_form(S0, R, Q, SIGMA, T)
    print(plot_tree_convergence(closed))
    print(plot_mc_convergence(closed))
    print(plot_monitoring_frequency(closed))


if __name__ == "__main__":
    main()
