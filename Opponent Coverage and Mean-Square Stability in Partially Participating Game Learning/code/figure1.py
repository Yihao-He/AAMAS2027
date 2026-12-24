"""Exact scalar and four-player curves for Figure 1."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)
colors = ["#0072B2", "#D55E00", "#008766"]
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.65), layout="constrained")
for p, c, ls, interval in zip(
    [0.25, 0.5, 0.75], colors, ["-", "--", ":"], ["[0,1]", "[0,1]", r"[2/3,1]"]
):
    h = np.linspace(max(0, 2 * p - 1), p, 301)
    eta = 0.4
    mean = np.sqrt((1 - h * eta**2) ** 2 + p * p * eta**2)
    ms = 1 + p * eta**2 - 2 * h * eta**2 + h * eta**4
    assert h[0] >= 2 * p - 1 and np.min(h) >= 0 and np.max(h) <= p
    for ax, y in zip(axes[:2], [mean, ms]):
        ax.plot(h / p, y, color=c, ls=ls, lw=1.75, label=rf"$p={p:g}:\ {interval}$")
        ax.plot(h[0] / p, y[0], marker="|", color=c, ms=8, mew=1.5)
    hx = p * p
    axes[0].plot(hx / p, np.sqrt((1 - hx * eta**2) ** 2 + p * p * eta**2), "o", color=c, ms=5)
    axes[1].plot(hx / p, 1 + p * eta**2 - 2 * hx * eta**2 + hx * eta**4, "o", color=c, ms=5)
for ax, title, ylab in zip(
    axes[:2],
    ["(a) Expected iterate", "(b) Expected squared error"],
    ["Mean-operator spectral radius", r"Energy multiplier $r$"],
):
    ax.axhline(1, color="black", lw=0.8, zorder=0)
    ax.set_xlabel(r"Relative coverage $h/p$")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=9.3, loc="upper right", borderaxespad=0.3)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
eta = np.linspace(0, 0.375, 251)
t = eta**2
b11 = 1 + 0.075 * t + 0.021875 * t * t
b22 = 1 - 1.125 * t + 6.171875 * t * t
b12 = 0.3125 * (t + t * t)
b21 = 0.0125 * (t + t * t)
network = (b11 + b22 + np.sqrt((b11 - b22) ** 2 + 4 * b12 * b21)) / 2
axes[2].plot(eta, network, color=colors[1], label="Four-player network")
axes[2].plot(
    eta, 1 - 0.25 * t + 0.25 * t * t, color=colors[0], ls="--", label="Isolated edge, weight 1"
)
axes[2].plot(
    eta,
    1 - 0.1125 * t + 0.759375 * t * t,
    color=colors[2],
    ls=":",
    lw=1.75,
    label="Isolated edge, weight 1.5",
)
axes[2].axhline(1, color="black", lw=0.8, zorder=0)
axes[2].set_xlabel(r"Equal step $\eta$")
axes[2].set_ylabel("Second-moment spectral radius")
axes[2].set_title("(c) Stable edges, unstable network")
axes[2].legend(loc="lower left", frameon=False, fontsize=9.2)
output = Path(__file__).resolve().parents[1] / "results"
output.mkdir(exist_ok=True)
fig.savefig(output / "coupling_boundary.pdf")
