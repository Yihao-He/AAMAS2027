"""Render the four paper figures from the supplied tables and proved formulas.
Usage: python plot_figures.py
Outputs are written to results/figures/.
"""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent
(P / "results" / "figures").mkdir(parents=True, exist_ok=True)
C = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "pink": "#CC79A7",
    "ink": "#222222",
    "grey": "#666666",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": C["grey"],
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }
)


def load(name):
    with (P / "data" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def finish(fig, name):
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(P / "results" / "figures" / (name + "." + ext), dpi=300)
    plt.close(fig)


def clean(ax):
    ax.grid(axis="y", color="#E6E6E6", lw=0.55, zorder=0)
    ax.set_axisbelow(True)


# Shared axes and one scientific question per panel.
rows = load("age_audit.csv")
fig, axs = plt.subplots(
    1, 3, figsize=(7.0, 2.55), sharex=True, sharey=True, layout="constrained"
)
for k, (name, label, color) in enumerate(
    [
        ("BattleOfSexes", "Battle of sexes", C["blue"]),
        ("Chicken", "Chicken", C["orange"]),
        ("Coordination3", "Three actions", C["green"]),
    ]
):
    rr = [r for r in rows if r["game"] == name and r["coupling"] == "independent"]
    x = np.array([float(r["q1"]) for r in rr])
    y = np.array(
        [float(r["age_gain"]) if float(r["action_gain"]) < 1e-10 else np.nan for r in rr]
    )
    ax = axs[k]
    clean(ax)
    ax.plot(x, y, color=color, lw=1.9)
    ax.set(
        title=f"({chr(97 + k)}) {label}",
        xlabel="Delivery rate $q$",
        xlim=(0.45, 1),
        ylim=(0, 0.035),
    )
    ax.set_xticks([0.5, 0.7, 0.9])
    ax.axhline(0.01, color=C["grey"], lw=0.75, ls=":")
axs[0].set_ylabel("Ex ante age-deviation gain")
finish(fig, "audit")
rows = load("finite_checks.csv")
fig, ax = plt.subplots(figsize=(3.4, 3.05))
clean(ax)
for depth, color, marker in [("10", C["blue"], "o"), ("7", C["orange"], "^")]:
    rr = [r for r in rows if r["depth"] == depth]
    ax.scatter(
        [float(r["theory_conditional_sup"]) for r in rr],
        [float(r["enumerated_conditional_max"]) for r in rr],
        s=18,
        color=color,
        marker=marker,
        alpha=0.62,
        linewidths=0.2,
        edgecolors="white",
        label="2 actions; depth 10" if depth == "10" else "3 actions; depth 7",
        zorder=3,
    )
ax.plot([0, 1], [0, 1], ls="--", lw=1, color=C["grey"], zorder=2)
ax.set(
    xlabel="All-history supremum",
    ylabel="Short-history maximum",
    xlim=(-0.02, 1.02),
    ylim=(-0.02, 1.02),
)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.legend(
    loc="lower left",
    bbox_to_anchor=(0, 1.02),
    frameon=False,
    handletextpad=0.2,
    borderaxespad=0,
)
fig.subplots_adjust(left=0.18, right=0.98, bottom=0.19, top=0.78)
finish(fig, "finite_bound")
rows = load("witnesses.csv")
fig, ax = plt.subplots(figsize=(3.4, 3.05))
clean(ax)
for kind, label, color, marker in [
    ("switch", "Repeat, then switch", C["blue"], "o"),
    ("miss", "Advice, then silence", C["orange"], "^"),
    ("zero", "Zero common delivery", C["green"], "s"),
]:
    rr = [r for r in rows if r["kind"] == kind]
    if rr:
        ax.scatter(
            [-float(r["log_witness_probability"]) / np.log(10) for r in rr],
            [float(r["witness_conditional_gain"]) for r in rr],
            color=color,
            marker=marker,
            s=20,
            alpha=0.8,
            linewidths=0.25,
            edgecolors="white",
            label=label,
            zorder=3,
        )
ax.set(
    xlabel=r"Witness rarity: $-\log_{10}\Pr(h)$",
    ylabel="Conditional deviation gain",
    xlim=(-0.3, 20.7),
    ylim=(0, 1.02),
)
ax.set_xticks([0, 5, 10, 15, 20])
ax.legend(
    loc="lower left",
    bbox_to_anchor=(0, 1.02),
    frameon=False,
    fontsize=9,
    handletextpad=0.25,
    borderaxespad=0,
)
fig.subplots_adjust(left=0.18, right=0.98, bottom=0.19, top=0.78)
finish(fig, "witness")
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
for ax in axs:
    clean(ax)
for q1, q2, color, ls in [(0.4, 0.4, C["blue"], "-"), (0.3, 0.8, C["orange"], "--")]:
    lo = max(0, q1 + q2 - 1)
    hi = min(q1, q2)
    ss = np.linspace(max(lo, 1e-6), hi, 240)
    gg = np.maximum(0, 1 - 2 * ss / max(q1, q2))
    ww = 0.5 + 0.5 * ss / (q1 + q2 - ss)
    axs[0].plot(ss, gg, color=color, ls=ls, lw=1.85, label=rf"$q_1={q1},\ q_2={q2}$")
    axs[1].plot(ss, ww, color=color, ls=ls, lw=1.85)
    if lo == 0:
        axs[0].scatter([0], [0], s=35, facecolors=color, edgecolors=color, lw=1.4, zorder=4)
        axs[0].scatter([0], [1], s=30, facecolors="white", edgecolors=color, lw=1.2, zorder=4)
        axs[1].scatter([0], [0.5], s=35, facecolors=color, edgecolors=color, lw=1.4, zorder=4)
axs[0].axvspan(0.2, 0.4, color=C["green"], alpha=0.075)
axs[0].text(0.26, 0.065, "Obedient\n(equal rates)", fontsize=9, color=C["ink"])
axs[0].set(
    title="(a) Obedience",
    xlabel="Common-delivery probability $s$",
    ylabel="Worst conditional gain",
    xlim=(-0.01, 0.415),
    ylim=(-0.04, 1.08),
)
axs[0].legend(loc="upper right", frameon=False, fontsize=9)
axs[1].set(
    title="(b) Coordination",
    xlabel="Common-delivery probability $s$",
    ylabel="Stationary matching reward",
    xlim=(-0.01, 0.415),
    ylim=(0.47, 1.03),
)
axs[1].text(0.235, 0.96, "Equal rates", color=C["blue"], fontsize=9)
axs[1].text(0.19, 0.57, "Unequal rates", color=C["orange"], fontsize=9)
finish(fig, "coupling")
(P / "results" / "figures" / "provenance.json").write_text(
    json.dumps(
        {
            "audit": {
                "source": "data/age_audit.csv",
                "selection": "all independent-delivery rows; age gain visible where action_gain<1e-10",
                "reference_line": 0.01,
            },
            "finite_bound": {
                "source": "data/finite_checks.csv",
                "selection": "all 550 records",
                "group": "number of actions, represented by depth",
            },
            "witness": {
                "source": "data/witnesses.csv",
                "selection": "all 162 records",
                "x": "-log_witness_probability/log(10)",
                "y": "witness_conditional_gain",
            },
            "coupling": {
                "source": "closed formulas for uniform two-action matching",
                "rates": [[0.4, 0.4], [0.3, 0.8]],
                "G": "s=0:0; s>0:max(0,1-2s/max(q1,q2))",
                "W": ".5+.5*s/(q1+q2-s)",
                "selection": "entire feasible interval; s=0 isolated from positive branch",
            },
            "font_points": 9,
            "formats": ["pdf", "svg", "png"],
        },
        indent=2,
    )
)
