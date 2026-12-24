import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1] / "data"
OUT = HERE.parent / "results"
OUT.mkdir(exist_ok=True)


def read(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 200,
    }
)
colors = ["#0072B2", "#D55E00", "#009E73"]
fig, ax = plt.subplots(figsize=(7.8, 4.1), constrained_layout=True)
for name, c in [("independent", colors[0]), ("common", colors[1])]:
    data = read(HERE / "clock_results" / (name + "_trajectories.csv"))
    t = [int(r["t"]) for r in data]
    for key, ls, label in [
        ("exact_energy", "-", "exact expectation"),
        ("mean_energy", "--", "sample mean"),
        ("median_energy", ":", "sample median"),
    ]:
        ax.semilogy(t, [float(r[key]) for r in data], color=c, ls=ls, label=f"{name}: {label}")
ax.set_xlabel("Round")
ax.set_ylabel("Squared norm / initial squared norm")
ax.set_title("Same per-player activity p=0.25, equal steps 0.4")
ax.legend(frameon=False, fontsize=8, ncol=2)
fig.savefig(OUT / "energy_trajectories.png")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
ly = read(HERE / "projected_results" / "lyapunov.csv")
for name, c in [("independent", colors[0]), ("common", colors[1])]:
    ps = np.array([0.25, 0.5, 0.75])
    vals = []
    lo = []
    hi = []
    for p in ps:
        q = p * p if name == "independent" else p
        v = np.array(
            [
                float(r["lyapunov_mean"])
                for r in ly
                if abs(float(r["p"]) - p) < 1e-12 and abs(float(r["q"]) - q) < 1e-12
            ]
        )
        vals.append(v.mean())
        lo.append(v.mean() - v.min())
        hi.append(v.max() - v.mean())
    axes[0].errorbar(
        ps,
        vals,
        yerr=[lo, hi],
        color=c,
        marker="o",
        label=f"{name}: typical log growth",
        capsize=3,
    )
    qs = ps * ps if name == "independent" else ps
    r = 1 + ps * 0.4**2 - 2 * qs * 0.4**2 + qs * 0.4**4
    axes[0].plot(
        ps, 0.5 * np.log(r), color=c, ls="--", marker="s", label=f"{name}: exact RMS growth"
    )
axes[0].axhline(0, color="black", lw=0.8)
axes[0].set_xlabel("Participation p")
axes[0].set_ylabel("Log norm growth per round")
axes[0].set_title("(a) Typical paths versus second moments")
axes[0].legend(fontsize=7.8, frameon=False)
proj = read(HERE / "projected_results" / "projected_games.csv") + read(
    HERE / "crosspass_results" / "projected_controls.csv"
)
styles = [
    ("independent", colors[0], "-"),
    ("common", colors[1], "--"),
    ("unequal_independent", colors[2], "-."),
    ("stage_resample", "#CC79A7", ":"),
    ("opponent_swap", "#555555", (0, (4, 2, 1, 2))),
]
for mode, c, ls in styles:
    ts = [0, 100, 300, 1000, 3000]
    vals = []
    for t in ts:
        v = [
            float(r["gap_mean"])
            for r in proj
            if r["game"] == "rock_paper_scissors"
            and r["mode"] == mode
            and float(r["p"]) == 0.25
            and int(r["round"]) == t
        ]
        vals.append(np.mean(v))
    axes[1].semilogy(
        ts,
        np.maximum(vals, 1e-14),
        color=c,
        ls=ls,
        marker="o",
        ms=3,
        label=mode.replace("_", " "),
    )
axes[1].set_xlabel("Round")
axes[1].set_ylabel("Mean Nash gap (display floor 10⁻¹⁴)")
axes[1].set_title("(b) Projected RPS, p=0.25")
axes[1].legend(fontsize=8, frameon=False)
fig.savefig(OUT / "scope_audit.png")
plt.close(fig)
