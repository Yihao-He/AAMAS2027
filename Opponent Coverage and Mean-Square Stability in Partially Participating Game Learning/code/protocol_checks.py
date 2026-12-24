"""Exact second-moment radii for the protocol changes in Sections 7.3 and 7.4."""

import csv
import itertools
from pathlib import Path

import numpy as np

J = np.array([[0.0, 1.0], [-1.0, 0.0]])
K = np.kron(np.eye(2), J) + 1.5 * np.kron(J, np.eye(2))
I = np.eye(4)
masks = [np.diag([u, u, v, v]) for u, v in [(0, 0), (1, 0), (0, 1), (1, 1)]]
group = [0.65, 0.1, 0.1, 0.15]
common = [0.75, 0.0, 0.0, 0.25]


def radius(operator):
    return float(max(abs(np.linalg.eigvals(operator))))


def cycle(redraw=False, player2=0.1):
    moment = np.zeros((16, 16))
    corrector = np.diag([0.1, player2, 0.1, 0.1])
    for i, predict in enumerate(masks):
        for j, correct in enumerate(masks):
            prob = group[i] * (group[j] if redraw else int(i == j))
            update = I - corrector @ correct @ K @ (I - 0.5 * predict @ K)
            moment += prob * np.kron(update, update)
    return radius(moment)


def noisy(B, law, indices):
    # Restrict an isolated edge to its two players, omitting inactive coordinates.
    B = B[np.ix_(indices, indices)]
    n = len(indices)
    unit = np.eye(n)
    moment = np.zeros((n * n, n * n))
    for full, weight in zip(masks, law):
        if weight == 0:
            continue
        M = full[np.ix_(indices, indices)]
        for noise in itertools.product([0.9, 1.1], repeat=2 * n):
            P = np.diag(noise[:n]) @ M
            C = np.diag(noise[n:]) @ M
            update = unit - 0.2 * C @ B @ (unit - 0.2 * P @ B)
            moment += (weight / 2 ** (2 * n)) * np.kron(update, update)
    return radius(moment)


results = {"reuse": cycle(), "redraw": cycle(redraw=True), "player2": cycle(player2=0.005)}
five = K.copy()
five[0, 3] = 1
five[3, 0] = -1
for i, j in itertools.combinations(range(4), 2):
    if five[i, j]:
        results[f"edge_{i + 1}{j + 1}"] = noisy(five, group, [i, j])
results["grouped"] = noisy(five, group, range(4))
results["common"] = noisy(five, common, range(4))
for key, value in dict(
    reuse=1.001811,
    redraw=0.998985,
    player2=0.999739,
    edge_14=0.998345,
    grouped=1.002743,
    common=0.997885,
).items():
    assert round(results[key], 6) == value, (key, results[key])
assert results["edge_14"] == max(v for k, v in results.items() if k.startswith("edge_"))
out = Path(__file__).resolve().parents[1] / "results"
out.mkdir(exist_ok=True)
with (out / "protocol_checks.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["protocol", "second_moment_radius"])
    writer.writerows(results.items())
for key, value in results.items():
    print(key, f"{value:.9f}")
