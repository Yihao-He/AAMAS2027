"""Regenerate the paired five-edge and isolated-edge runs in Section 7.4."""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N = 256
T = 3000
SEEDS = range(309400, 309408)
STEP = 0.2
MASKS = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]])
EDGES = [(0, 1, 1.0), (2, 3, 1.0), (0, 2, 1.5), (1, 3, 1.5), (0, 3, 1.0)]


def interaction(edges):
    K = np.zeros((4, 4))
    for i, j, weight in edges:
        K[i, j] = weight
        K[j, i] = -weight
    return K


def gap(z, K):
    # On [-1,1]^4 the sum of current losses is zero by skew symmetry.
    return np.abs(z @ K.T).sum(axis=1)


def simulate(seed, K, common):
    rng = np.random.default_rng(seed)
    z0 = rng.uniform(-0.1, 0.1, size=(N, 4))
    z = z0.copy()
    free = z0.copy()
    for _ in range(T):
        u = rng.random(N)
        if common:
            mask = (u < 0.25)[:, None]
        else:
            mask = MASKS[np.searchsorted([0.65, 0.75, 0.85], u)]
        # Each player and each pass gets an independent multiplier.
        noise = rng.choice([0.9, 1.1], size=(2, N, 4))
        a, b = STEP * mask * noise
        predicted = np.clip(z - a * (z @ K.T), -1.0, 1.0)
        z = np.clip(z - b * (predicted @ K.T), -1.0, 1.0)
        free_predicted = free - a * (free @ K.T)
        free -= b * (free_predicted @ K.T)
    active = np.any(K != 0, axis=1)
    return np.column_stack(
        (
            z0,
            gap(z0, K),
            gap(z, K),
            np.linalg.norm(z0[:, active], axis=1),
            np.linalg.norm(free[:, active], axis=1),
        )
    )


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    protocols = {"grouped": interaction(EDGES), "common": interaction(EDGES)}
    for edge in EDGES:
        i, j, _ = edge
        protocols[f"isolated_{i + 1}{j + 1}"] = interaction([edge])
    summaries = {}
    with (out / "five_edge_runs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "setting",
                "seed",
                "start",
                "z1",
                "z2",
                "z3",
                "z4",
                "gap_initial",
                "gap_final",
                "norm_initial",
                "norm_final",
            ]
        )
        for name, K in protocols.items():
            batches = []
            for seed in SEEDS:
                rows = simulate(seed, K, name == "common")
                batches.append(rows)
                writer.writerows([name, seed, index, *row] for index, row in enumerate(rows))
            initial, final, before, after = np.vstack(batches)[:, 4:].T
            medians = np.median(initial), np.median(final)
            counts = int((final > initial).sum()), int((after > before).sum())
            summaries[name] = (*medians, *counts)
            print(name, *medians, *counts)
    with (ROOT / "data/additional/five_edge_summary.csv").open() as f:
        for record in csv.DictReader(f):
            name = record["setting"]
            computed = summaries[name]
            fields = (
                "median_initial_gap",
                "median_final_gap",
                "projected_gap_increases",
                "unprojected_norm_increases",
            )
            for field, value in zip(fields, computed):
                expected = record[field]
                if expected:
                    digits = len(expected.partition(".")[2])
                    assert round(float(value), digits) == float(expected), (name, field, value)
    assert (
        max(v[1] for k, v in summaries.items() if k.startswith("isolated"))
        == summaries["isolated_14"][1]
    )


if __name__ == "__main__":
    main()
