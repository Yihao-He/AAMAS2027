"""Draw a new sample from the network design in Section 7.3."""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TYPES = ("path", "cycle", "chorded_cycle", "clique")
STEP = 0.2
P, Q = 0.25, 0.15
TOL = 1e-10


def draw_network(rng, n, topology):
    K = np.zeros((n, n))
    edges = [(i, i + 1) for i in range(n - 1)]
    if topology != "path":
        edges.append((0, n - 1))
    if topology in ("chorded_cycle", "clique"):
        for pair in itertools.combinations(range(n), 2):
            if pair not in edges and (topology == "clique" or rng.random() < 1 / 3):
                edges.append(pair)
    for i, j in edges:
        K[i, j] = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.5)
        K[j, i] = -K[i, j]
    K /= np.linalg.norm(K, 2)
    groups = rng.permutation(n) < n // 2
    return K, groups


def radii(K, groups):
    n = len(groups)
    identity = np.eye(n)
    moment = (1 - 2 * P + Q) * np.eye(n * n)
    for active, weight in [(groups, P - Q), (~groups, P - Q), (np.ones(n), Q)]:
        masked = STEP * active[:, None] * K
        operator = identity - masked @ (identity - masked)
        moment += weight * np.kron(operator, operator)
    network = max(abs(np.linalg.eigvals(moment)))
    i, j = np.triu_indices(n, 1)
    nonzero = K[i, j] != 0
    t = (STEP * K[i, j][nonzero]) ** 2
    joint = np.where(groups[i[nonzero]] == groups[j[nonzero]], P, Q)
    edge = max(1 + (P - 2 * joint) * t + joint * t * t)
    return float(edge), float(network)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--draws", type=int, default=500, help="Draws per topology and size")
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    rng = np.random.default_rng(args.seed)
    out = ROOT / "results" / f"network_sweep_{args.seed}"
    out.mkdir(exist_ok=True, parents=True)
    with (
        (out / "networks.csv").open("w", newline="") as f,
        (out / "counts.csv").open("w", newline="") as g,
    ):
        records = csv.writer(f)
        records.writerow(
            [
                "seed",
                "players",
                "topology",
                "draw",
                "group_bits",
                "max_edge_radius",
                "network_radius",
                "gap",
            ]
        )
        summary = csv.writer(g)
        summary.writerow(["players", "draws_per_topology", *TYPES])
        for n in [6, 8]:
            counts = []
            for topology in TYPES:
                matrices = []
                groups = []
                hits = 0
                for draw in range(args.draws):
                    K, active = draw_network(rng, n, topology)
                    edge, network = radii(K, active)
                    gap = edge < 1 and network > 1 + TOL
                    hits += int(gap)
                    records.writerow(
                        [
                            args.seed,
                            n,
                            topology,
                            draw,
                            "".join(map(str, active.astype(int))),
                            edge,
                            network,
                            int(gap),
                        ]
                    )
                    matrices.append(K)
                    groups.append(active)
                np.savez_compressed(out / f"{n}_{topology}.npz", K=matrices, groups=groups)
                counts.append(hits)
            summary.writerow([n, args.draws, *counts])
            print(n, dict(zip(TYPES, counts)))


if __name__ == "__main__":
    main()
