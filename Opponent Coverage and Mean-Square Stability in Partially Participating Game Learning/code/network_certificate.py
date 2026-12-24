"""Exact two-energy lift for a four-player pairwise-stability counterexample."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import hashlib
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from run_clock import radius, savecsv

J = np.array([[0.0, 1.0], [-1.0, 0.0]])
K0 = np.kron(np.eye(2), J)
K1 = np.kron(J, np.eye(2))
MASKS = [
    np.zeros((4, 4)),
    np.diag([1.0, 1.0, 0.0, 0.0]),
    np.diag([0.0, 0.0, 1.0, 1.0]),
    np.eye(4),
]


def energy(z):
    w1 = z[0] + 1j * z[1]
    w2 = z[2] + 1j * z[3]
    return np.array(
        [abs((w1 - 1j * w2) / np.sqrt(2)) ** 2, abs((w1 + 1j * w2) / np.sqrt(2)) ** 2]
    )


def lift(p, q, gamma, eta):
    nu = np.array([gamma - 1, -gamma - 1])
    B = np.zeros((2, 2))
    for i in range(2):
        B[i, i] = (
            1
            + eta**2 * ((p - 3 * q) / 2 * nu[i] ** 2 + 2 * (p - q) * nu[i])
            + eta**4 * (q * nu[i] ** 4 + (p - q) / 2 * nu[i] ** 2)
        )
        B[i, 1 - i] = (p - q) / 2 * nu[1 - i] ** 2 * (eta**2 + eta**4)
    return B


def batch(specs):
    rows = []
    for draw, p, q, gamma, eta, kind in specs:
        pi = [1 - 2 * p + q, p - q, p - q, q]
        K = K0 + gamma * K1
        As = [np.eye(4) - eta * M @ K + eta**2 * M @ K @ M @ K for M in MASKS]
        B = lift(p, q, gamma, eta)
        bases = [
            np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2),
            np.array([1.0, 0.0, 0.0, -1.0]) / np.sqrt(2),
        ]
        actual = np.column_stack(
            [sum(w * energy(A @ z) for w, A in zip(pi, As)) for z in bases]
        )
        rng = np.random.default_rng(63000 + draw)
        z = rng.normal(size=4)
        ez = sum(w * energy(A @ z) for w, A in zip(pi, As))
        prediction = B @ energy(z)
        error = max(float(np.max(np.abs(actual - B))), float(np.max(np.abs(ez - prediction))))
        mean = sum(w * A for w, A in zip(pi, As))
        second = sum(w * np.kron(A, A) for w, A in zip(pi, As))
        rho_full = radius(second)
        rho_lift = radius(B)
        within = 1 - p * eta**2 + p * eta**4
        cross = 1 + p * eta**2 * gamma**2 - 2 * q * eta**2 * gamma**2 + q * eta**4 * gamma**4
        rows.append(
            dict(
                draw=draw,
                kind=kind,
                p=p,
                q=q,
                gamma=gamma,
                eta=eta,
                rho_mean=radius(mean),
                rho_full_second=rho_full,
                rho_energy_lift=rho_lift,
                energy_identity_absolute_error=error,
                energy_identity_relative_error=error
                / max(1, float(np.max(np.abs(prediction)))),
                spectral_relative_error=abs(rho_full - rho_lift) / max(1, rho_full),
                within_pair_multiplier=within,
                cross_pair_multiplier=cross,
                all_pairs_stable=within < 1 and cross < 1 and gamma > 0,
                network_unstable=rho_lift > 1 + 1e-10,
                B11=B[0, 0],
                B12=B[0, 1],
                B21=B[1, 0],
                B22=B[1, 1],
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="network_results")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    tic = time.time()
    specs = []
    for p in [0.05, 0.1, 0.25, 0.4, 0.49, 0.5, 0.6, 0.75, 0.9]:
        qs = np.unique(np.r_[np.linspace(max(0, 2 * p - 1), p, 21), p * p, p / 2])
        for q in qs:
            if not (max(0, 2 * p - 1) <= q <= p):
                continue
            for gamma in [0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0]:
                for eta in [0.001, 0.01, 0.05, 0.1, 0.2, 0.4]:
                    specs.append((len(specs), p, float(q), gamma, eta, "grid"))
    grid_count = len(specs)
    rng = np.random.default_rng(61224)
    for i in range(10000):
        p = rng.uniform(0.01, 0.99)
        q = rng.uniform(max(0, 2 * p - 1), p)
        gamma = 10 ** rng.uniform(-2, 1)
        eta = 10 ** rng.uniform(-3, 0)
        specs.append((len(specs), p, q, gamma, eta, "random"))
    # Exact rational witness plus very small and large step controls.
    for eta in [
        0.0001,
        0.001,
        0.01,
        0.05,
        0.1,
        0.2,
        0.25,
        0.2886751345948129,
        0.3,
        0.4,
        1.0,
        2.0,
    ]:
        specs.append((len(specs), 0.25, 0.15, 2.0, eta, "witness"))
    chunks = [specs[i : i + 100] for i in range(0, len(specs), 100)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(batch, chunks, chunksize=1):
            rows.extend(result)
    savecsv(out / "network_family.csv", rows)
    meta = dict(
        started_utc=started,
        ended_utc=datetime.now(timezone.utc).isoformat(),
        runtime_seconds=time.time() - tic,
        workers=args.workers,
        grid_configurations=grid_count,
        random_configurations=10000,
        witness_configurations=12,
        unique_game_family="K0+gamma K1; rows are sampling/rate configurations, not separate game classes",
        all_pair_stable_network_unstable=sum(
            r["all_pairs_stable"] and r["network_unstable"] for r in rows
        ),
        max_energy_relative_error=max(r["energy_identity_relative_error"] for r in rows),
        max_spectral_relative_error=max(r["spectral_relative_error"] for r in rows),
        numpy=np.__version__,
        python=platform.python_version(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)
    for row in rows:
        if row["kind"] == "witness" and row["eta"] == 0.2:
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
