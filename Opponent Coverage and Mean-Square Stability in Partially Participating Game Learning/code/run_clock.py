"""CPU-only decisive masked-extragradient experiments; no external data.

Run: python run_clock.py --out OUTPUT_DIR
First pass is a mathematical experiment, not an optimizer benchmark.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import csv
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def radius(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def probabilities(p, q):
    return np.array([1 - 2 * p + q, p - q, p - q, q], float)


MASKS = [np.diag([0.0, 0.0]), np.diag([1.0, 0.0]), np.diag([0.0, 1.0]), np.eye(2)]
K = np.array([[0.0, 1.0], [-1.0, 0.0]])


def amap(K, eta, P, C=None):
    C = P if C is None else C
    return np.eye(K.shape[0]) - eta * C @ K + eta * eta * C @ K @ P @ K


def operators(p, q, eta, alpha=1.0, mu=0.0):
    pi = probabilities(p, q)
    F = K + mu * np.eye(2)
    mean = np.zeros((2, 2))
    second = np.zeros((4, 4))
    for i, P in enumerate(MASKS):
        for j, C in enumerate(MASKS):
            w = (1 - alpha) * pi[i] * pi[j] + alpha * pi[i] * (i == j)
            A = amap(F, eta, P, C)
            mean += w * A
            second += w * np.kron(A, A)
    return mean, second


def markov_operators(p, q, eta, rho):
    pi = probabilities(p, q)
    transition = rho * np.eye(4) + (1 - rho) * np.tile(pi, (4, 1))
    A = [amap(K, eta, M) for M in MASKS]
    mean = np.zeros((8, 8))
    second = np.zeros((16, 16))
    for i in range(4):
        for j in range(4):
            mean[j * 2 : (j + 1) * 2, i * 2 : (i + 1) * 2] = transition[i, j] * A[j]
            second[j * 4 : (j + 1) * 4, i * 4 : (i + 1) * 4] = transition[i, j] * np.kron(
                A[j], A[j]
            )
    return mean, second


def savecsv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def simulate(p, q, eta, seed, n=60000, T=500):
    rng = np.random.default_rng(seed)
    pi = probabilities(p, q)
    z = np.tile(np.array([1.0, 0.3]), (n, 1))
    initial = float(np.sum(z[0] ** 2))
    As = np.array([amap(K, eta, M) for M in MASKS])
    rows = []
    for t in range(T + 1):
        if t % 5 == 0:
            e = np.sum(z * z, axis=1) / initial
            rows.append(
                dict(
                    t=t,
                    mean_energy=float(e.mean()),
                    median_energy=float(np.median(e)),
                    p95_energy=float(np.quantile(e, 0.95)),
                    mean_vector_energy=float(np.sum(z.mean(0) ** 2) / initial),
                    n=n,
                    seed=seed,
                )
            )
        if t < T:
            choice = rng.choice(4, n, p=pi)
            z = np.einsum("nij,nj->ni", As[choice], z)
    return rows


def exact_curve(p, q, eta, T=500):
    mean, second = operators(p, q, eta)
    z = np.array([1.0, 0.3])
    cov = np.outer(z, z).reshape(4)
    init = np.dot(z, z)
    rows = []
    for t in range(T + 1):
        if t % 5 == 0:
            rows.append(
                dict(
                    t=t,
                    exact_energy=float(np.trace(cov.reshape(2, 2)) / init),
                    exact_mean_vector_energy=float(np.dot(z, z) / init),
                )
            )
        z = mean @ z
        cov = second @ cov
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="clock_results")
    ap.add_argument("--mc", type=int, default=60000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    stamp = datetime.now(timezone.utc).isoformat()
    rows = []
    max_formula_error = 0.0
    for p in [0.1, 0.25, 0.4, 0.49, 0.5, 0.51, 0.6, 0.75, 0.9, 1.0]:
        qs = np.unique(np.r_[np.linspace(max(0.0, 2 * p - 1), p, 31), p * p, p / 2])
        qs = qs[(qs >= max(0, 2 * p - 1) - 1e-12) & (qs <= p + 1e-12)]
        for q in qs:
            for eta in [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]:
                mean, second = operators(p, q, eta)
                exact = 1 + eta**2 * (p - 2 * q + q * eta**2)
                # Norm recurrence is checked against E[A^T A], not rho covariance.
                gram = sum(
                    probabilities(p, q)[i] * amap(K, eta, M).T @ amap(K, eta, M)
                    for i, M in enumerate(MASKS)
                )
                max_formula_error = max(
                    max_formula_error, float(np.max(np.abs(gram - exact * np.eye(2))))
                )
                rows.append(
                    dict(
                        p=p,
                        q=float(q),
                        eta=eta,
                        rho_mean=radius(mean),
                        rho_second=radius(second),
                        norm_multiplier=exact,
                    )
                )
    savecsv(out / "iid_sweep.csv", rows)
    stage = []
    for p in [0.1, 0.25, 0.5, 0.75]:
        for q in [max(0.0, 2 * p - 1), p * p, p]:
            for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
                for eta in [0.05, 0.1, 0.2, 0.4, 0.6, 0.8]:
                    a, b = operators(p, q, eta, alpha)
                    stage.append(
                        dict(
                            p=p,
                            q=q,
                            stage_reuse=alpha,
                            eta=eta,
                            rho_mean=radius(a),
                            rho_second=radius(b),
                        )
                    )
    savecsv(out / "stage_coupling.csv", stage)
    markov = []
    for p in [0.25, 0.5, 0.75]:
        for q in np.linspace(max(0, 2 * p - 1), p, 21):
            for eta in [0.1, 0.4, 0.8]:
                for rho in [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
                    a, b = markov_operators(p, float(q), eta, rho)
                    markov.append(
                        dict(
                            p=p,
                            q=float(q),
                            eta=eta,
                            persistence=rho,
                            rho_mean=radius(a),
                            rho_second=radius(b),
                        )
                    )
    savecsv(out / "markov_sweep.csv", markov)
    for name, q in [("independent", 0.25**2), ("common", 0.25)]:
        mc = simulate(0.25, q, 0.4, seed=2047, n=args.mc, T=500)
        exact = exact_curve(0.25, q, 0.4)
        joined = [
            dict(**a, **{k: v for k, v in b.items() if k != "t"}) for a, b in zip(mc, exact)
        ]
        savecsv(out / (name + "_trajectories.csv"), joined)
    # Random multiplayer zero-sum quadratic games with exact activation enumeration.
    games = []
    rng = np.random.default_rng(4401)
    for n in [2, 4, 6]:
        masks = [np.diag([(s >> j) & 1 for j in range(n)]) for s in range(2**n)]
        counts = np.array([np.trace(M) for M in masks])
        for seed in range(12):
            R = rng.normal(size=(n, n))
            F = R - R.T
            F /= np.linalg.norm(F, 2)
            for p in [0.25, 0.5, 0.75]:
                for mode in ["independent", "common"]:
                    probs = (
                        np.array([p**k * (1 - p) ** (n - k) for k in counts])
                        if mode == "independent"
                        else np.array(
                            [(1 - p) if k == 0 else p if k == n else 0 for k in counts]
                        )
                    )
                    for eta in [0.1, 0.4, 0.8]:
                        second = sum(
                            w * np.kron(amap(F, eta, M), amap(F, eta, M))
                            for w, M in zip(probs, masks)
                        )
                        mean = sum(w * amap(F, eta, M) for w, M in zip(probs, masks))
                        games.append(
                            dict(
                                n=n,
                                seed=seed,
                                p=p,
                                mode=mode,
                                eta=eta,
                                rho_mean=radius(mean),
                                rho_second=radius(second),
                            )
                        )
    savecsv(out / "multiplayer.csv", games)
    # Perturb pure skew games with strong monotonicity; effect can disappear.
    damping = []
    for p in [0.25, 0.5, 0.75]:
        for q in [p * p, p]:
            for mu in [0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]:
                for eta in [0.1, 0.4, 0.8]:
                    a, b = operators(p, q, eta, mu=mu)
                    damping.append(
                        dict(p=p, q=q, mu=mu, eta=eta, rho_mean=radius(a), rho_second=radius(b))
                    )
    savecsv(out / "damping.csv", damping)
    meta = dict(
        started_utc=stamp,
        ended_utc=datetime.now(timezone.utc).isoformat(),
        runtime_seconds=time.time() - start,
        python=platform.python_version(),
        numpy=np.__version__,
        platform=platform.platform(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        rows=dict(
            iid=len(rows),
            stage=len(stage),
            markov=len(markov),
            multiplayer=len(games),
            damping=len(damping),
        ),
        max_formula_error=max_formula_error,
        mc_paths_per_mode=args.mc,
        mc_seed=2047,
        multiplayer_seed=4401,
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
