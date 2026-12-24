"""Parallel numerical check of clock coupling; max eight CPU workers.
Run after run_clock.py. All games are synthetic and exactly enumerated.
"""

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
from run_clock import MASKS, K, amap, operators, probabilities, radius, savecsv


def worker(task):
    n, kind, seed = task
    rng = np.random.default_rng(seed)
    R = rng.normal(size=(n, n))
    F = R - R.T
    if kind == "ring":
        keep = np.zeros((n, n))
        for i in range(n):
            keep[i, (i + 1) % n] = keep[(i + 1) % n, i] = 1
        F *= keep
    elif kind == "star":
        keep = np.zeros((n, n))
        keep[0, :] = 1
        keep[:, 0] = 1
        F *= keep
    elif kind == "bipartite":
        F[: n // 2, : n // 2] = 0
        F[n // 2 :, n // 2 :] = 0
    elif kind == "pairs":
        keep = np.zeros((n, n))
        for i in range(0, n, 2):
            keep[i, i + 1] = keep[i + 1, i] = 1
        F *= keep
    elif kind == "sparse":
        keep = rng.random((n, n)) < 0.3
        keep = np.triu(keep, 1)
        keep = keep + keep.T
        F *= keep
    norm = np.linalg.norm(F, 2)
    if norm < 1e-12:
        F[0, 1] = 1
        F[1, 0] = -1
        norm = 1
    F /= norm
    # Measure distance to the Nash set by projecting onto image(K).
    U, s, _ = np.linalg.svd(F)
    Q = U[:, s > 1e-10]
    rank = Q.shape[1]
    mask = np.array([np.diag([(m >> j) & 1 for j in range(n)]) for m in range(2**n)])
    counts = np.array([np.trace(M) for M in mask])
    rows = []
    max_error = 0.0
    for p in [0.25, 0.5, 0.75]:
        for mode in ["independent", "common"]:
            probs = (
                p**counts * (1 - p) ** (n - counts)
                if mode == "independent"
                else np.array([(1 - p) if k == 0 else p if k == n else 0 for k in counts])
            )
            eta = 0.4
            As = np.array([amap(F, eta, M) for M in mask])
            active = np.einsum("ai,sab,bj->sij", Q, As, Q)
            mean = np.einsum("s,sij->ij", probs, active)
            second = np.einsum("s,sij,skl->ikjl", probs, active, active).reshape(
                rank * rank, rank * rank
            )
            gram = np.einsum("s,sji,sjk->ik", probs, As, As)
            if mode == "independent":
                D = np.diag(np.diag(-F @ F))
                analytic = (
                    np.eye(n)
                    + eta**2 * p * (1 - 2 * p) * F.T @ F
                    + eta**4 * (p**3 * (F @ F).T @ (F @ F) + p**2 * (1 - p) * F.T @ D @ F)
                )
                error = float(np.max(np.abs(gram - analytic)))
                max_error = max(max_error, error)
            else:
                error = 0.0
            rows.append(
                dict(
                    n=n,
                    kind=kind,
                    seed=seed,
                    rank=rank,
                    p=p,
                    eta=eta,
                    mode=mode,
                    rho_mean=radius(mean),
                    rho_second=radius(second),
                    gram_identity_error=error,
                )
            )
    return rows, max_error


def mc_worker(task):
    p, q, a, b, seed, n, T = task
    rng = np.random.default_rng(seed)
    pi = probabilities(p, q)
    As = np.array([np.eye(2) - b * M @ K + a * b * M @ K @ M @ K for M in MASKS])
    z = np.tile([1.0, 0.3], (n, 1))
    initial = 1.09
    for t in range(T):
        masks = rng.choice(4, n, p=pi)
        z = np.einsum("nij,nj->ni", As[masks], z)
    energy = np.sum(z * z, axis=1) / initial
    r = 1 + p * b * b - 2 * q * a * b + q * a * a * b * b
    return dict(
        p=p,
        q=q,
        predictor=a,
        corrector=b,
        seed=seed,
        n=n,
        T=T,
        energy_mean=float(energy.mean()),
        energy_standard_error=float(energy.std(ddof=1) / np.sqrt(n)),
        energy_median=float(np.median(energy)),
        p95=float(np.quantile(energy, 0.95)),
        p999=float(np.quantile(energy, 0.999)),
        maximum=float(energy.max()),
        exact_mean=r**T,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="stress_results")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--instances", type=int, default=4800)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    tic = time.time()
    kinds = ["dense", "ring", "star", "bipartite", "pairs", "sparse"]
    ns = [2, 4, 6, 8]
    tasks = [(ns[i % 4], kinds[(i // 4) % 6], 88000 + i) for i in range(args.instances)]
    rows = []
    error = 0.0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (r, e) in enumerate(pool.map(worker, tasks, chunksize=8)):
            rows.extend(r)
            error = max(error, e)
            if (i + 1) % 600 == 0:
                print(
                    json.dumps(dict(completed_games=i + 1, elapsed_seconds=time.time() - tic)),
                    flush=True,
                )
    savecsv(out / "random_games.csv", rows)
    # Strong simpler baselines: unequal steps, not claimed to fail unconditionally.
    rng = np.random.default_rng(7229)
    frontier = []
    max_frontier_error = 0.0
    for seed in range(20000):
        p = rng.uniform(0.01, 0.99)
        q = rng.uniform(max(0, 2 * p - 1), p)
        a = 10 ** rng.uniform(-2, 2)
        b = 10 ** rng.uniform(-3, 1)
        As = [np.eye(2) - b * M @ K + a * b * M @ K @ M @ K for M in MASKS]
        gram = sum(w * A.T @ A for w, A in zip(probabilities(p, q), As))
        r = 1 + p * b * b - 2 * q * a * b + q * a * a * b * b
        er = float(np.max(np.abs(gram - r * np.eye(2))))
        max_frontier_error = max(max_frontier_error, er)
        frontier.append(
            dict(
                seed=seed,
                p=p,
                q=q,
                predictor=a,
                corrector=b,
                norm_multiplier=r,
                lower_bound=1 - q,
                formula_error=er,
            )
        )
    savecsv(out / "unequal_frontier.csv", frontier)
    # Near-boundary eta and q perturbations, including exact boundary and both sides.
    boundary = []
    for p in [0.1, 0.25, 0.49, 0.5, 0.51, 0.75, 0.9]:
        for eta in [0.1, 0.4, 0.8]:
            qc = p / (2 - eta * eta)
            for dq in [-0.01, -0.001, -1e-5, 0, 1e-5, 0.001, 0.01]:
                q = qc + dq
                if max(0, 2 * p - 1) <= q <= p:
                    m, s = operators(p, q, eta)
                    boundary.append(
                        dict(
                            p=p,
                            q=q,
                            critical_q=qc,
                            offset=dq,
                            eta=eta,
                            rho_mean=radius(m),
                            rho_second=radius(s),
                        )
                    )
    savecsv(out / "near_boundary.csv", boundary)
    # Heterogeneous rates and unequal marginals: exact16-state enumeration.
    heterogeneous = []
    for px in [0.1, 0.25, 0.5, 0.75, 0.9]:
        for py in [0.1, 0.25, 0.5, 0.75, 0.9]:
            lo = max(0, px + py - 1)
            hi = min(px, py)
            for q in [lo, px * py, hi]:
                pi = np.array([1 - px - py + q, px - q, py - q, q])
                for ratio in [0.1, 0.25, 1.0, 4.0, 10.0]:
                    rates = np.diag([0.2 * ratio, 0.2 / ratio])
                    As = np.array(
                        [
                            np.eye(2) - rates @ M @ K + rates @ M @ K @ rates @ M @ K
                            for M in MASKS
                        ]
                    )
                    mean = np.einsum("s,sij->ij", pi, As)
                    sec = np.einsum("s,sij,skl->ikjl", pi, As, As).reshape(4, 4)
                    heterogeneous.append(
                        dict(
                            px=px,
                            py=py,
                            q=q,
                            x_step=0.2 * ratio,
                            y_step=0.2 / ratio,
                            rho_mean=radius(mean),
                            rho_second=radius(sec),
                        )
                    )
    savecsv(out / "heterogeneous.csv", heterogeneous)
    # Eight reproducible seeds for four matched protocols; heavy tails remain visible.
    mc_tasks = []
    for seed in range(8):
        for name, p, q, a, b in [
            ("equal_independent", 0.25, 0.0625, 0.4, 0.4),
            ("equal_common", 0.25, 0.25, 0.4, 0.4),
            ("unequal_independent", 0.25, 0.0625, 2.0, 0.25),
            ("unequal_common", 0.25, 0.25, 1.0, 0.5),
        ]:
            mc_tasks.append((p, q, a, b, 12200 + seed, 200000, 500))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        mc = list(pool.map(mc_worker, mc_tasks))
    savecsv(out / "multi_seed_mc.csv", mc)
    summary = []
    for p in [0.25, 0.5, 0.75]:
        for mode in ["independent", "common"]:
            selected = [r for r in rows if r["p"] == p and r["mode"] == mode]
            summary.append(
                dict(
                    p=p,
                    mode=mode,
                    instances=len(selected),
                    stable=sum(r["rho_second"] < 1 - 1e-10 for r in selected),
                    neutral=sum(abs(r["rho_second"] - 1) <= 1e-10 for r in selected),
                    unstable=sum(r["rho_second"] > 1 + 1e-10 for r in selected),
                    max_radius=max(r["rho_second"] for r in selected),
                )
            )
    metadata = dict(
        started_utc=started,
        ended_utc=datetime.now(timezone.utc).isoformat(),
        runtime_seconds=time.time() - tic,
        workers=args.workers,
        games=args.instances,
        rows=len(rows),
        max_skew_identity_error=error,
        max_unequal_identity_error=max_frontier_error,
        summary=summary,
        mc_seeds=list(range(12200, 12208)),
        mc_paths_per_seed_protocol=200000,
        mc_protocols=4,
        python=platform.python_version(),
        numpy=np.__version__,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
