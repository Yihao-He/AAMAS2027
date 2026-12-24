"""Eight-worker constrained-game and typical-path audit.
Two-pass player availability is held fixed per round except explicit stage-resample control.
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
from run_clock import MASKS, K, probabilities, savecsv


def simplex(X):
    U = np.sort(X, axis=1)[:, ::-1]
    css = np.cumsum(U, axis=1) - 1
    idx = np.arange(1, X.shape[1] + 1)
    positive = U - css / idx > 0
    rho = positive.sum(axis=1) - 1
    theta = css[np.arange(X.shape[0]), rho] / (rho + 1)
    return np.maximum(X - theta[:, None], 0.0)


def task(spec):
    kind, mode, p, eta, seed, n, T = spec
    rng = np.random.default_rng(seed)
    A = (
        np.array([[1.0, -1.0], [-1.0, 1.0]])
        if kind == "matching_pennies"
        else np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])
    )
    A /= np.linalg.norm(A, 2)
    d = A.shape[0]
    x = rng.dirichlet(np.full(d, 2.0), size=n)
    y = rng.dirichlet(np.full(d, 2.0), size=n)
    q = p if mode == "common" else p * p
    pi = probabilities(p, q)
    a, b = (2.0, 0.25) if mode == "unequal_independent" else (eta, eta)
    rows = []
    for t in range(T + 1):
        if t in [0, 100, 300, 1000, 3000]:
            energy = np.sum((x - 1 / d) ** 2 + (y - 1 / d) ** 2, axis=1)
            gap = np.max(x @ A, axis=1) - np.min(y @ A.T, axis=1)
            rows.append(
                dict(
                    game=kind,
                    mode=mode,
                    p=p,
                    eta=eta,
                    predictor=a,
                    corrector=b,
                    seed=seed,
                    n=n,
                    round=t,
                    gradient_calls_expected_per_round=(
                        2 + 2 * p if mode == "full_predictor" else 4 * p
                    ),
                    energy_mean=float(energy.mean()),
                    energy_median=float(np.median(energy)),
                    gap_mean=float(gap.mean()),
                    gap_median=float(np.median(gap)),
                    gap_p95=float(np.quantile(gap, 0.95)),
                    fraction_gap_lt_1e_4=float(np.mean(gap < 1e-4)),
                )
            )
        if t == T:
            break
        masks = rng.choice(4, n, p=pi)
        u = ((masks == 1) | (masks == 3)).astype(float)[:, None]
        v = ((masks == 2) | (masks == 3)).astype(float)[:, None]
        pu, pv = (np.ones_like(u), np.ones_like(v)) if mode == "full_predictor" else (u, v)
        xp = simplex(x - a * pu * (y @ A.T))
        yp = simplex(y + a * pv * (x @ A))
        if mode == "stage_resample":
            masks = rng.choice(4, n, p=pi)
            u = ((masks == 1) | (masks == 3)).astype(float)[:, None]
            v = ((masks == 2) | (masks == 3)).astype(float)[:, None]
        xn = simplex(x - b * u * (yp @ A.T))
        yn = simplex(y + b * v * (xp @ A))
        x, y = xn, yn
    return rows


def lyapunov(spec):
    p, q, eta, seed, n, T = spec
    rng = np.random.default_rng(seed)
    pi = probabilities(p, q)
    As = np.array([np.eye(2) - eta * M @ K + eta**2 * M @ K @ M @ K for M in MASKS])
    z = rng.normal(size=(n, 2))
    z /= np.linalg.norm(z, axis=1)[:, None]
    logs = np.zeros(n)
    for t in range(T):
        s = rng.choice(4, n, p=pi)
        z = np.einsum("nij,nj->ni", As[s], z)
        norm = np.linalg.norm(z, axis=1)
        logs += np.log(norm)
        z /= norm[:, None]
    e = logs / T
    return dict(
        p=p,
        q=q,
        eta=eta,
        seed=seed,
        n=n,
        T=T,
        lyapunov_mean=float(e.mean()),
        lyapunov_sd=float(e.std()),
        lyapunov_p05=float(np.quantile(e, 0.05)),
        lyapunov_p95=float(np.quantile(e, 0.95)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="projected_results")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    tic = time.time()
    tasks = []
    for kind in ["matching_pennies", "rock_paper_scissors"]:
        for mode in [
            "independent",
            "common",
            "unequal_independent",
            "stage_resample",
            "full_predictor",
        ]:
            for p in [0.25, 0.5, 0.75]:
                for seed in range(8):
                    tasks.append((kind, mode, p, 0.4, 23200 + seed, 2000, 3000))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(task, tasks, chunksize=1):
            rows.extend(r)
    savecsv(out / "projected_games.csv", rows)
    specs = [
        (p, q, 0.4, 41200 + i, 1000, 20000)
        for i in range(8)
        for p in [0.25, 0.5, 0.75]
        for q in [p * p, p]
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        lys = list(pool.map(lyapunov, specs, chunksize=1))
    savecsv(out / "lyapunov.csv", lys)
    meta = dict(
        started_utc=started,
        ended_utc=datetime.now(timezone.utc).isoformat(),
        runtime_seconds=time.time() - tic,
        workers=args.workers,
        projected_tasks=len(tasks),
        projected_paths=len(tasks) * 2000,
        projected_game_classes=2,
        lyapunov_tasks=len(specs),
        lyapunov_paths=len(specs) * 1000,
        lyapunov_rounds=20000,
        numpy=np.__version__,
        python=platform.python_version(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
