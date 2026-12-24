"""Cross-pass opponent-coverage identity and known cyclic/swap controls."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import hashlib
import itertools
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from run_clock import savecsv
from stress_projected import simplex

BITS = np.array(list(itertools.product([0.0, 1.0], repeat=4)))
PERMS = [(0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0)]
INDEX = {tuple(x): i for i, x in enumerate(BITS)}


def projected(spec):
    kind, mode, p, seed, n, T = spec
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
    rows = []
    for t in range(T + 1):
        if t in [0, 100, 300, 1000, 3000]:
            gap = np.max(x @ A, axis=1) - np.min(y @ A.T, axis=1)
            rows.append(
                dict(
                    game=kind,
                    mode=mode,
                    p=p,
                    eta=0.4,
                    seed=seed,
                    n=n,
                    round=t,
                    gradient_calls_expected_per_round=4 * p,
                    gap_mean=float(gap.mean()),
                    gap_median=float(np.median(gap)),
                    gap_p95=float(np.quantile(gap, 0.95)),
                )
            )
        if t == T:
            break
        if mode == "cyclic_singleton":
            u = (rng.random((n, 1)) < 0.5).astype(float)
            v = 1 - u
        else:
            u = (rng.random((n, 1)) < p).astype(float)
            v = (rng.random((n, 1)) < p).astype(float)
        # Swap opposite-player availability across stages: s=v,t=u gives h=p.
        xp = simplex(x - 0.4 * u * (y @ A.T))
        yp = simplex(y + 0.4 * v * (x @ A))
        x, y = simplex(x - 0.4 * v * (yp @ A.T)), simplex(y + 0.4 * u * (xp @ A))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="crosspass_results")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    tic = time.time()
    rng = np.random.default_rng(50061)
    rows = []
    for k in range(10000):
        base = rng.dirichlet(np.full(16, 0.25))
        law = np.zeros(16)
        for perm in PERMS:
            for i, bits in enumerate(BITS):
                law[INDEX[tuple(bits[list(perm)])]] += base[i] / 4
        # Mix idle/all-active mass to explore small and large marginals.
        weight = rng.uniform(0.02, 1)
        endpoint = 0 if k % 2 == 0 else 15
        law *= weight
        law[endpoint] += 1 - weight
        marg = law @ BITS
        p = float(marg[0])
        h1 = float(law @ (BITS[:, 2] * BITS[:, 1]))
        h2 = float(law @ (BITS[:, 3] * BITS[:, 0]))
        h = (h1 + h2) / 2
        a = 10 ** rng.uniform(-2, 2)
        b = 10 ** rng.uniform(-3, 1)
        matrices = np.array(
            [[[1 - a * b * s * v, -b * s], [b * t, 1 - a * b * t * u]] for u, v, s, t in BITS]
        )
        gram = np.einsum("n,nji,njk->ik", law, matrices, matrices)
        r = 1 + p * b * b - 2 * h * a * b + h * a * a * b * b
        err = float(np.max(np.abs(gram - r * np.eye(2))))
        rel = err / max(1, abs(r))
        rows.append(
            dict(
                draw=k,
                p=p,
                h=h,
                a=a,
                b=b,
                r=r,
                absolute_error=err,
                relative_error=rel,
                marginal_error=float(np.max(np.abs(marg - p))),
                coverage_error=abs(h1 - h2),
            )
        )
    savecsv(out / "crosspass_identity.csv", rows)
    specs = []
    for game in ["matching_pennies", "rock_paper_scissors"]:
        for p in [0.25, 0.5, 0.75]:
            for seed in range(8):
                specs.append((game, "opponent_swap", p, 23200 + seed, 2000, 3000))
        for seed in range(8):
            specs.append((game, "cyclic_singleton", 0.5, 23200 + seed, 2000, 3000))
    result = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(projected, specs, chunksize=1):
            result.extend(row)
    savecsv(out / "projected_controls.csv", result)
    meta = dict(
        started_utc=started,
        ended_utc=datetime.now(timezone.utc).isoformat(),
        runtime_seconds=time.time() - tic,
        workers=args.workers,
        joint_law_draws=10000,
        law_support_size=16,
        projected_tasks=len(specs),
        projected_paths=len(specs) * 2000,
        projected_game_classes=2,
        max_absolute_error=max(r["absolute_error"] for r in rows),
        max_relative_error=max(r["relative_error"] for r in rows),
        numpy=np.__version__,
        python=platform.python_version(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
