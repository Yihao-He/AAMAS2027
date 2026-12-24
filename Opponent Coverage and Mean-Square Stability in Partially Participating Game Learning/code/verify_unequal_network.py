"""Unequal-rate reproduction for unequal rates in the four-player family."""

import argparse
import csv
import datetime
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/unequal_network_results")
args = ap.parse_args()
O = Path(args.out)
O.mkdir(parents=True, exist_ok=True)
start = datetime.datetime.now(datetime.timezone.utc)
tic = time.perf_counter()
J = np.array([[0.0, 1.0], [-1.0, 0.0]])
K0 = np.kron(np.eye(2), J)
K1 = np.kron(J, np.eye(2))
rows = []
rng = np.random.default_rng(74108)
specs = []
for i in range(3000):
    p = rng.uniform(0.01, 0.99)
    q = rng.uniform(max(0, 2 * p - 1), p)
    g = 10 ** rng.uniform(-2, 1)
    a = 10 ** rng.uniform(-2, 2)
    b = 10 ** rng.uniform(-3, 1)
    specs.append((p, q, g, a, b, "random"))
for g in [1.5, 2.0]:
    for a in [0.01, 0.1, 1.0, 2.0, 10.0, 100.0]:
        for b in [0.0001, 0.001, 0.01, 0.05, 0.1, 0.2, 0.4, 1.0]:
            specs.append((0.25, 0.15, g, a, b, "witness"))
for i, (p, q, g, a, b, kind) in enumerate(specs):
    K = K0 + g * K1
    nu = np.array([g - 1, -g - 1])
    d = p - q
    B = np.array(
        [
            [
                1
                + 2 * a * b * (d * nu[j] - q * nu[j] ** 2)
                + b * b * (p + q) * nu[j] ** 2 / 2
                + a * a * b * b * (d * nu[j] ** 2 / 2 + q * nu[j] ** 4)
                if j == k
                else d * nu[k] ** 2 * b * b * (1 + a * a) / 2
                for k in range(2)
            ]
            for j in range(2)
        ]
    )
    As = []
    for u, v in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        M = np.diag([u, u, v, v])
        As.append(np.eye(4) - b * M @ K + a * b * M @ K @ M @ K)
    pi = [1 - 2 * p + q, d, d, q]
    lift = sum(w * np.kron(A, A) for w, A in zip(pi, As))
    rho = float(np.max(np.abs(np.linalg.eigvals(lift))))
    rb = float(np.max(np.abs(np.linalg.eigvals(B))))
    err = abs(rho - rb) / max(1, rho)
    assert err < 1e-10, (i, err)
    rows.append(
        dict(
            draw=i,
            kind=kind,
            p=p,
            q=q,
            gamma=g,
            a=a,
            b=b,
            ratio=q / p,
            unequal_existence_threshold=1 / g,
            rho_full_covariance=rho,
            rho_two_energy=rb,
            relative_spectral_error=err,
            B11=B[0, 0],
            B12=B[0, 1],
            B21=B[1, 0],
            B22=B[1, 1],
        )
    )
with (O / "unequal_family.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
end = datetime.datetime.now(datetime.timezone.utc)
meta = dict(
    started_utc=start.isoformat(),
    ended_utc=end.isoformat(),
    runtime_seconds=time.perf_counter() - tic,
    execution="CPU; one process",
    workers=1,
    random_configurations=3000,
    witness_configurations=96,
    numpy=np.__version__,
    python=platform.python_version(),
    max_relative_spectral_error=max(r["relative_spectral_error"] for r in rows),
    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
)
(O / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(json.dumps(meta, indent=2))
for r in rows:
    if r["kind"] == "witness" and r["a"] == 1 and r["b"] == 0.05:
        print(json.dumps(r))
