"""Local symbolic and focused numerical audit; independent of remote grid run."""

import argparse
import csv
import datetime
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import sympy as sp

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/threshold_results")
args = ap.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
start = datetime.datetime.now(datetime.timezone.utc)
tic = time.perf_counter()
p, q, g = sp.symbols("p q g", positive=True)
nu = [g - 1, -g - 1]
d = p - q
L = sp.Matrix(
    2,
    2,
    lambda i, j: 2 * d * nu[i] + (p - 3 * q) * nu[i] ** 2 / 2 if i == j else d * nu[j] ** 2 / 2,
)
Q = sp.Matrix(
    2, 2, lambda i, j: d * nu[i] ** 2 / 2 + q * nu[i] ** 4 if i == j else d * nu[j] ** 2 / 2
)
tr_expected = p * (g * g - 3) - q * (3 * g * g - 1)
det_expected = (1 - g * g) * (2 * p * p + (g * g - 1) * p * q - 2 * g * g * q * q)
trace_res = sp.simplify(sp.trace(L) - tr_expected)
det_res = sp.factor(L.det() - det_expected)
assert trace_res == 0 and det_res == 0
rows = []
for pv in [0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]:
    for gv in [1.001, 1.01, 1.1, 1.25, 1.5, 2, 3, 5, 10, 100]:
        rc = (gv * gv - 1 + np.sqrt((gv * gv - 1) ** 2 + 16 * gv * gv)) / (4 * gv * gv)
        for offset in [-0.05, -0.001, -1e-6, 0, 1e-6, 0.001, 0.05]:
            rv = rc + offset
            qv = pv * rv
            if not (max(0, 2 * pv - 1) <= qv <= pv):
                continue
            nv = np.array([gv - 1, -gv - 1])
            dv = pv - qv
            lv = np.array(
                [
                    [
                        2 * dv * nv[i] + (pv - 3 * qv) * nv[i] ** 2 / 2
                        if i == j
                        else dv * nv[j] ** 2 / 2
                        for j in range(2)
                    ]
                    for i in range(2)
                ]
            )
            qmat = np.array(
                [
                    [
                        dv * nv[i] ** 2 / 2 + qv * nv[i] ** 4 if i == j else dv * nv[j] ** 2 / 2
                        for j in range(2)
                    ]
                    for i in range(2)
                ]
            )
            eig, vec = np.linalg.eig(lv)
            idx = int(np.argmax(eig.real))
            lam = float(eig[idx].real)
            v = np.abs(vec[:, idx].real)
            v /= v.max()
            if offset > 0:
                assert lam < 0
                t = min((0.1 / (gv + 1)) ** 2, -lam / (2 * np.max(qmat @ v / v)))
            else:
                t = (0.1 / (gv + 1)) ** 2
            # Compare the shifted Metzler generator to zero, avoiding loss of a
            # sub-ulp gap when its multiplier is rounded to exactly one.
            alpha = float(np.linalg.eigvals(lv + t * qmat).real.max())
            radius = 1 + t * alpha
            if offset > 0:
                assert alpha < 0, (pv, gv, offset, alpha)
            else:
                assert alpha > 0, (pv, gv, offset, alpha)
            rows.append(
                dict(
                    p=pv,
                    gamma=gv,
                    q=qv,
                    ratio=rv,
                    critical_ratio=rc,
                    offset=offset,
                    eta=float(np.sqrt(t)),
                    leading_L=lam,
                    shifted_generator_alpha=alpha,
                    ms_radius=radius,
                    expected_stable=offset > 0,
                )
            )
with (OUT / "boundary.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
symbolic = dict(
    trace_residual=str(trace_res),
    determinant_residual=str(det_res),
    trace=sp.sstr(sp.factor(sp.trace(L))),
    determinant=sp.sstr(sp.factor(L.det())),
)
(OUT / "symbolic.json").write_text(json.dumps(symbolic, indent=2), encoding="utf-8")
end = datetime.datetime.now(datetime.timezone.utc)
meta = dict(
    started_utc=start.isoformat(),
    ended_utc=end.isoformat(),
    runtime_seconds=time.perf_counter() - tic,
    execution="CPU; one process",
    workers=1,
    boundary_configurations=len(rows),
    stable_rows=sum(r["expected_stable"] for r in rows),
    failed_assertions=0,
    numpy=np.__version__,
    sympy=sp.__version__,
    python=platform.python_version(),
    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
)
(OUT / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(json.dumps(meta, indent=2))
