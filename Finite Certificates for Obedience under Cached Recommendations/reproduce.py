"""Recompute the initial suite, age audit, witnesses and probability-weighted gains."""

import csv
import json
import math
from pathlib import Path

import numpy as np
from audit import run_suite

root = Path(__file__).resolve().parent
(root / "results").mkdir(exist_ok=True)
design = json.loads((root / "configs/design.json").read_text())
configs = design["rates_couplings"]
games = {
    name: tuple(np.asarray(x, dtype=float) for x in arrays)
    for name, arrays in design["games"].items()
}
GAMES = {name: games[name] for name in ("BattleOfSexes", "Chicken", "Coordination3")}


def terms(U1, U2, mu):
    out = []
    for i, U in enumerate([U1, U2.T]):
        mm = mu if i == 0 else mu.T
        marginal = mm.sum(axis=1)
        op = mm.sum(axis=0)
        C = np.zeros_like(U)
        P = np.zeros_like(U)
        for a in range(len(U)):
            cond = mm[a] / marginal[a]
            for b in range(len(U)):
                C[a, b] = (U[b] - U[a]) @ cond
                P[a, b] = (U[b] - U[a]) @ op
        out.append((marginal, C, P))
    return out


def analysis(game, q1, q2, s):
    U1, U2, mu = GAMES[game]
    d = max(0.0, 1 - q1 - q2 + s)
    same = s / (q1 + q2 - s)
    result = []
    for i, (marg, C, P) in enumerate(terms(U1, U2, mu)):
        qi = [q1, q2][i]
        K = int(np.ceil(np.log(1e-14) / np.log1p(-qi)))
        ages = np.arange(K)
        w = s / qi * (min(1.0, d / (1 - qi)) ** ages)
        g = w[:, None, None] * C + (1 - w[:, None, None]) * P
        age = float(np.sum(qi * (1 - qi) ** ages * (g.max(axis=2) @ marg)))
        action_g = same * C + (1 - same) * P
        action = float(action_g.max(axis=1) @ marg)
        result.append(
            dict(
                action_gain=action,
                age_gain=age,
                max_action_conditional=float(action_g.max()),
                tail_mass=(1 - qi) ** K,
                min_C=float(C.min()),
                max_C=float(C.max()),
            )
        )
    return result


rows, witness = run_suite(games, configs)


def save(name, rs):
    with (root / "results" / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rs[0])
        w.writeheader()
        w.writerows(rs)


save("finite_checks.csv", rows)
save("witnesses.csv", witness)
# Independent exact rational minimal cases, no asymptotic substitution.
from fractions import Fraction as F

assert 1 - 2 * F(1, 10) / F(2, 5) == F(1, 2)
assert (F(1, 10) / (F(4, 5) - F(1, 10)) + (1 - F(1, 10) / (F(4, 5) - F(1, 10))) / 2) == F(4, 7)
(root / "results" / "matching_exact.json").write_text(
    json.dumps(
        {
            "q1": "2/5",
            "q2": "2/5",
            "s": "1/10",
            "history_gain": "1/2",
            "matching_reward": "4/7",
            "zero_s_gain": "0",
            "zero_s_reward": "1/2",
            "positive_safe_min_s": "1/5",
        },
        indent=2,
    )
)

ages = []
for game in GAMES:
    for q in np.linspace(0.1, 0.99, 180):
        for name, s in [
            ("anticorrelated", max(0.0, 2 * q - 1)),
            ("independent", q * q),
            ("synchronous", q),
        ]:
            values = analysis(game, q, q, s)
            ages.append(
                dict(
                    game=game,
                    q1=q,
                    q2=q,
                    s=s,
                    coupling=name,
                    action_gain=max(z["action_gain"] for z in values),
                    age_gain=max(z["age_gain"] for z in values),
                )
            )
save("age_audit.csv", ages)


def verify(name, rows):
    with (root / "data" / name).open(encoding="utf-8-sig") as file:
        original = list(csv.DictReader(file))
    assert len(original) == len(rows), (name, len(original), len(rows))
    for i, (a, b) in enumerate(zip(original, rows)):
        assert a.keys() == b.keys()
        for field, x in a.items():
            try:
                equal = math.isclose(float(x), float(b[field]), rel_tol=1e-9, abs_tol=1e-12)
            except ValueError:
                equal = x == str(b[field])
            assert equal, (name, i, field, x, b[field])
    print(name, len(rows), "rows verified")


verify("age_audit.csv", ages)
verify("finite_checks.csv", rows)
verify("witnesses.csv", witness)
assert sum(r["histories_checked"] for r in rows) == 13730512


def case(x):
    return tuple(x[k] for k in ["game", "player", "q1", "q2", "s"])


positive = {case(r) for r in witness}
assert len(positive) == 162
output = []
for T in [7, 10]:
    gains = [
        r["finite_horizon_exante"] for r in rows if r["depth"] == T and case(r) in positive
    ]
    q1, median, q3 = np.quantile(gains, [0.25, 0.5, 0.75])
    output.append(
        dict(
            actions=3 if T == 7 else 2,
            horizon=T,
            cases=len(gains),
            q25=q1,
            median=median,
            q75=q3,
        )
    )
verify("weighted_gains.csv", output)
weighted = []
for r in rows:
    if case(r) in positive:
        weighted.append(
            {
                k: r[k]
                for k in ("game", "player", "q1", "q2", "s", "depth", "finite_horizon_exante")
            }
        )
verify("weighted_cases.csv", weighted)
save("weighted_cases.csv", weighted)
for row in output:
    print(row["horizon"], row["cases"], *(f"{row[k]:.4f}" for k in ["q25", "median", "q75"]))
save("weighted_gains.csv", output)
