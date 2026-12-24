"""Cache posteriors, short histories, and all-history incentive tests."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def run_suite(games, configs):
    """Evaluate every player, game and feasible delivery triple."""
    rows = []
    witness = []
    for name, (U1, U2, mu) in games.items():
        for q1, q2, s in configs:
            for i, (U, mm, qi, qj) in enumerate([(U1, mu, q1, q2), (U2.T, mu.T, q2, q1)]):
                ma = mm.sum(1)
                pi = mm.sum(0)
                supp = np.flatnonzero(ma > 1e-12)
                cond = {int(a): mm[a] / ma[a] for a in supp}
                alpha = s / qi
                beta = (qj - s) / (1 - qi) if qi < 1 else 0.0
                alpha = min(1.0, max(0.0, alpha))
                beta = min(1.0, max(0.0, beta))
                best = (0.0, int(supp[0]), int(supp[0]), "zero", 0)
                for a in supp:
                    verts = (
                        [(pi, "zero", 0)]
                        if alpha == 0
                        else [
                            (alpha * cond[a] + (1 - alpha) * cond[b], "switch", int(b))
                            for b in supp
                        ]
                        + ([(pi, "miss", 0)] if qi < 1 and beta > 0 else [])
                    )
                    for v, kind, b in verts:
                        gains = (U - U[a]) @ v
                        d = int(gains.argmax())
                        g = float(gains[d])
                        if g > best[0]:
                            best = (g, int(a), d, kind, b)
                bound = best[0]
                depth = 10 if len(U) == 2 else 7
                # Empty history cache=-1; no decisions until first receipt. Complete tree, no pruning.
                B = pi[None, :]
                A = np.array([-1])
                P = np.ones(1)
                emax = 0.0
                exante = 0.0
                count = 0
                for h in range(1, depth + 1):
                    Bs = []
                    As = []
                    Ps = []
                    if qi < 1:
                        Bs.append((1 - beta) * B + beta * pi)
                        As.append(A)
                        Ps.append(P * (1 - qi))
                    for a in supp:
                        Bs.append((1 - alpha) * B + alpha * cond[a])
                        As.append(np.full(len(A), a))
                        Ps.append(P * qi * ma[a])
                    B = np.concatenate(Bs)
                    A = np.concatenate(As)
                    P = np.concatenate(Ps)
                    valid = A >= 0
                    gains = np.einsum(
                        "hdj,hj->hd", U[None, :, :] - U[A[valid]][:, None, :], B[valid]
                    )
                    gm = np.maximum(0, gains.max(1))
                    emax = max(emax, float(gm.max(initial=0)))
                    exante = float(gm @ P[valid])
                    count += int(valid.sum())
                assert emax <= bound + 1e-10, (name, qi, qj, s, emax, bound)
                rows.append(
                    dict(
                        game=name,
                        player=i + 1,
                        q1=q1,
                        q2=q2,
                        s=s,
                        alpha=alpha,
                        beta=beta,
                        theory_conditional_sup=bound,
                        enumerated_conditional_max=emax,
                        finite_horizon_exante=exante,
                        depth=depth,
                        histories_checked=count,
                        margin=bound - emax,
                    )
                )
                if bound > 1e-10:
                    g, a, d, kind, b = best
                    delta = U[d] - U[a]
                    D = max(abs(delta))
                    n = 0
                    if kind == "switch":
                        if alpha == 1:
                            n = 1
                        else:
                            n = max(
                                1, int(math.ceil(math.log(g / (8 * D)) / math.log1p(-alpha)))
                            )
                        belief = alpha * cond[a] + (1 - alpha) * (
                            cond[b] + (1 - alpha) ** n * (pi - cond[b])
                        )
                        logp = n * math.log(qi * ma[b]) + math.log(qi * ma[a])
                        length = n + 1
                    elif kind == "miss":
                        n = (
                            1
                            if beta == 1
                            else max(
                                1, int(math.ceil(math.log(g / (8 * D)) / math.log1p(-beta)))
                            )
                        )
                        belief = pi + (1 - beta) ** n * (
                            alpha * cond[a] + (1 - alpha) * pi - pi
                        )
                        logp = math.log(qi * ma[a]) + n * math.log1p(-qi)
                        length = n + 1
                    else:
                        belief = pi
                        logp = math.log(qi * ma[a])
                        length = 1
                    wg = float(delta @ belief)
                    assert wg > 0 and wg <= bound + 1e-10
                    prob = math.exp(logp) if logp > -745 else 0.0
                    witness.append(
                        dict(
                            game=name,
                            player=i + 1,
                            q1=q1,
                            q2=q2,
                            s=s,
                            kind=kind,
                            repeat_action=b,
                            cache=a,
                            deviation=d,
                            length=length,
                            theory_conditional_sup=g,
                            witness_conditional_gain=wg,
                            witness_probability=prob,
                            log_witness_probability=logp,
                            witness_policy_exante_gain=prob * wg,
                            probability_underflow=prob == 0,
                        )
                    )

    return rows, witness


def audit_counts(U, mu, qi, qj, s):
    """Largest conditional gain under each of the two coarser information sets."""
    source = mu.sum(axis=1)
    support = source > 1e-12
    cond = mu[support] / source[support, None]
    prior = mu.sum(axis=0)
    delta = U[None, :, :] - U[support, None, :]

    def gain(weight):
        beliefs = weight * cond + (1 - weight) * prior
        return float(np.einsum("adj,aj->ad", delta, beliefs).max())

    action = gain(s / (qi + qj - s))
    age = gain(s / qi)
    # Later ages interpolate between the fresh posterior and the marginal.
    if qi < 1 and qj > s:
        age = max(age, gain(0))
    return action, age


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "design",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "configs/design.json",
    )
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "results/audits"
    )
    args = parser.parse_args()
    design = json.loads(args.design.read_text())
    games = {
        name: tuple(np.asarray(x, dtype=float) for x in arrays)
        for name, arrays in design["games"].items()
    }
    for name, (u, v, mu) in games.items():
        if (
            u.shape != v.shape
            or mu.shape != u.shape
            or not np.isclose(mu.sum(), 1)
            or np.any(mu < 0)
        ):
            raise ValueError(f"Invalid payoff or probability matrices for {name}")
    for qi, qj, s in design["rates_couplings"]:
        if not (
            0 < qi <= 1 and 0 < qj <= 1 and max(0, qi + qj - 1) - 1e-12 <= s <= min(qi, qj)
        ):
            raise ValueError("Infeasible delivery probabilities")
    cases, witnesses = run_suite(games, design["rates_couplings"])
    args.out.mkdir(exist_ok=True, parents=True)
    for row in cases:
        u, v, mu = games[row["game"]]
        q1, q2, s = row["q1"], row["q2"], row["s"]
        params = (u, mu, q1, q2, s) if row["player"] == 1 else (v.T, mu.T, q2, q1, s)
        action, age = audit_counts(*params)
        bound = row["theory_conditional_sup"]
        assert action <= age + 1e-10 and age <= bound + 1e-10
        row.update(action_sup=action, age_sup=age)
    for key in ["action_sup", "age_sup", "theory_conditional_sup"]:
        print(key, sum(x[key] > 1e-10 for x in cases))
    for filename, records in [("cases.csv", cases), ("witnesses.csv", witnesses)]:
        fields = (
            records[0].keys()
            if records
            else [
                "game",
                "player",
                "q1",
                "q2",
                "s",
                "kind",
                "repeat_action",
                "cache",
                "deviation",
                "length",
                "theory_conditional_sup",
                "witness_conditional_gain",
                "witness_probability",
                "log_witness_probability",
                "witness_policy_exante_gain",
                "probability_underflow",
            ]
        )
        with (args.out / filename).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(records)


if __name__ == "__main__":
    main()
