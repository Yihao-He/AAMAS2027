"""Read the recorded numerical outputs and reproduce the main reported summaries."""

import argparse
import csv
import json
from pathlib import Path


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    root = Path(args.data)
    network = read(root / "network_results" / "network_family.csv")
    failures = sum(
        row["all_pairs_stable"] == "True" and row["network_unstable"] == "True"
        for row in network
    )
    assert len(network) == 22816 and failures == 2256
    skew = read(root / "stress_results" / "random_games.csv")
    print(
        "NETWORK",
        json.dumps({"configurations": len(network), "composition_failures": failures}),
    )
    print("SKEW_ROWS", len(skew))
    threshold = read(root / "threshold_results" / "boundary.csv")
    stable = sum(row["expected_stable"] == "True" for row in threshold)
    assert len(threshold) == 458 and stable == 179
    print("THRESHOLD", json.dumps({"configurations": len(threshold), "stable": stable}))
    unequal = read(root / "unequal_network_results" / "unequal_family.csv")
    assert len(unequal) == 3096
    for row in unequal:
        if row["kind"] == "witness" and float(row["a"]) == 1 and float(row["b"]) == 0.05:
            print(
                "UNEQUAL_WITNESS",
                json.dumps(
                    {
                        key: row[key]
                        for key in ["gamma", "a", "b", "rho_two_energy", "rho_full_covariance"]
                    }
                ),
            )
    projected = read(root / "projected_results" / "projected_games.csv")
    controls = read(root / "crosspass_results" / "projected_controls.csv")
    rows = projected + controls
    summary = {}
    for row in rows:
        if float(row["p"]) != 0.25 or int(row["round"]) != 3000:
            continue
        key = (row["game"], row["mode"])
        summary.setdefault(key, []).append(float(row["gap_mean"]))
    for (game, mode), values in sorted(summary.items()):
        assert len(values) == 8
        print(
            "PROJECTED",
            json.dumps(
                {
                    "game": game,
                    "protocol": mode,
                    "seeds": len(values),
                    "final_mean_gap": sum(values) / len(values),
                }
            ),
        )
    for protocol in ["independent", "common"]:
        curve = read(root / "clock_results" / (protocol + "_trajectories.csv"))
        final = curve[-1]
        print(
            "SCALAR",
            json.dumps(
                {
                    "protocol": protocol,
                    "round": final["t"],
                    "expected_energy": final["exact_energy"],
                    "mean_vector_energy": final["exact_mean_vector_energy"],
                }
            ),
        )


if __name__ == "__main__":
    main()
