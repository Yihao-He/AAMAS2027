# Opponent Coverage and Mean-Square Stability in Partially Participating Game Learning

Yihao He, Keyi Li, Quanyi Li · AAMAS 2027

[Paper](paper/main.pdf) · [LaTeX](paper/main.tex) · [Derivations](theorem_notes.md)

## Reproduction

Run with Python 3.12 from this directory. Scripts write to `results/`.

```sh
python -m pip install -r requirements.txt
python code/summarize_results.py --data data
python code/protocol_checks.py
python code/five_edge.py
python code/figure1.py
python code/figures23.py
```

The protocol checks enumerate the masks and gradient noise. The five-edge experiment uses eight seeds (309400–309407), each with 256 common initial profiles. Every profile runs for 3,000 rounds under two network schedules and on five isolated edges.

| Experiment | Data |
| --- | --- |
| Four-player family | [22,816 configurations](data/network_results/network_family.csv) |
| Stage sampling and individual rates | [Second-moment radii](data/additional/protocol_checks.csv) |
| Paths, cycles, chorded cycles and cliques | [Counts for 4,000 networks](data/additional/network_counts.csv) |
| Five-edge game | [Summary](data/additional/five_edge_summary.csv) · [Regenerated paired runs](data/additional/five_edge_runs.csv) |
| Random skew games | [4,800 matrices](data/stress_results/random_games.csv) |
| Constrained games | [Projected runs](data/projected_results/) · [Stage sampling](data/crosspass_results/) |

## Thresholds and network dynamics

```sh
python code/verify_network_threshold.py
python code/verify_unequal_network.py
python code/network_certificate.py --workers 4 --out results/network_results
```

For a fresh draw of the Section 7.3 topologies, run `python code/network_sweep.py --seed 2027`. The seed selects a new sample of 500 networks per size and topology. The script saves matrices, group assignments, spectral radii and counts in `results/network_sweep_2027/`.

## Scalar, skew and projected games

```sh
python code/run_clock.py --mc 120000 --out results/clock_results
python code/stress_clock.py --workers 4 --instances 4800 --out results/stress_results
python code/stress_projected.py --workers 4 --out results/projected_results
python code/crosspass_clock.py --workers 4 --out results/crosspass_results
```

## Paper

Run `tectonic main.tex` in `paper/`.
