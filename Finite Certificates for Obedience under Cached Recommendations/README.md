# Finite Certificates for Obedience under Cached Recommendations

Yihao He, Keyi Li, Quanyi Li · AAMAS 2027

[Paper](paper/main.pdf) · [LaTeX](paper/main.tex) · [Supplementary proofs](proofs/supplement.pdf)

## Reproduction

Run with Python 3.12 from this directory.

```sh
python -m pip install -r requirements.txt
python reproduce.py
python audit.py
python plot_figures.py
```

[reproduce.py](reproduce.py) enumerates 13,730,512 decision histories and checks the saved gains and witnesses. [audit.py](audit.py) evaluates the three information sets for each player. [plot_figures.py](plot_figures.py) draws Figures 1–4. Outputs go to `results/`.

| Experiment | Data |
| --- | --- |
| Games and delivery laws | [11 games and 25 settings](configs/design.json) |
| Action and cache age | [1,620 entries](data/age_audit.csv) |
| Finite-history bounds | [550 player cases](data/finite_checks.csv) |
| Profitable deviations | [162 witnesses](data/witnesses.csv) |
| Probability-weighted gains | [Individual cases](data/weighted_cases.csv) · [Quartiles](data/weighted_gains.csv) |
| Full-support sources | [Audit counts for 600 cases](data/full_support_summary.csv) |

## Additional games

Use `python audit.py design.json --out results/custom` with the format in [configs/design.json](configs/design.json). Each game specifies two payoff matrices and a joint recommendation distribution in row-player coordinates. Each delivery triple gives the two marginal receipt probabilities and the probability of joint receipt. The script writes the conditional gain bounds and a finite witness for each violation.

## Paper

Run `tectonic main.tex` in `paper/` and `tectonic supplement.tex` in `proofs/`.
