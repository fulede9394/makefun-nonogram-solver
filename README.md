# Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/fulede9394/makefun-nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/fulede9394/makefun-nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A from-scratch nonogram solver for the make.fun bounty
[Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202).
One run answers all 10 instances of a set.

## How it works

- **Line solving by placement DP.** Each row and column is analysed with a
  forward/backward dynamic program over its clue's block placements, so
  every cell forced by all consistent placements is fixed at once.
  Propagation repeats over rows and columns until nothing changes.
- **Search.** When propagation stalls, the solver branches on a cell of the
  most constrained undecided line (fewest unknowns), trying filled first,
  then empty, propagating after every guess — deterministic order throughout.
- **Deterministic budget.** The search is capped by a counted node budget,
  never by wall-clock time, so two runs on the same set write identical bytes.
- **Validation.** A finished grid is re-checked against every row and column
  clue before it is written out.

## Local run

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` reads `<input>/<id>/puzzle.txt` and writes
`<output>/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
Node 22, no dependencies, no network.

## License

MIT — see [LICENSE](LICENSE).
