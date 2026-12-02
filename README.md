# nonogram-solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Alhafidm212/makefun-nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Alhafidm212/makefun-nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty ($150 in USDC).

One program answers all 10 instances of a set in a single run: exact line solving by forward/backward dynamic programming to a fixed point, then full probing (every unknown cell tried both ways), then depth-first search branching on the most constrained line. Work is budgeted in line solves, never wall time, so two runs write the same bytes.

Run: `node /bot/main.ts` (Node 22, standard library only). Reads `/input/<id>/puzzle.txt`, writes `/output/<id>/solution.txt`.
