# anofox_ml: status (resume from here)

v1: done and merged (README "v1"). **v2** (branch `anofox-ml-v2`, not pushed): a real model
development on the validation windows, then one new test run per benchmark, reported as a
second entry ("v2, developed after v1's test results were known; all v2 choices made on
validation windows only"). Iterations: `../ledger/iterations.md` "anofox_ml v2"; runs `v2-*`.

## v2 code changes (all optional per candidate, v1 = defaults)

- Candidates may be dicts `{"name", "groups", "opt"}` (`mlcore.parse`); opt: target
  level | snaive | last | drift (difference from a baseline forecast), objective auto | l2 | l1 |
  huber, LightGBM params, crit loss | mae, max_trees.
- New groups x2 (first difference, change of the w_mid mean, 10/90% quantiles, Fourier terms of
  the target's phase) and covd (covariate change from T to the target).
- Defect fix: panels flag context rows (`ctx`); the forecast origin is the window's cutoff even
  when the context ends in missing values; no naive fill for empty contexts.

## Stages

| Stage | State |
|---|---|
| v2 code + fev smoke (`runs/v2smoke`) | done |
| fev rounds A-C (`runs/v2a`, `v2b`, `v2c`), per-task weight with the naive (leave-one-window-out) | done |
| fev frozen v2 (73df79f), test run (`runs/test_v2`, m5_1D resumed alone) | done: SQL skill 26.7%, 53 of 61 |
| GIFT round A (`runs/v2a`: level/snaive + x2, 400k rows, blends, 3 folds) | running |
| GIFT per-configuration weight, freeze, test | - |
| FETS v2 (development split) | - |
| README v2, top-level README | - |

Settings of the v2 runs: env `ANOFOX_R_MAIN=400000 ANOFOX_R_CAL=100000` (recorded in the
frozen files); `scripts/select_mix.py` chooses the per-task / per-configuration weight.
