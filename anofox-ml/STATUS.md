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

All v2 stages done (branch `anofox-ml-v2`, not pushed): fev frozen 73df79f, test c0f807e;
GIFT-Eval frozen a818847, test ae850e2; FETS frozen aa7548c, evaluation run; READMEs updated.
Results: README "v2". Not committed: `*/runs/`, `../fets/results/scores_anofox_ml*.parquet`.

## v3 (GIFT-Eval only; running) - branch anofox-ml-v3

90 validation windows per configuration, 3 folds; aggregate `scripts/gift_v3_eval.py`.
Done: round 1 targets/objectives (`runs/v3r1`), round 2 features + direct quantiles (`runs/v3r2`;
config split `gift-eval/v3_config_groups.json`: sub-hourly vs rest). Running: rounds 3-5 as one
chain `scripts/gift_v3_search.py` (done marker `gift-eval/v3_search.done`, decisions
`gift-eval/v3_search_log.json`). Then: calibration/blend choice from the post variants
(width factor, weight vs naive) per part, per-configuration weights (`select_mix.py gift`),
freeze `gift-eval/frozen_choices_v3.json` (rows 400k+100k if round 5 supports it), commit,
one test run, README.
Label: "v3, developed after v1's and v2's test results were known; all v3 choices on validation
windows only".
