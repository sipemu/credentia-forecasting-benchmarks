-- Global LightGBM (anofox_ml LgbmRegressor) on the feature table trx (features.sql, mode 'train'),
-- applied to fcx (mode 'fc'), in the style of a production demand-forecasting pipeline (tuned
-- fit, conformal calibration):
--   1. inner validation: a model on the rows whose target lies at least H steps before the cutoff
--      (is_inner) with {n_val} trees (mlcore: 250, refitted with 500 when the best count is above 150) predicts the calibration rows (origins T >= c - H, targets
--      <= c; out of sample for it); the tree count k minimises their loss (ml_staged_predict): the
--      fit's own objective with its weight s ({loss}: squared error, or the Tweedie deviance; the
--      template's MAE picks ~10 trees on intermittent panels, where MAE favours zero forecasts)
--   2. split-conformal residuals of that model at k trees, normalised by d (the series' mean
--      absolute (seasonal) difference up to T, scaled): their quantiles per horizon bucket
--   3. final fit with k trees on every training row; forecast = s * (pred + d * quantile)
--      (composed in mlcore.py, which fills buckets without calibration rows from their neighbours)
-- Python fills {x} (the feature groups' list_concat), {params} (JSON without n_estimators),
-- {n_val}, {H}, {nb} (horizon buckets), {tb} (v2: the baseline the target is taken relative to;
-- 0 in v1).
CREATE OR REPLACE TEMP TABLE tr AS
  SELECT is_cal, is_inner, h, s, d, ytarget - {tb} AS ytarget, list_transform({x}, v -> coalesce(v::DOUBLE, 'NaN'::DOUBLE)) x FROM trx;
CREATE OR REPLACE TEMP TABLE fx AS
  SELECT uid, h, s, d, {tb} AS base, list_transform({x}, v -> coalesce(v::DOUBLE, 'NaN'::DOUBLE)) x FROM fcx;

-- @inner
CREATE OR REPLACE TEMP TABLE m_val AS
  SELECT ml_fit_agg('LgbmRegressor', ytarget, x, '{{{params}, "n_estimators": {n_val}}}', {weight}) model
  FROM tr WHERE {inner};
CREATE OR REPLACE TEMP TABLE val AS
  SELECT tr.h, tr.s, tr.d, tr.ytarget, ml_staged_predict(m_val.model, tr.x) stages FROM tr, m_val WHERE tr.is_cal;
CREATE OR REPLACE TEMP TABLE tuning AS
  SELECT k n_trees, sum({weight} * {loss}) / sum({weight}) mae FROM val, range(10, {n_val} + 1, 10) r(k) GROUP BY k;
SET VARIABLE best = (SELECT arg_min(n_trees, mae) FROM tuning);

-- @final
CREATE OR REPLACE TEMP TABLE qt AS
  SELECT least({nb}, ceil({nb} * h / {H})::INT) b, count(*) n,
    quantile_cont((ytarget - stages[getvariable('best')]) / {band}, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) q
  FROM val GROUP BY 1;

CREATE OR REPLACE TEMP TABLE m AS
  SELECT ml_fit_agg('LgbmRegressor', ytarget, x, '{{{params}, "n_estimators": ' || getvariable('best') || '}}', {weight}) model FROM tr;
CREATE OR REPLACE TEMP TABLE qf AS
  SELECT fx.uid, fx.h, fx.s, fx.d, fx.base + ml_predict(m.model, fx.x) pred FROM fx, m;
