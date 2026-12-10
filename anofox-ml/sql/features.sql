-- Global direct multi-horizon feature table, leakage-free by construction (in the style of a
-- production demand-forecasting pipeline built with anofox_ml, adapted to any frequency).
--
-- Input tables (registered by scripts/mlcore.py):
--   panel(uid, t, ts, y, c0..cK)  one dense row per series and step: t = position since the series'
--                                 start, y NULL where missing or in the future, c* known covariates
--   cut(uid, c)                   the series' last observed position (the cutoff)
-- Python fills {placeholders}: {mode} ('train' | 'fc'), {p} period, {H} horizon, window lengths
-- {w_mid} {w_long} {w_prev}, {m} difference lag, {lags}, {cov}, {seasonal}, {W_ts}, sampling rates
-- {po} {pc} {ph} (per million) and the output table {out}.
--
-- One row per (series uid, origin T, horizon h). Every feature reads positions <= T only. Training
-- rows (mode 'train') have T + h <= c (every target known at the cutoff); forecast rows (mode 'fc')
-- have T = c, h = 1..H. Values are scaled by s = mean |y| over the last w_long steps up to T.
CREATE OR REPLACE TEMP TABLE hist AS
  SELECT p.uid, p.t, p.ts, p.y FROM panel p JOIN cut USING (uid) WHERE p.t <= cut.c;

-- per (series, origin T): windows over rows <= T only (ROWS ... PRECEDING / CURRENT ROW); only the
-- origins kept by the sample (training: a deterministic hash, the calibration origins T >= c - H at
-- their own rate) or the forecast origin T = c of every series are stored
CREATE OR REPLACE TEMP TABLE o AS
  SELECT * EXCLUDE (keep), t >= c - {H} is_cal FROM (
  SELECT uid, t, c, y y0,
    coalesce(nullif(avg(abs(y)) OVER wl, 0), nullif(avg(abs(y)) OVER wall, 0), 1.0) s,
    avg(abs(dy)) OVER wl d_raw, avg(abs(dy1)) OVER wl d1_raw,
    avg(y) OVER w3 r3, avg(y) OVER wm rm, avg(y) OVER wl rl,
    stddev_samp(y) OVER wm sdm, min(y) OVER wm mnm, max(y) OVER wm mxm,
    quantile_cont(y, 0.1) OVER wm q10m, quantile_cont(y, 0.9) OVER wm q90m,
    avg((y = 0)::INT) OVER wl zero_l, avg((y IS NULL)::INT) OVER wl miss_l,
    count(y) OVER wall nobs,
    max(CASE WHEN y <> 0 THEN t END) OVER wall last_nz,
    min(CASE WHEN y IS NOT NULL THEN t END) OVER wall first_t,
    regr_slope(y, t) OVER wm slm, regr_slope(y, t) OVER wl sll,
    avg(y) OVER (PARTITION BY uid ORDER BY t ROWS BETWEEN {w_prev2} PRECEDING AND {w_prev} PRECEDING) rprev,
    [{lags}] lags,
    CASE WHEN '{mode}' = 'fc' THEN t = c
         ELSE t < c AND count(y) OVER wall >= 3
              AND hash(uid || '@' || t::VARCHAR) % 1000000 < CASE WHEN t >= c - {H} THEN {pc} ELSE {po} END END keep
  FROM (SELECT hist.*, cut.c, y - lag(y, {m}) OVER (PARTITION BY uid ORDER BY t) dy,
               y - lag(y, 1) OVER (PARTITION BY uid ORDER BY t) dy1 FROM hist JOIN cut USING (uid))
  WINDOW wall AS (PARTITION BY uid ORDER BY t ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
         w3 AS (PARTITION BY uid ORDER BY t ROWS BETWEEN 2 PRECEDING AND CURRENT ROW),
         wm AS (PARTITION BY uid ORDER BY t ROWS BETWEEN {w_mid1} PRECEDING AND CURRENT ROW),
         wl AS (PARTITION BY uid ORDER BY t ROWS BETWEEN {w_long1} PRECEDING AND CURRENT ROW))
  WHERE keep;


CREATE OR REPLACE TEMP TABLE rows AS
  SELECT og.uid, og.t, h.h, og.c, og.is_cal FROM o og CROSS JOIN range(1, {H} + 1) h(h)
  WHERE CASE WHEN '{mode}' = 'fc' THEN true
        ELSE og.t + h.h <= og.c AND hash(og.uid || '@' || og.t::VARCHAR || '#' || h.h::VARCHAR) % 1000000 < {ph} END;

-- anofox_forecast features on the scaled window of the last W_ts steps up to T: the 18 the template
-- names (ts_features_agg computes all 116 whatever it is asked; the template kept all 116, here the 18
-- are kept because anofox_ml's tree time grows with the number of features)
CREATE OR REPLACE TEMP TABLE tsf AS
  SELECT uid, t, f, [f.variation_coefficient, f.skewness, f.kurtosis, f.linear_trend_slope, f.linear_trend_r_squared,
    f.autocorrelation_lag1, f.autocorrelation_lag2, f.autocorrelation_lag3, f.partial_autocorrelation_lag1,
    f.binned_entropy, f.permutation_entropy, f.lempel_ziv_complexity, f.number_peaks, f.longest_strike_below_mean,
    f.ratio_beyond_r_sigma_2, f.spectral_centroid, f.mean_change, f.percentage_above_mean]::DOUBLE[] g_tsf
  FROM (
    SELECT og.uid, og.t, ts_features_agg(hh.ts, hh.y / og.s, ['mean']) f
    FROM (SELECT uid, t, s FROM o WHERE {use_tsf}) og
    JOIN hist hh ON hh.uid = og.uid AND hh.t BETWEEN og.t - {W_ts} + 1 AND og.t AND hh.y IS NOT NULL
    GROUP BY og.uid, og.t);

-- v3: all 116 ts_features (group tsfa)
CREATE OR REPLACE TEMP TABLE tsfa AS
  SELECT uid, t, list_value(*COLUMNS(* EXCLUDE (uid, t))) g_tsfa
  FROM (SELECT uid, t, COLUMNS(* EXCLUDE (uid, t))::DOUBLE FROM (SELECT uid, t, unnest(f, recursive := true) FROM tsf));

CREATE OR REPLACE TEMP TABLE {out} AS
  SELECT r.uid, r.t, r.h, r.c, r.is_cal, r.t + r.h <= r.c - {H} is_inner, o.s,
    -- the band's unit: mean |seasonal difference| (else |first difference|, else 0.1) over the last
    -- w_long steps, scaled, at least 0.01 (contexts too short for the seasonal difference had 1e-3
    -- here before, which inflated the normalised residuals a thousandfold)
    greatest(coalesce(nullif(o.d_raw, 0), nullif(o.d1_raw, 0), 0.1 * o.s) / o.s, 0.01) d,
    yt.y / o.s ytarget,
    [r.h::DOUBLE, ln(o.s), o.y0 / o.s] g_base,
    list_transform(o.lags, v -> v / o.s) g_lags,
    [o.r3 / o.s, o.rm / o.s, o.rl / o.s, o.sdm / o.s, o.mnm / o.s, o.mxm / o.s] g_roll,
    {seasonal} g_seas,
    -- steps since the last nonzero value and the series' age, capped at 1000 (forecast contexts are cut)
    [o.zero_l, o.miss_l, least(coalesce(r.t - o.last_nz, 1000), 1000)::DOUBLE, least(r.t - o.first_t, 1000)::DOUBLE] g_int,
    [o.slm / o.s, o.sll / o.s, o.rm / nullif(o.rprev, 0), o.slm * r.h / o.s] g_trend,
    [hour(yt.ts) + minute(yt.ts) / 60.0, isodow(yt.ts), day(yt.ts), month(yt.ts), dayofyear(yt.ts)]::DOUBLE[] g_cal,
    [{cov}]::DOUBLE[] g_cov,
    coalesce(f.g_tsf, list_transform(range(18), i -> NULL::DOUBLE)) g_tsf,
    -- v2: the seasonal naive's and the last value's forecast of the target (scaled; the baselines
    -- of the difference targets), and the extra features: first difference, the change of the
    -- w_mid mean, the 10% and 90% quantiles over w_mid, Fourier terms of the target's position
    -- in the period, and the covariates' change from T to the target
    coalesce({bsn}, o.y0, o.r3, o.rm, 0) / o.s b_sn,
    coalesce(o.y0, o.r3, o.rm, 0) / o.s b_last,
    coalesce(o.y0 + r.h * (o.y0 - o.lags[{K}]) / {K}, o.y0, o.r3, o.rm, 0) / o.s b_drift,
    [(o.y0 - o.lags[1]) / o.s, (o.rm - o.rprev) / o.s, o.q10m / o.s, o.q90m / o.s, {fourier}]::DOUBLE[] g_x2,
    [{covd}]::DOUBLE[] g_covd,
    -- v3: the last value against the w_long trend line, level shifts (w_mid against w_long, the
    -- last 3 against w_mid), the coefficient of variation over w_mid, and the panel's seasonal
    -- profile at the target's phase (training history only: mean of y / the series' mean |y|)
    [(o.y0 - (o.rl + o.sll * {w_long1} / 2.0)) / o.s, (o.rm - o.rl) / o.s, (o.r3 - o.rm) / o.s,
     o.sdm / nullif(abs(o.rm), 0), pf.v]::DOUBLE[] g_x3,
    coalesce(fa.g_tsfa, list_transform(range({n_tsfa}), i -> NULL::DOUBLE)) g_tsfa
  FROM rows r JOIN o ON o.uid = r.uid AND o.t = r.t
  JOIN panel yt ON yt.uid = r.uid AND yt.t = r.t + r.h
  {seasonal_joins}
  LEFT JOIN tsf f ON f.uid = r.uid AND f.t = r.t
  LEFT JOIN tsfa fa ON fa.uid = r.uid AND fa.t = r.t
  LEFT JOIN prof pf ON pf.ph = {phase}
  WHERE '{mode}' = 'fc' OR yt.y IS NOT NULL;

-- leakage guards
SELECT CASE WHEN count(*) FILTER (WHERE '{mode}' = 'train' AND t + h > c) > 0 THEN error('leak: a training target lies after the cutoff') END,
       CASE WHEN count(*) FILTER (WHERE t > c) > 0 THEN error('leak: an origin after the cutoff') END,
       CASE WHEN count(*) FILTER (WHERE '{mode}' = 'fc' AND (t <> c OR ytarget IS NOT NULL)) > 0 THEN error('leak: a forecast row sees its target') END
FROM {out};
