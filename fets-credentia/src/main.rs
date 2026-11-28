//! FETS benchmark forecasts with a credentia structural state-space model.
//!
//! Model (standardized data `z`): slow local level + mean-reverting AR(1)
//! + stochastic daily Fourier seasonality + stochastic weekly Fourier
//! seasonality (contexts of two weeks or more) + a regression on calendar
//! covariates (off-day/Saturday shift and off-day change of the daily
//! profile). Noise variances are learned by variational message passing
//! (`StateSpace::vmp`), and each window is forecast by the exact Kalman
//! smoother at those variances. The Gaussian predictive gives the
//! 0.1/0.5/0.9 quantiles, mapped back through the data transform.
//!
//! Protocol (no evaluation data used for learning): per (series, context),
//! the variances are learned on a window ending `VALIDATION * h_max` steps
//! before the earliest evaluated horizon. The transform (identity or
//! `ln(y + 0.1 ȳ)` for non-negative series) is picked by the pinball loss of
//! `VALIDATION` forecasts of `h_max` steps in that gap. Windows follow
//! upstream `energy_benchmark.py`: cut `shift` rows from the end, then
//! context = `[-(ctx+h), -h)`, horizon = the last `h` rows.
//!
//! Usage: fets-credentia <export_dir> <out.csv> [series ...]
//!   env FETS_CTX="672,2000,8000" FETS_H="96,192,288" FETS_SHIFTS="5500:1001:132"
//!       FETS_TRANSFORMS="none,log" (candidates)

use std::collections::HashMap;
use std::f64::consts::PI;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use credentia::distributions::{Col, Gamma, Mat};
use credentia::formula::{self, Column, Options};
use credentia::forecast::{OBSERVATION, StateSpace, Variances, normal_quantile};
use rayon::prelude::*;

const QUANTILES: [f64; 3] = [0.1, 0.5, 0.9];
/// Validation forecasts of `h_max` steps between learning and evaluation.
const VALIDATION: usize = 3;
/// The number of validation forecasts (FETS_VAL, default `VALIDATION`).
fn validation() -> usize {
    std::env::var("FETS_VAL").ok().and_then(|v| v.parse().ok()).unwrap_or(VALIDATION)
}
/// The AR(1) coefficient the variances are learned at.
const PHI: f64 = 0.98;

struct Series {
    id: String,
    y: Vec<f64>,
    minute: Vec<f64>,
    weekday: Vec<u32>,
    holiday: Vec<f64>,
    epoch_min: Vec<i64>,
    /// Weather features per row (historical forecast / own columns), if any.
    weather: Option<Vec<Vec<f64>>>,
    /// The ECMWF-run features of the horizon of every evaluation window,
    /// by (shift, horizon).
    nwp: HashMap<(usize, usize), Vec<Vec<f64>>>,
    /// The same per GPS point (raw columns), for BART under FETS_WX=points.
    weather_pts: Option<Vec<Vec<f64>>>,
    nwp_pts: HashMap<(usize, usize), Vec<Vec<f64>>>,
    /// The first row with real weather (earlier rows are filled in).
    wxstart: usize,
    /// Approximate location (lat, lon) for solar geometry (export/<id>.loc).
    loc: Option<(f64, f64)>,
    /// The column of the radiation among the raw weather features.
    rad_col: Option<usize>,
    /// Training mode: BART fitted once on the history before the earliest
    /// window's context.
    trained: Option<Trained>,
}

/// A BART of the standardized target on calendar and raw weather features,
/// fitted on `rows` steps of history (FETS_TRAINMODE=1).
struct Trained {
    state: formula::State,
    mean: f64,
    sd: f64,
    doy: bool,
    rows: usize,
}

/// A CSV of numbers: header and rows.
fn read_table(path: &Path) -> Option<(Vec<String>, Vec<Vec<f64>>)> {
    let text = fs::read_to_string(path).ok()?;
    let mut lines = text.lines();
    let header = lines.next()?.split(',').map(str::to_string).collect();
    Some((header, lines.map(|l| l.split(',').map(|x| x.parse().unwrap()).collect()).collect()))
}

/// Derived wind features for own wind columns (`ws_*`, m/s): square and
/// cube capped at 15 m/s, as for the GPS weather.
fn derive(header: &[String], row: &[f64]) -> Vec<f64> {
    let mut out = row.to_vec();
    for (name, &v) in header.iter().zip(row) {
        if name.starts_with("ws_") {
            out.push(v * v);
            out.push(v.min(15.0).powi(3));
        }
    }
    out
}

fn read_series(path: &Path) -> Series {
    let text = fs::read_to_string(path).expect("read series");
    let mut s = Series {
        id: path.file_stem().unwrap().to_string_lossy().into_owned(),
        y: vec![],
        minute: vec![],
        weekday: vec![],
        holiday: vec![],
        epoch_min: vec![],
        weather: None,
        nwp: HashMap::new(),
        weather_pts: None,
        nwp_pts: HashMap::new(),
        wxstart: 0,
        loc: None,
        rad_col: None,
        trained: None,
    };
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        s.y.push(f[0].parse().unwrap());
        s.minute.push(f[1].parse().unwrap());
        s.weekday.push(f[2].parse().unwrap());
        s.holiday.push(f[3].parse().unwrap());
        s.epoch_min.push(f[4].parse().unwrap());
    }
    let dir = path.parent().unwrap();
    if let Some((header, rows)) = read_table(&dir.join(format!("{}.weather.csv", s.id))) {
        assert_eq!(rows.len(), s.y.len(), "weather rows of {}", s.id);
        s.weather = Some(rows.iter().map(|r| derive(&header, r)).collect());
        s.rad_col = header.iter().position(|h| h == "ghi" || h == "rad_t_dwd" || h.starts_with("irradiance"));
        if let Some((nh, nrows)) = read_table(&dir.join(format!("{}.nwp.csv", s.id))) {
            assert_eq!(&nh[3..], &header[..], "nwp columns of {}", s.id);
            for r in nrows {
                let key = (r[0] as usize, r[1] as usize);
                s.nwp.entry(key).or_insert_with(Vec::new).push(derive(&header, &r[3..]));
            }
        }
    }
    if let Ok(t) = fs::read_to_string(dir.join(format!("{}.loc", s.id))) {
        let v: Vec<f64> = t.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        if v.len() == 2 {
            s.loc = Some((v[0], v[1]));
        }
    }
    if let Ok(t) = fs::read_to_string(dir.join(format!("{}.wxstart", s.id))) {
        s.wxstart = t.trim().parse().unwrap_or(0);
    }
    if std::env::var("FETS_WX").is_ok_and(|w| w == "points") {
        if let Some((_, rows)) = read_table(&dir.join(format!("{}.wxpts.csv", s.id))) {
            assert_eq!(rows.len(), s.y.len(), "point weather rows of {}", s.id);
            s.weather_pts = Some(rows);
            if let Some((_, nrows)) = read_table(&dir.join(format!("{}.nwppts.csv", s.id))) {
                for r in nrows {
                    s.nwp_pts.entry((r[0] as usize, r[1] as usize)).or_insert_with(Vec::new).push(r[3..].to_vec());
                }
            }
        }
    }
    s
}

/// FETS_WEATHER: `off`, `const` (constant coefficients, ARD-shrunk) or
/// `varying` (random-walk coefficients).
fn weather_mode() -> String {
    std::env::var("FETS_WEATHER").unwrap_or_else(|_| "const".into())
}

/// Standardized weather regressors of the context and horizon of a window:
/// the horizon from the ECMWF run of evaluation window `shift` when there
/// is one, else the historical forecast. Columns constant over the context
/// are dropped.
fn weather_rows(s: &Series, start: usize, ctx: usize, h: usize, shift: Option<usize>) -> Option<Vec<Vec<f64>>> {
    let w = s.weather.as_ref()?;
    if weather_mode() == "off" {
        return None;
    }
    let nwp = shift.and_then(|sh| s.nwp.get(&(sh, h)));
    let rows: Vec<&Vec<f64>> = (0..ctx + h)
        .map(|i| match nwp {
            Some(f) if i >= ctx => &f[i - ctx],
            _ => &w[start + i],
        })
        .collect();
    let k = rows[0].len();
    let n = ctx as f64;
    let stats: Vec<(f64, f64)> = (0..k)
        .map(|j| {
            let m = rows[..ctx].iter().map(|r| r[j]).sum::<f64>() / n;
            let v = rows[..ctx].iter().map(|r| (r[j] - m).powi(2)).sum::<f64>() / n;
            (m, v.sqrt())
        })
        .collect();
    let keep: Vec<usize> = (0..k).filter(|&j| stats[j].1 > 1e-9).collect();
    if keep.is_empty() {
        return None;
    }
    Some(rows.iter().map(|r| keep.iter().map(|&j| (r[j] - stats[j].0) / stats[j].1).collect()).collect())
}

/// Steps per day from the median spacing of the context.
fn steps_per_day(epoch_min: &[i64]) -> usize {
    let mut d: Vec<i64> = epoch_min.windows(2).map(|w| w[1] - w[0]).filter(|&x| x > 0).collect();
    d.sort_unstable();
    let step = d.get(d.len() / 2).copied().unwrap_or(15).max(1);
    ((1440 / step) as usize).max(1)
}

/// Calendar regressors at one step: off-day (weekend/holiday) and Saturday
/// shifts and the off-day change of the daily profile (3 harmonics).
fn calendar_row(s: &Series, t: usize) -> Vec<f64> {
    let off = if s.weekday[t] >= 5 || s.holiday[t] > 0.5 { 1.0 } else { 0.0 };
    let sat = if s.weekday[t] == 5 && s.holiday[t] < 0.5 { 1.0 } else { 0.0 };
    let phase = 2.0 * PI * s.minute[t] / 1440.0;
    let mut row = vec![off, sat];
    for j in 1..=3 {
        let (sn, cs) = (j as f64 * phase).sin_cos();
        row.push(off * sn);
        row.push(off * cs);
    }
    row
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Transform {
    None,
    Log,
}

/// The data scale of a window: `x = ln(y + offset)` under the log
/// transform (else `x = y`), then `z = (x - mu) / sd`.
#[derive(Clone, Copy)]
struct Scale {
    mu: f64,
    sd: f64,
    offset: Option<f64>,
}

impl Scale {
    /// The `p` quantile of `y` from `z ~ N(m, s²)` (a monotone map).
    fn quantile(&self, m: f64, s: f64, p: f64) -> f64 {
        self.quantile_z(m, s, normal_quantile(p))
    }

    /// The value of `y` at `m + e s` in the standardized scale.
    fn quantile_z(&self, m: f64, s: f64, e: f64) -> f64 {
        let x = self.mu + self.sd * (m + e * s);
        match self.offset {
            Some(c) => (x.exp() - c).max(0.0),
            None => x,
        }
    }

    /// The predictive mean of `y` (the lognormal mean under the transform).
    fn mean(&self, m: f64, s: f64) -> f64 {
        let (mx, sx) = (self.mu + self.sd * m, self.sd * s);
        match self.offset {
            Some(c) => ((mx + 0.5 * sx * sx).exp() - c).max(0.0),
            None => mx,
        }
    }
}

/// FETS_BART=1: a two-stage hybrid. BART (`y ~ 1 + bart(time of day,
/// weekday, holiday, weather..)`, Gibbs) learns the nonlinear calendar and
/// weather response on the context; the state-space model (without its
/// regression blocks) forecasts BART's residuals. Forecast = BART at the
/// horizon's covariates + forecast residual; variances add.
fn bart_on() -> bool {
    std::env::var("FETS_BART").is_ok_and(|b| b == "1")
}

/// The GPS weather is hourly, held for every step of the hour. FETS_WXINTERP=1
/// interpolates it linearly between the full hours (each hour's value at its
/// full hour); FETS_WXLEAD=1 adds every feature one hour ahead. Both use only
/// the window's own rows (context: historical forecast, horizon: the ECMWF
/// run known at the origin), so nothing past the origin's information enters.
fn smooth_weather(s: &Series, start: usize, w: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let interp = std::env::var("FETS_WXINTERP").is_ok_and(|v| v == "1");
    let lead = std::env::var("FETS_WXLEAD").is_ok_and(|v| v == "1");
    if s.nwp.is_empty() || !(interp || lead) {
        return w;
    }
    let n = w.len();
    let mut w = w;
    if interp {
        let anchors: Vec<usize> = (0..n).filter(|&i| (s.minute[start + i] as i64) % 60 == 0).collect();
        if anchors.len() >= 2 {
            let k = w[0].len();
            let orig = w.clone();
            for pair in anchors.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                for i in a + 1..b {
                    let f = (i - a) as f64 / (b - a) as f64;
                    for j in 0..k {
                        w[i][j] = orig[a][j] + f * (orig[b][j] - orig[a][j]);
                    }
                }
            }
        }
    }
    if lead {
        let spd = steps_per_day(&s.epoch_min[start..start + n]);
        let ahead = (spd / 24).max(1);
        let base = w.clone();
        for i in 0..n {
            let src = &base[(i + ahead).min(n - 1)];
            w[i].extend_from_slice(src);
        }
    }
    w
}

/// The cosine of the solar zenith angle at `epoch_min` (UTC minutes) at
/// `(lat, lon)` in degrees: declination and equation of time by Spencer's
/// day-of-year approximations.
fn cos_zenith(epoch_min: f64, lat: f64, lon: f64) -> f64 {
    let days = epoch_min / 1440.0;
    let doy = days.rem_euclid(365.2425);
    let g = 2.0 * PI * doy / 365.0;
    let decl = 0.006918 - 0.399912 * g.cos() + 0.070257 * g.sin() - 0.006758 * (2.0 * g).cos()
        + 0.000907 * (2.0 * g).sin() - 0.002697 * (3.0 * g).cos() + 0.00148 * (3.0 * g).sin();
    let eot = 229.18 * (0.000075 + 0.001868 * g.cos() - 0.032077 * g.sin() - 0.014615 * (2.0 * g).cos() - 0.040849 * (2.0 * g).sin());
    let utc_min = (epoch_min).rem_euclid(1440.0);
    let solar_min = utc_min + eot + 4.0 * lon;
    let hour_angle = (solar_min / 4.0 - 180.0).to_radians();
    let phi = lat.to_radians();
    phi.sin() * decl.sin() + phi.cos() * decl.cos() * hour_angle.cos()
}

/// FETS_SOLAR=1: per row the sun height (cos zenith at the middle of the
/// step), the clear-sky radiation (Haurwitz) and, with a radiation feature,
/// the clear-sky index (radiation / clear sky, 0 at night).
fn solar_columns(s: &Series, start: usize, n: usize, raw: Option<&Vec<Vec<f64>>>) -> Vec<(String, Vec<f64>)> {
    let Some((lat, lon)) = s.loc else { return vec![] };
    if !std::env::var("FETS_SOLAR").is_ok_and(|v| v == "1") {
        return vec![];
    }
    let spd = steps_per_day(&s.epoch_min[start..start + n.min(s.epoch_min.len() - start)]);
    let half = 720.0 / spd as f64;
    let cz: Vec<f64> = (0..n).map(|i| cos_zenith(s.epoch_min[start + i] as f64 + half, lat, lon)).collect();
    let cs: Vec<f64> = cz.iter().map(|&c| if c > 0.0 { 1098.0 * c * (-0.057 / c).exp() } else { 0.0 }).collect();
    let mut out = vec![("sun".to_string(), cz), ("clearsky".to_string(), cs.clone())];
    if let (Some(j), Some(w)) = (s.rad_col, raw) {
        let kt = (0..n).map(|i| if cs[i] > 20.0 { (w[i][j] / cs[i]).clamp(0.0, 1.5) } else { 0.0 }).collect();
        out.push(("kt".to_string(), kt));
    }
    out
}

/// The raw (unstandardized) weather features of `ctx + h` rows from `start`:
/// the historical forecast, the horizon from the ECMWF run of evaluation
/// window `shift` when there is one; interpolated as `smooth_weather`.
fn raw_weather(s: &Series, start: usize, ctx: usize, h: usize, shift: Option<usize>) -> Option<Vec<Vec<f64>>> {
    let w = s.weather.as_ref()?;
    let nwp = shift.and_then(|sh| s.nwp.get(&(sh, h)));
    let rows: Vec<Vec<f64>> = (0..ctx + h)
        .map(|i| match nwp {
            Some(f) if i >= ctx => f[i - ctx].clone(),
            _ => w[start + i].clone(),
        })
        .collect();
    Some(smooth_weather(s, start, rows))
}

/// The feature columns of the trained BART for `n` rows from `start`.
fn trained_data(s: &Series, start: usize, ctx: usize, h: usize, shift: Option<usize>, doy: bool) -> (HashMap<String, Column>, Vec<String>) {
    let n = ctx + h;
    let col = |f: &dyn Fn(usize) -> f64| Column::Number((0..n).map(|i| Some(f(i))).collect());
    let mut data: HashMap<String, Column> = HashMap::new();
    data.insert("minute".into(), col(&|i| s.minute[start + i]));
    data.insert("weekday".into(), col(&|i| f64::from(s.weekday[start + i])));
    data.insert("holiday".into(), col(&|i| s.holiday[start + i]));
    let mut names = vec!["minute".to_string(), "weekday".into(), "holiday".into()];
    if doy {
        data.insert("doy".into(), col(&|i| ((s.epoch_min[start + i] / 1440) as f64).rem_euclid(365.2425)));
        names.push("doy".into());
    }
    let raw = raw_weather(s, start, ctx, h, shift);
    if let Some(w) = &raw {
        for j in 0..w[0].len() {
            let name = format!("w{j}");
            data.insert(name.clone(), col(&|i| w[i][j]));
            names.push(name);
        }
    }
    for (name, v) in solar_columns(s, start, n, raw.as_ref()) {
        data.insert(name.clone(), col(&|i| v[i]));
        names.push(name);
    }
    (data, names)
}

/// Training mode: fit BART once on up to `TRAIN_ROWS` steps ending at `cutoff`
/// (before the context of the earliest window), from the first row with
/// real weather on.
const TRAIN_ROWS: usize = 35_040;
fn train_bart(s: &Series, cutoff: usize, doy: bool) -> Result<Option<Trained>, String> {
    let start = cutoff.saturating_sub(TRAIN_ROWS).max(s.wxstart);
    if cutoff < start + 2000 {
        return Ok(None);
    }
    let n = cutoff - start;
    let y = &s.y[start..cutoff];
    let mean = y.iter().sum::<f64>() / n as f64;
    let sd = (y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt().max(1e-9);
    let (mut data, names) = trained_data(s, start, n, 0, None, doy);
    data.insert("yt".into(), Column::Number(y.iter().map(|v| Some((v - mean) / sd)).collect()));
    let e = |e: formula::FormulaError| e.to_string();
    let f = formula::parse(&format!("yt ~ 1 + bart({}, trees = 100)", names.join(", "))).map_err(e)?;
    let options = Options {
        sampler: Some(credentia::Gibbs::default().draws(100).warmup(100).chains(1)),
        ..Options::default()
    };
    let fit = formula::fit(&f, &data, &options).map_err(e)?;
    Ok(Some(Trained { state: fit.state().map_err(e)?, mean, sd, doy, rows: n }))
}

/// The trained BART on a window, in the window's `z` units: the draws' mean
/// and sd of `y`, through the window's transform and standardization.
fn trained_part(s: &Series, t: &Trained, start: usize, ctx: usize, h: usize, shift: Option<usize>, scale: &Scale) -> Result<BartPart, credentia::Error> {
    let to_err = |e: formula::FormulaError| credentia::Error::Submodel { name: "bart".into(), reason: e.to_string() };
    let (data, _) = trained_data(s, start, ctx, h, shift, t.doy);
    let draws = t.state.predict(&data, 100, 1, false).map_err(to_err)?;
    let (mut mean, mut sd) = (Vec::with_capacity(ctx + h), Vec::with_capacity(ctx + h));
    for d in &draws.values {
        let m = d.iter().sum::<f64>() / d.len() as f64;
        let v = d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / d.len() as f64;
        let (f, sf) = (t.mean + t.sd * m, t.sd * v.sqrt());
        let (x, sx) = match scale.offset {
            Some(c) => ((f.max(0.0) + c).ln(), sf / (f.max(0.0) + c)),
            None => (f, sf),
        };
        mean.push((x - scale.mu) / scale.sd);
        sd.push(sx / scale.sd);
    }
    Ok(BartPart { mean, sd })
}

fn bart_cache() -> &'static Mutex<HashMap<String, Arc<BartPart>>> {
    static CACHE: std::sync::OnceLock<Mutex<HashMap<String, Arc<BartPart>>>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// BART's posterior mean and sd of `z` on the context and horizon rows.
struct BartPart {
    mean: Vec<f64>,
    sd: Vec<f64>,
}

fn bart_fit(
    s: &Series,
    start: usize,
    ctx: usize,
    h: usize,
    shift: Option<usize>,
    z: &[Option<f64>],
    doy: bool,
) -> Result<BartPart, credentia::Error> {
    let to_err = |e: formula::FormulaError| credentia::Error::Submodel { name: "bart".into(), reason: e.to_string() };
    let n = ctx + h;
    // The context rows observed, then every row again unobserved: the
    // predictions of those are BART's fit on the context and its forecast.
    let rows: Vec<usize> = (0..ctx).chain(0..n).collect();
    let num = |f: &dyn Fn(usize) -> f64| Column::Number(rows.iter().map(|&i| Some(f(i))).collect());
    let mut data: HashMap<String, Column> = HashMap::new();
    data.insert("minute".into(), num(&|i| s.minute[start + i]));
    data.insert("weekday".into(), num(&|i| f64::from(s.weekday[start + i])));
    data.insert("holiday".into(), num(&|i| s.holiday[start + i]));
    let mut names = vec!["minute".to_string(), "weekday".into(), "holiday".into()];
    let on = |v: &str| std::env::var(v).is_ok_and(|x| x == "1");
    // The day of the year, so the daily shape can shift with the season
    // (FETS_DOY: `1` always, `select` picked per series on validation).
    if doy {
        data.insert("doy".into(), num(&|i| ((s.epoch_min[start + i] / 1440) as f64).rem_euclid(365.2425)));
        names.push("doy".into());
    }
    // FETS_LAGWEEK=1: z one week earlier, from inside the context only (the
    // first week of the context takes the week after, for its fitted values);
    // a horizon of at most a week only reaches observed steps.
    let spd = steps_per_day(&s.epoch_min[start..start + ctx]);
    let week = 7 * spd;
    if on("FETS_LAGWEEK") && ctx >= 2 * week && h <= week {
        let lagged = |i: usize| -> f64 {
            let j = if i >= week { i - week } else { i + week };
            z[j].unwrap_or(0.0)
        };
        data.insert("lagweek".into(), num(&lagged));
        names.push("lagweek".into());
    }
    if let Some(w) = weather_rows(s, start, ctx, h, shift).map(|w| smooth_weather(s, start, w)) {
        for j in 0..w[0].len() {
            let name = format!("w{j}");
            data.insert(name.clone(), num(&|i| w[i][j]));
            names.push(name);
        }
    }
    let raw = raw_weather(s, start, ctx, h, shift);
    for (name, v) in solar_columns(s, start, n, raw.as_ref()) {
        data.insert(name.clone(), num(&|i| v[i]));
        names.push(name);
    }
    // Per GPS point: the context from the historical forecast, the horizon
    // from the ECMWF run of evaluation window `shift` when there is one.
    if let Some(wp) = &s.weather_pts {
        let run = shift.and_then(|sh| s.nwp_pts.get(&(sh, h)));
        let at = |i: usize| -> &Vec<f64> {
            match run {
                Some(f) if i >= ctx => &f[i - ctx],
                _ => &wp[start + i],
            }
        };
        for j in 0..wp[0].len() {
            let name = format!("p{j}");
            data.insert(name.clone(), num(&|i| at(i)[j]));
            names.push(name);
        }
    }
    data.insert(
        "z".into(),
        Column::Number(rows.iter().enumerate().map(|(k, &i)| if k < ctx { z[i] } else { None }).collect()),
    );
    // FETS_BARTLIN=1: the weather features also as linear terms beside the trees.
    let linear: String = if on("FETS_BARTLIN") {
        names.iter().filter(|n| n.starts_with('w') && n[1..].chars().all(|c| c.is_ascii_digit())).map(|n| format!(" + {n}")).collect()
    } else {
        String::new()
    };
    let f = formula::parse(&format!("z ~ 1{linear} + bart({}, trees = 50)", names.join(", "))).map_err(to_err)?;
    let options = Options {
        sampler: Some(credentia::Gibbs::default().draws(100).warmup(100).chains(1)),
        ..Options::default()
    };
    let fit = formula::fit(&f, &data, &options).map_err(to_err)?;
    let mut mean = vec![0.0; n];
    let mut sd = vec![0.0; n];
    for p in fit.predictions().map_err(to_err)? {
        mean[p.row - ctx] = p.mean;
        sd[p.row - ctx] = p.sd;
    }
    Ok(BartPart { mean, sd })
}

/// FETS_MODEL=rw: a fast random-walk level instead of slow level + AR(1)
/// (the ablation of the development split).
fn rw_level() -> bool {
    std::env::var("FETS_MODEL").is_ok_and(|m| m == "rw")
}

/// The standardized context `z`, its scale and the model of a window.
fn window_model(
    s: &Series,
    start: usize,
    ctx: usize,
    h: usize,
    transform: Transform,
    shift: Option<usize>,
    phi: f64,
    doy: bool,
    use_trained: bool,
    retrained: Option<&Trained>,
) -> Result<(Vec<Option<f64>>, Scale, StateSpace, Option<Arc<BartPart>>), credentia::Error> {
    let raw = &s.y[start..start + ctx];
    let raw_mean = raw.iter().sum::<f64>() / raw.len() as f64;
    let offset = (transform == Transform::Log).then_some(0.1 * raw_mean);
    let x: Vec<f64> = match offset {
        Some(c) => raw.iter().map(|v| (v + c).ln()).collect(),
        None => raw.to_vec(),
    };
    let n = x.len() as f64;
    let mu = x.iter().sum::<f64>() / n;
    let sd = (x.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / n).sqrt().max(1e-9);
    let mut z: Vec<Option<f64>> = x.iter().map(|v| Some((v - mu) / sd)).collect();
    let trained = retrained.or(s.trained.as_ref()).filter(|_| use_trained);
    let bart = if !bart_on() {
        None
    } else if let Some(t) = trained {
        let sc = Scale { mu, sd, offset };
        Some(Arc::new(trained_part(s, t, start, ctx, h, shift, &sc)?))
    } else if shift.is_none() {
        // Learning and validation windows refit the same BART for every
        // φ and spread candidate: keep each fit once.
        let key = format!("{}|{start}|{ctx}|{h}|{transform:?}|{doy}", s.id);
        let hit = bart_cache().lock().unwrap().get(&key).cloned();
        match hit {
            Some(b) => Some(b),
            None => {
                let b = Arc::new(bart_fit(s, start, ctx, h, shift, &z, doy)?);
                bart_cache().lock().unwrap().insert(key, b.clone());
                Some(b)
            }
        }
    } else {
        Some(Arc::new(bart_fit(s, start, ctx, h, shift, &z, doy)?))
    };
    if let Some(b) = &bart {
        for (zi, m) in z.iter_mut().zip(&b.mean) {
            *zi = zi.map(|v| v - m);
        }
    }

    let spd = steps_per_day(&s.epoch_min[start..start + ctx]);
    let week = 7 * spd;
    let rows: Vec<Vec<f64>> = (start..start + ctx + h).map(|t| calendar_row(s, t)).collect();

    let mut ss = if rw_level() { StateSpace::level() } else { StateSpace::level() + StateSpace::ar(&[phi]) };
    ss = ss
        + StateSpace::fourier(spd as f64, (spd / 2).min(10)).named("daily");
    if ctx >= 2 * week {
        ss = ss + StateSpace::fourier(week as f64, 4).named("weekly");
    }
    if bart.is_none() {
        ss = ss + StateSpace::regression(rows);
    }
    if let Some(w) = weather_rows(s, start, ctx, h, shift).filter(|_| bart.is_none()) {
        ss = ss + if weather_mode() == "varying" { StateSpace::regression_varying(w) } else { StateSpace::regression(w) }.named("weather");
    }
    let d = ss.dim();
    let ss = ss.with_prior(Col::zeros(d), Mat::<f64>::identity(d, d))?;
    Ok((z, Scale { mu, sd, offset }, ss, bart))
}

/// Variances learned on one window (1/E[τ] of the VMP posteriors).
#[derive(Clone, Debug)]
struct Learned {
    transform: Transform,
    variances: Vec<(String, f64)>,
    observation: f64,
    iterations: usize,
    converged: bool,
    /// Mean pinball loss of the validation forecasts.
    validation: f64,
    /// The calibration factor of the predictive standard deviations.
    kappa: f64,
    /// The AR(1) coefficient (FETS_PHI candidates, picked on validation).
    phi: f64,
    /// Time-of-day spread (FETS_HETERO: `1` always, `select` picked on validation).
    hetero: bool,
    /// The day of the year as a BART feature (FETS_DOY, as FETS_HETERO).
    doy: bool,
    /// Empirical error quantiles from the validation windows (FETS_EMPQ=1).
    qe: Option<[f64; 3]>,
    /// The trained BART instead of the window's own (FETS_TRAINMODE=1;
    /// FETS_BARTSRC=select picks per series on validation).
    trained: bool,
}

fn learn_variances(s: &Series, start: usize, ctx: usize, transform: Transform, use_trained: bool) -> Result<Learned, credentia::Error> {
    let (z, _, ss, _) = window_model(s, start, ctx, 0, transform, None, PHI, false, use_trained, None)?;
    // Gamma priors on the precisions, centred on typical variances of
    // standardized 15-min energy data; two pseudo-observations each. The
    // level is slow: short-term deviations go to the mean-reverting AR(1).
    let around = |var: f64| Gamma::shape_rate(2.0, 2.0 * var);
    let mut variances = Variances::new()
        .learn_observation(around(0.05)?)
        .learn("daily", around(1e-5)?);
    variances = if rw_level() {
        variances.learn("level", around(1e-3)?)
    } else {
        variances.learn("level", around(1e-6)?).learn("ar", around(1e-2)?)
    };
    if ss.sources().contains(&"weekly") {
        variances = variances.learn("weekly", around(1e-6)?);
    }
    if ss.sources().contains(&"weather") {
        variances = variances.learn("weather", around(1e-6)?);
    }
    let mut vmp = ss.vmp(&z, 0, &variances).iterations(150).tolerance(1e-4);
    if weather_mode() == "const" && ss.blocks().iter().any(|b| b.name() == "weather") {
        vmp = vmp.ard("weather", Gamma::shape_rate(1.0, 1.0)?);
    }
    let fit = vmp.run()?;
    Ok(Learned {
        transform,
        variances: ss.sources().iter().map(|n| (n.to_string(), 1.0 / fit.precision(n).unwrap().mean())).collect(),
        observation: 1.0 / fit.precision(OBSERVATION).unwrap().mean(),
        iterations: fit.free_energy().len(),
        converged: fit.converged(),
        validation: f64::NAN,
        kappa: 1.0,
        phi: PHI,
        hetero: false,
        doy: false,
        trained: use_trained,
        qe: None,
    })
}

/// Standardized predictive `z ~ N(mean, sd²)` per step and its scale.
struct Fit {
    mean: Vec<f64>,
    sd: Vec<f64>,
    scale: Scale,
    /// Empirical quantiles of the standardized errors for 0.1/0.5/0.9, in
    /// place of the normal ones (FETS_EMPQ=1).
    qe: Option<[f64; 3]>,
}

fn fit_window(
    s: &Series,
    start: usize,
    ctx: usize,
    h: usize,
    shift: Option<usize>,
    learned: &Learned,
    retrained: Option<&Trained>,
) -> Result<Fit, credentia::Error> {
    let (z, scale, ss, bart) = window_model(s, start, ctx, h, learned.transform, shift, learned.phi, learned.doy, learned.trained, retrained)?;
    let mut variances = Variances::new().observation(learned.observation);
    for (n, v) in &learned.variances {
        variances = variances.set(n, *v);
    }
    let kalman = ss.kalman(&z, h, &variances)?;
    let mut f = kalman.forecast(ctx);
    // FETS_HETERO=1: scale the spread by time of day, the rms of the
    // standardized one-step innovations per slot of the day over the
    // context (circularly smoothed over ±2 slots), clamped to [0.2, 3].
    let hetero = learned.hetero.then(|| {
        let spd = steps_per_day(&s.epoch_min[start..start + ctx]);
        let slot = |t: usize| ((s.minute[t] as usize) * spd / 1440).min(spd - 1);
        let (mut ss2, mut cnt) = (vec![0.0; spd], vec![0.0; spd]);
        for t in ctx.min(96)..ctx {
            if let (Some(zt), Some((m, v))) = (z[t], kalman.predictive(t)) {
                let e = (zt - m) / v.max(1e-12).sqrt();
                ss2[slot(start + t)] += e * e;
                cnt[slot(start + t)] += 1.0;
            }
        }
        let raw: Vec<f64> = (0..spd).map(|k| if cnt[k] > 0.0 { ss2[k] / cnt[k] } else { 1.0 }).collect();
        let mult: Vec<f64> = (0..spd)
            .map(|k| {
                let w: f64 = (0..5).map(|d| raw[(k + spd + d - 2) % spd]).sum::<f64>() / 5.0;
                w.sqrt().clamp(0.2, 3.0)
            })
            .collect();
        (0..h).map(|k| mult[slot(start + ctx + k)]).collect::<Vec<f64>>()
    });
    if let Some(m) = &hetero {
        for k in 0..h {
            f.variance[k] *= m[k] * m[k];
        }
    }
    if let Some(b) = &bart {
        for k in 0..h {
            f.mean[k] += b.mean[ctx + k];
            f.variance[k] += b.sd[ctx + k].powi(2);
        }
    }
    Ok(Fit {
        mean: f.mean,
        sd: f.variance.iter().map(|v| learned.kappa * v.max(0.0).sqrt()).collect(),
        scale,
        qe: learned.qe,
    })
}

/// The 0.1/0.5/0.9 quantiles and the point forecast of step `k`.
fn outputs(f: &Fit, k: usize, nonneg: bool) -> ([f64; 3], f64) {
    let clip = |v: f64| if nonneg { v.max(0.0) } else { v };
    let q: [f64; 3] = match f.qe {
        Some(e) => [0, 1, 2].map(|i| clip(f.scale.quantile_z(f.mean[k], f.sd[k], e[i]))),
        None => QUANTILES.map(|p| clip(f.scale.quantile(f.mean[k], f.sd[k], p))),
    };
    (q, clip(f.scale.mean(f.mean[k], f.sd[k])))
}

fn pinball(y: f64, q: &[f64; 3]) -> f64 {
    QUANTILES
        .iter()
        .zip(q)
        .map(|(&p, &qv)| if y >= qv { 2.0 * p * (y - qv) } else { 2.0 * (1.0 - p) * (qv - y) })
        .sum()
}

/// Learns every candidate transform on the window ending `VALIDATION * h`
/// steps before `end` and keeps the one whose `VALIDATION` forecasts of `h`
/// steps in that gap have the least pinball loss.
fn learn(s: &Series, end: usize, ctx_req: usize, h: usize, transforms: &[Transform]) -> Result<Learned, String> {
    let nval = validation();
    let learn_end = end - nval * h;
    let ctx = ctx_req.min(learn_end);
    let nonneg = s.y[learn_end - ctx..learn_end].iter().all(|&v| v >= 0.0);
    let mut best: Option<Learned> = None;
    let mut last_err = String::new();
    let has_trained = s.trained.is_some() && std::env::var("FETS_TRAINMODE").is_ok_and(|v| v == "1");
    let sources: Vec<bool> = if !has_trained {
        vec![false]
    } else if std::env::var("FETS_BARTSRC").is_ok_and(|v| v == "select") {
        vec![false, true]
    } else {
        vec![true]
    };
    let cands: Vec<(Transform, bool)> = transforms.iter().flat_map(|&t| sources.iter().map(move |&u| (t, u))).collect();
    for (tr, use_trained) in cands {
        if tr == Transform::Log && !(nonneg && s.y[learn_end - ctx..learn_end].iter().any(|&v| v > 0.0)) {
            continue;
        }
        let l = match learn_variances(s, learn_end - ctx, ctx, tr, use_trained) {
            Ok(l) => l,
            Err(e) => {
                last_err = e.to_string();
                continue;
            }
        };
        let phis: Vec<f64> = std::env::var("FETS_PHI")
            .map(|v| v.split(',').map(|x| x.trim().parse().unwrap()).collect())
            .unwrap_or_else(|_| vec![PHI]);
        let heteros: Vec<bool> = match std::env::var("FETS_HETERO").as_deref() {
            Ok("1") => vec![true],
            Ok("select") => vec![false, true],
            _ => vec![false],
        };
        let doys: Vec<bool> = match std::env::var("FETS_DOY").as_deref() {
            Ok("1") => vec![true],
            Ok("select") => vec![false, true],
            _ => vec![false],
        };
        let mut combos: Vec<(f64, bool, bool)> = Vec::new();
        for &p in &phis {
            for &hh in &heteros {
                for &d in &doys {
                    combos.push((p, hh, d));
                }
            }
        }
        for (phi, hetero, doy) in combos {
        let l = Learned { phi, hetero, doy, ..l.clone() };
        let mut fits = vec![];
        for k in 0..nval {
            let origin = learn_end + k * h;
            let c = ctx_req.min(origin);
            let f = fit_window(s, origin - c, c, h, None, &l, None).map_err(|e| e.to_string())?;
            let nn = s.y[origin - c..origin].iter().all(|&v| v >= 0.0);
            fits.push((origin, f, nn));
        }
        // FETS_CALIBRATE=1: also pick the width factor κ on the validation.
        let kappas: Vec<f64> = if std::env::var("FETS_CALIBRATE").is_ok_and(|c| c == "1") {
            (5..=15).map(|i| i as f64 / 10.0).collect()
        } else {
            vec![1.0]
        };
        for &kappa in &kappas {
            let mut loss = 0.0;
            for (origin, f, nn) in &fits {
                let fk = Fit { mean: f.mean.clone(), sd: f.sd.iter().map(|v| v * kappa).collect(), scale: f.scale, qe: None };
                for t in 0..h {
                    loss += pinball(s.y[origin + t], &outputs(&fk, t, *nn).0);
                }
            }
            let loss = loss / (nval * h) as f64;
            if best.as_ref().is_none_or(|b| loss < b.validation) {
                best = Some(Learned { validation: loss, kappa, ..l.clone() });
            }
        }
        }
    }
    // FETS_EMPQ=1: the standardized errors of the chosen model on its
    // validation windows give the quantiles used in place of the normal ones.
    if let (Some(b), true) = (best.as_mut(), std::env::var("FETS_EMPQ").is_ok_and(|v| v == "1")) {
        let mut errs: Vec<f64> = Vec::new();
        for k in 0..nval {
            let origin = learn_end + k * h;
            let c = ctx_req.min(origin);
            let f = fit_window(s, origin - c, c, h, None, b, None).map_err(|e| e.to_string())?;
            for t in 0..h {
                let y = s.y[origin + t];
                let x = match f.scale.offset { Some(cc) => (y.max(0.0) + cc).ln(), None => y };
                let z = (x - f.scale.mu) / f.scale.sd;
                if f.sd[t] > 1e-12 {
                    errs.push((z - f.mean[t]) / f.sd[t]);
                }
            }
        }
        if errs.len() >= 50 {
            errs.sort_by(f64::total_cmp);
            let q = |p: f64| errs[((p * (errs.len() - 1) as f64).round() as usize).min(errs.len() - 1)];
            b.qe = Some([q(0.1), q(0.5), q(0.9)]);
        }
    }
    best.ok_or(last_err)
}

fn parse_list(var: &str, default: &str) -> Vec<usize> {
    let v = std::env::var(var).unwrap_or_else(|_| default.to_string());
    if let Some((a, rest)) = v.split_once(':') {
        let (b, step) = rest.split_once(':').unwrap();
        let (a, b, step): (usize, usize, usize) = (a.parse().unwrap(), b.parse().unwrap(), step.parse().unwrap());
        (b..=a).rev().step_by(step).collect()
    } else {
        v.split(',').map(|x| x.trim().parse().unwrap()).collect()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let export = Path::new(&args[1]);
    let out_path = &args[2];
    let wanted: Vec<String> = args[3..].to_vec();
    let ctxs = parse_list("FETS_CTX", "672,2000,8000");
    let hs = parse_list("FETS_H", "96,192,288");
    // upstream: range(5500, 1000, -132)
    let shifts = parse_list("FETS_SHIFTS", "5500:1001:132");
    let transforms: Vec<Transform> = std::env::var("FETS_TRANSFORMS")
        .unwrap_or_else(|_| "none,log".into())
        .split(',')
        .map(|t| if t.trim() == "log" { Transform::Log } else { Transform::None })
        .collect();

    let mut series: Vec<Series> = fs::read_dir(export)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "csv") && !p.file_stem().unwrap().to_string_lossy().contains('.'))
        .filter(|p| wanted.is_empty() || wanted.iter().any(|w| p.file_stem().unwrap().to_string_lossy() == *w))
        .map(|p| read_series(&p))
        .collect();
    series.sort_by(|a, b| a.id.cmp(&b.id));

    // Training mode: one BART per series on the history that ends before the
    // context of the earliest validation window (so before every evaluated
    // context too). FETS_TRAINDOY=1 adds the day of the year.
    if std::env::var("FETS_TRAINMODE").is_ok_and(|v| v == "1") {
        let max_s = *parse_list("FETS_SHIFTS", "5500:1001:132").iter().max().unwrap();
        let max_h = *parse_list("FETS_H", "96,192,288").iter().max().unwrap();
        let max_c = *parse_list("FETS_CTX", "672,2000,8000").iter().max().unwrap();
        let doy = std::env::var("FETS_TRAINDOY").is_ok_and(|v| v == "1");
        let t0 = Instant::now();
        let trained: Vec<Result<Option<Trained>, String>> = series
            .par_iter()
            .map(|s| {
                let cutoff = s.y.len().saturating_sub(max_s + (validation() + 1) * max_h + max_c);
                train_bart(s, cutoff, doy)
            })
            .collect();
        for (s, t) in series.iter_mut().zip(trained) {
            match t {
                Ok(Some(t)) => {
                    eprintln!("trained {} on {} rows [{:.0}s]", s.id, t.rows, t0.elapsed().as_secs_f64());
                    s.trained = Some(t);
                }
                Ok(None) => eprintln!("trained {}: too little history, window BART", s.id),
                Err(e) => eprintln!("train failed {}: {e}", s.id),
            }
        }
    }

    // Phase 1: per (series, context), learn and validate before the
    // earliest evaluated horizon (largest shift, longest horizon).
    let first_shift = *shifts.iter().max().unwrap();
    let max_h = *hs.iter().max().unwrap();
    let mut groups: Vec<(usize, usize)> = (0..series.len()).flat_map(|si| ctxs.iter().map(move |&c| (si, c))).collect();
    groups.sort_by_key(|g| std::cmp::Reverse(g.1));
    let t0 = Instant::now();
    let learned: Vec<((usize, usize), Result<Learned, String>)> = groups
        .par_iter()
        .map(|&(si, c)| {
            let s = &series[si];
            let end = s.y.len() - first_shift - max_h;
            let r = learn(s, end, c, max_h, &transforms);
            match &r {
                Ok(l) => eprintln!(
                    "learned {} ctx={c}: {:?} trained={} qe={:?} kappa={} phi={} hetero={} doy={} val={:.4} obs={:.2e} {:?} it={} conv={} [{:.0}s]",
                    s.id, l.transform, l.trained, l.qe.map(|q| q.map(|v| (v * 100.0).round() / 100.0)), l.kappa, l.phi, l.hetero, l.doy, l.validation, l.observation, l.variances, l.iterations, l.converged,
                    t0.elapsed().as_secs_f64()
                ),
                Err(e) => eprintln!("learn failed {} ctx={c}: {e}", s.id),
            }
            ((si, c), r)
        })
        .collect();
    eprintln!("phase 1 done in {:.0}s", t0.elapsed().as_secs_f64());
    let learned_for = |si: usize, c: usize| learned.iter().find(|(k, _)| *k == (si, c)).map(|(_, r)| r).unwrap();

    // Phase 2: every evaluation window, Kalman at the learned variances.
    let mut jobs = vec![];
    for si in 0..series.len() {
        for &c in &ctxs {
            for &h in &hs {
                for &sh in &shifts {
                    jobs.push((si, c, h, sh));
                }
            }
        }
    }
    jobs.sort_by_key(|j| std::cmp::Reverse(j.1));
    eprintln!("{} series, {} windows", series.len(), jobs.len());

    let out = Mutex::new(fs::File::create(out_path).unwrap());
    writeln!(
        out.lock().unwrap(),
        "series,context_length,horizon,shift,step,y,mean,sd,q0.1,q0.5,q0.9,transform,kappa,weather,iterations,converged,seconds,error"
    )
    .unwrap();
    let done = AtomicUsize::new(0);
    // FETS_RETRAIN=1: per (series, shift), BART retrained on up to a year
    // ending at the shift's earliest forecast origin (len - shift - h_max),
    // so no horizon of that shift is in its training rows.
    let retrain = std::env::var("FETS_RETRAIN").is_ok_and(|v| v == "1") && std::env::var("FETS_TRAINMODE").is_ok_and(|v| v == "1");
    let mut groups: Vec<(usize, usize)> = jobs.iter().map(|j| (j.0, j.3)).collect();
    groups.sort_unstable();
    groups.dedup();
    let retrained_n = AtomicUsize::new(0);
    groups.par_iter().for_each(|&(gi, gshift)| {
    let gs = &series[gi];
    let re: Option<Trained> = if retrain && gs.trained.is_some() {
        match train_bart(gs, gs.y.len() - gshift - max_h, false) {
            Ok(t) => t,
            Err(e) => { eprintln!("retrain failed {} shift={gshift}: {e}", gs.id); None }
        }
    } else {
        None
    };
    if re.is_some() {
        retrained_n.fetch_add(1, Ordering::Relaxed);
    }
    jobs.iter().filter(|j| j.0 == gi && j.3 == gshift).for_each(|&(si, ctx_req, h, shift)| {
        let s = &series[si];
        let len = s.y.len() - shift;
        // upstream: shrink the context if the series is too short
        let ctx = ctx_req.min(len - h);
        let start = len - h - ctx;
        let nonneg = s.y[start..start + ctx].iter().all(|&v| v >= 0.0);
        let weather_src = match (&s.weather, s.nwp.contains_key(&(shift, h)), weather_mode().as_str()) {
            (None, _, _) | (_, _, "off") => "none",
            (Some(_), true, _) => "nwp",
            (Some(_), false, _) => if s.nwp.is_empty() { "own" } else { "hist_fc" },
        };
        let t = Instant::now();
        let res = match learned_for(si, ctx_req) {
            Ok(l) => fit_window(s, start, ctx, h, Some(shift), l, re.as_ref()).map(|f| (f, l)).map_err(|e| e.to_string()),
            Err(e) => Err(e.clone()),
        };
        let secs = t.elapsed().as_secs_f64();
        let mut buf = String::new();
        match res {
            Ok((f, l)) => {
                for k in 0..h {
                    let (q, point) = outputs(&f, k, nonneg);
                    buf += &format!(
                        "{},{},{},{},{},{},{},{},{},{},{},{:?},{},{},{},{},{:.3},\n",
                        s.id, ctx_req, h, shift, k, s.y[start + ctx + k], point, f.sd[k], q[0], q[1], q[2],
                        l.transform, l.kappa, weather_src, l.iterations, l.converged, secs
                    );
                }
            }
            Err(e) => {
                buf += &format!("{},{},{},{},,,,,,,,,,,,,{:.3},{}\n", s.id, ctx_req, h, shift, secs, e.replace(',', ";"));
            }
        }
        out.lock().unwrap().write_all(buf.as_bytes()).unwrap();
        let k = done.fetch_add(1, Ordering::Relaxed) + 1;
        if k % 500 == 0 || k == jobs.len() {
            eprintln!("{k}/{} windows, {:.0}s, {} retrained", jobs.len(), t0.elapsed().as_secs_f64(), retrained_n.load(Ordering::Relaxed));
        }
    });
    });
}
