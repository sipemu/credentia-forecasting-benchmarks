#!/usr/bin/env bash
# Round 5 on the development split, the 3 series furthest behind Chronos-2
# under v4: linear weather terms beside BART (L), the target one week earlier
# (W), the day of the year (D), and all three. No evaluation data used.
set -e
cd "$(dirname "$0")/.."
DEV=(PV_Hong_Kong_generation_kwh_UG_Hall4 FR_Power_Load Energy_Forecasting_Competition_PV_Cluster_Solar_MWh_credit)
export FETS_SHIFTS=8100,7400,6700,6000 FETS_H=96,192,288 FETS_MODEL=ar FETS_TRANSFORMS=none,log RAYON_NUM_THREADS=8
export FETS_WEATHER=const FETS_BART=1 FETS_CALIBRATE=1 FETS_PHI=0.9,0.95,0.98,0.995 FETS_HETERO=select FETS_WXINTERP=1
run() { name=$1; shift; env "$@" fets-credentia/target/release/fets-credentia export forecasts/dev5_$name.csv "${DEV[@]}" 2> forecasts/dev5_$name.log; echo "done $name"; }
run A_v4
run L_linear  FETS_BARTLIN=1
run W_lagweek FETS_LAGWEEK=1
run D_doy     FETS_DOY=1
run LWD_all   FETS_BARTLIN=1 FETS_LAGWEEK=1 FETS_DOY=1
