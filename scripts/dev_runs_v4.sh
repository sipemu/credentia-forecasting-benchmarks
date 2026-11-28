#!/usr/bin/env bash
# Round 4 on the development split: hourly GPS weather interpolated to the
# 15-min grid (J), plus the weather one hour ahead (K), on top of v3
# (dev3_I). Only the dev series with Open-Meteo weather change.
set -e
cd "$(dirname "$0")/.."
DEV=(DE_Power_Load_DE Netze_BW_LV_Feeder_37_Active_Power DE_Power_Solar DE_Power_Wind_Onshore ENTSO_E_Germany_Fossil_Gas)
export FETS_SHIFTS=8100,7400,6700,6000 FETS_H=96,192,288 FETS_MODEL=ar FETS_TRANSFORMS=none,log RAYON_NUM_THREADS=8
export FETS_WEATHER=const FETS_BART=1 FETS_CALIBRATE=1 FETS_PHI=0.9,0.95,0.98,0.995 FETS_HETERO=select
run() { name=$1; shift; env "$@" fets-credentia/target/release/fets-credentia export forecasts/dev4_$name.csv "${DEV[@]}" 2> forecasts/dev4_$name.log; echo "done $name"; }
run J_interp      FETS_WXINTERP=1
run K_interp_lead FETS_WXINTERP=1 FETS_WXLEAD=1
