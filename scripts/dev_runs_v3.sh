#!/usr/bin/env bash
# Round 3 on the development split: improvements on top of the frozen v2
# (E_bart_calib of round 2, reused as the baseline). No evaluation data used.
set -e
cd "$(dirname "$0")/.."
DEV=(DE_Power_Load_DE Netze_BW_LV_Feeder_37_Active_Power Mobilitaet_Public_Charging_Station_Total_Power_50_Agg
     HEAPO_Household_Zurich_Area_Heatpump_818882 DE_Power_Solar Household_Lower_Saxony_NO_PV_SFH10_P_TOT
     Industrial_VEA_2_Agg_Profiles_2_random_loads UK_Residential_Charging_Station_Total_Power_50_Agg
     DE_Power_Wind_Onshore Energy_Forecasting_Competition_Windpark_Wind_MWh_credit
     PV_Hong_Kong_generation_kwh_UG_Hall4 ENTSO_E_Germany_Fossil_Gas)
export FETS_SHIFTS=8100,7400,6700,6000 FETS_H=96,192,288 FETS_MODEL=ar FETS_TRANSFORMS=none,log RAYON_NUM_THREADS=8
export FETS_WEATHER=const FETS_BART=1 FETS_CALIBRATE=1
run() { name=$1; shift; env "$@" fets-credentia/target/release/fets-credentia export forecasts/dev3_$name.csv "${DEV[@]}" 2> forecasts/dev3_$name.log; echo "done $name"; }
run F_points  FETS_WX=points
run G_phi     FETS_PHI=0.9,0.95,0.98,0.995
run H_hetero  FETS_HETERO=1
# combination: phi + time-of-day spread, each picked per series on validation
# (run alone: scripts/dev_runs_v3.sh I)
