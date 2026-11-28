#!/usr/bin/env bash
# Round 2 of model selection on the development split (horizons end before
# the FETS evaluation block; horizon weather = historical forecast, since
# ECMWF runs exist only for the evaluation windows). No evaluation data used.
set -e
cd "$(dirname "$0")/.."
DEV=(DE_Power_Load_DE Netze_BW_LV_Feeder_37_Active_Power Mobilitaet_Public_Charging_Station_Total_Power_50_Agg
     HEAPO_Household_Zurich_Area_Heatpump_818882 DE_Power_Solar Household_Lower_Saxony_NO_PV_SFH10_P_TOT
     Industrial_VEA_2_Agg_Profiles_2_random_loads UK_Residential_Charging_Station_Total_Power_50_Agg
     DE_Power_Wind_Onshore Energy_Forecasting_Competition_Windpark_Wind_MWh_credit
     PV_Hong_Kong_generation_kwh_UG_Hall4 ENTSO_E_Germany_Fossil_Gas)
export FETS_SHIFTS=8100,7400,6700,6000 FETS_H=96,192,288 FETS_MODEL=ar FETS_TRANSFORMS=none,log RAYON_NUM_THREADS=8
run() { name=$1; shift; env "$@" fets-credentia/target/release/fets-credentia export forecasts/dev2_$name.csv "${DEV[@]}" 2> forecasts/dev2_$name.log; echo "done $name"; }
run A_noweather      FETS_WEATHER=off
run B_const          FETS_WEATHER=const
run C_varying        FETS_WEATHER=varying
run D_const_calib    FETS_WEATHER=const FETS_CALIBRATE=1
run E_bart_calib     FETS_WEATHER=const FETS_BART=1 FETS_CALIBRATE=1
