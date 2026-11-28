#!/usr/bin/env bash
# Round 6 on the development split, all 12 dev series: linear weather terms
# beside BART (L), and L with the day of the year picked per series on
# validation (LD). Baseline dev6_A_v4 = v4 on the dev windows. No
# evaluation data used.
set -e
cd "$(dirname "$0")/.."
DEV=(DE_Power_Load_DE Netze_BW_LV_Feeder_37_Active_Power Mobilitaet_Public_Charging_Station_Total_Power_50_Agg
     HEAPO_Household_Zurich_Area_Heatpump_818882 DE_Power_Solar Household_Lower_Saxony_NO_PV_SFH10_P_TOT
     Industrial_VEA_2_Agg_Profiles_2_random_loads UK_Residential_Charging_Station_Total_Power_50_Agg
     DE_Power_Wind_Onshore Energy_Forecasting_Competition_Windpark_Wind_MWh_credit
     PV_Hong_Kong_generation_kwh_UG_Hall4 ENTSO_E_Germany_Fossil_Gas)
export FETS_SHIFTS=8100,7400,6700,6000 FETS_H=96,192,288 FETS_MODEL=ar FETS_TRANSFORMS=none,log RAYON_NUM_THREADS=8
export FETS_WEATHER=const FETS_BART=1 FETS_CALIBRATE=1 FETS_PHI=0.9,0.95,0.98,0.995 FETS_HETERO=select FETS_WXINTERP=1
run() { name=$1; shift; env "$@" fets-credentia/target/release/fets-credentia export forecasts/dev6_$name.csv "${DEV[@]}" 2> forecasts/dev6_$name.log; echo "done $name"; }
run L_linear      FETS_BARTLIN=1
run LD_linear_doy FETS_BARTLIN=1 FETS_DOY=select
