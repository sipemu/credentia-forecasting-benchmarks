#!/usr/bin/env bash
# Model selection on the development split: windows whose horizons end before
# the FETS evaluation block (shift > 5500 + 288). No evaluation data is used.
set -e
cd "$(dirname "$0")/.."
DEV=(DE_Power_Load_DE Netze_BW_LV_Feeder_37_Active_Power Mobilitaet_Public_Charging_Station_Total_Power_50_Agg HEAPO_Household_Zurich_Area_Heatpump_818882 DE_Power_Solar Household_Lower_Saxony_NO_PV_SFH10_P_TOT Industrial_VEA_2_Agg_Profiles_2_random_loads UK_Residential_Charging_Station_Total_Power_50_Agg)
export FETS_SHIFTS=8100,7400,6700,6000 FETS_H=96,192,288
for v in "rw none" "ar none" "rw none,log" "ar none,log"; do
  set -- $v
  name="devsplit_${1}_${2/,/+}"
  FETS_MODEL=$1 FETS_TRANSFORMS=$2 fets-credentia/target/release/fets-credentia export forecasts/$name.csv "${DEV[@]}" 2> forecasts/$name.log
  echo "done $name"
done
