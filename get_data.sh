#!/usr/bin/env bash
# Downloads the two open datasets into ./data (about 60 MB in total).
set -e
mkdir -p data && cd data

# 1. Building load + weather: The Building Data Genome Project (hourly meter data, ~500 buildings)
git clone --depth 1 --filter=blob:none --sparse https://github.com/buds-lab/the-building-data-genome-project.git building-data-genome
cd building-data-genome
git sparse-checkout set --no-cone /data/processed/temp_open_utc_complete.csv /data/external/weather/weather6.csv
cd ..

# 2. Day-ahead prices: epftoolbox benchmark (real hourly Belgian EPEX day-ahead prices 2015-2016)
git clone --depth 1 --filter=blob:none --sparse https://github.com/jeslago/epftoolbox.git epftoolbox
cd epftoolbox
git sparse-checkout set --no-cone /forecasts/Forecasts_BE_DNN_LEAR_ensembles.csv
cd ..

echo "Done. Run: python3 battery_real_data.py data/building-data-genome data/epftoolbox/forecasts/Forecasts_BE_DNN_LEAR_ensembles.csv"
