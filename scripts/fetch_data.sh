#!/usr/bin/env bash
# Fetch the challenge data the pipeline needs into ./data/ (gitignored, GB-scale).
#
# The organizers host the raw data on an anonymous FTP server (see
# https://sprint.mosqlimate.org/data/). This script downloads only the files the
# shipped stacks actually read, and gunzips them to the plain-.csv names the code
# expects. Re-runnable: it skips any file already present.
#
#   bash scripts/fetch_data.sh          # minimal set for the shipped stacks
#   bash scripts/fetch_data.sh --all    # every organizer file (adds ~330 MB you don't need)
#
# NOTE: two small inputs used by the dengue_state stack's `adaptive_latent` member are
# NOT on the organizer FTP — they are our own reconstructions and must already be in
# data/ (St.csv, relR0_brazil_states_weekly.csv). See README §5 / the rules note.

set -euo pipefail

FTP="ftp://anonymous:anonymous@info.dengue.mat.br/data_imdc_2026"
DATA_DIR="$(cd "$(dirname "$0")/.." && pwd)/data"
mkdir -p "$DATA_DIR"

# files the shipped stacks read (disease panels + population + climate covariate)
MINIMAL=(dengue.csv.gz chikungunya.csv.gz datasus_population_2001_2025.csv.gz climate.csv.gz)
# everything else the organizers publish (only if you experiment beyond the shipped stacks)
EXTRA=(access_afya_dengue_2021_2026.csv.gz environ_vars.csv.gz forecasting_climate.csv.gz \
       ocean_climate_oscillations.csv.gz map_regional_health.csv \
       shape_macroregional_health.gpkg shape_muni.gpkg shape_regional_health.gpkg)

FILES=("${MINIMAL[@]}")
[[ "${1:-}" == "--all" ]] && FILES=("${MINIMAL[@]}" "${EXTRA[@]}")

for f in "${FILES[@]}"; do
  plain="${f%.gz}"
  if [[ -f "$DATA_DIR/$plain" ]]; then
    echo "  have  $plain — skip"
    continue
  fi
  echo "  fetch $f"
  curl -fSL --connect-timeout 20 "$FTP/$f" -o "$DATA_DIR/$f"
  if [[ "$f" == *.gz ]]; then
    gunzip -f "$DATA_DIR/$f"          # -> $DATA_DIR/$plain
  fi
done

echo "Done. data/ now holds: ${FILES[*]//.gz/}"
echo "Reminder: St.csv and relR0_brazil_states_weekly.csv (dengue_state / adaptive_latent) are not on the FTP."
