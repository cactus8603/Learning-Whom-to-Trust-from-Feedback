#!/bin/bash
# Download and prepare the data that is not in the repository: the Oxford-IIIT Pet images (letterboxed to 224 and
# 448 px) and the Psych-101 changing-bandit episodes. The episode files under data/ are committed; their generators
# are in vtrust/episodes/.
# Usage (from anywhere): bash vtrust/jobs/setup_data.sh   [PY=/path/to/python]
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
echo "[1/2] Oxford-IIIT Pet images"
$PY -m vtrust.episodes.prepare_pet_data --cache .cache/datasets/oxford-iiit-pet --output data/natural_images_v1
echo "[2/2] Psych-101 changing-bandit episodes"
$PY -I vtrust/psych101/fetch_xiong.py
$PY -I vtrust/psych101/build_xiong.py > /dev/null
echo "Data ready."
