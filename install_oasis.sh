#!/usr/bin/env bash
# Clone the open-oasis repo next to world_model and download the 500M weights.
# Assumes you're already in the world_model directory and have run setup.sh.
set -euo pipefail

cd "$(dirname "$0")"

# 1. Clone the repo as a sibling of this project: ../open-oasis
if [[ ! -d "../open-oasis" ]]; then
    git clone https://github.com/etched-ai/open-oasis ../open-oasis
else
    echo "open-oasis already cloned at ../open-oasis"
fi

# 2. Install extras the open-oasis code needs (also in requirements.txt).
source .venv/bin/activate
pip install einops timm av safetensors

# 3. Download the weights into the open-oasis dir.
hf download Etched/oasis-500m oasis500m.safetensors --local-dir ../open-oasis
hf download Etched/oasis-500m vit-l-20.safetensors  --local-dir ../open-oasis

echo
echo "Done. Now flip CONFIG.oasis_use_mock = False in config.py and restart game_web.py."
