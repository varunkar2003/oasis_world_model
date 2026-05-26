#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
# game_web only serves the UI + proxies /render to cosmos_server.
# Oasis backend is lazy-loaded only if you click the Play button.
CUDA_VISIBLE_DEVICES=1 python game_web.py
