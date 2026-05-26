#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=1 python seed_server.py
