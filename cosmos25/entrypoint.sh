#!/usr/bin/env bash
# torchrun-launched FastAPI server for cosmos-predict2.5.
# All ranks construct Inference; rank 0 serves HTTP, others block on broadcast.
set -euo pipefail

NPROC="${NPROC:-2}"
PORT="${PORT:-8770}"

exec torchrun \
    --nproc_per_node="${NPROC}" \
    --master_port=29500 \
    /workspace/server.py \
    --port "${PORT}"
