#!/usr/bin/env bash
# Launch the cosmos-predict2.5 server container.
#
# Pins to physical GPUs 2 and 3 via --gpus "device=2,3". --network host so the
# container reaches the seed_server on the host at 127.0.0.1:8765. The HF cache
# is bind-mounted so model weights persist across restarts.
set -euo pipefail
cd "$(dirname "$0")"

NAME="cosmos25-server"
IMAGE="cosmos25-server:latest"

# Stop any prior instance.
docker rm -f "$NAME" 2>/dev/null || true

# HF cache for weight persistence.
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE"

# Read the HF token from the host's login so the container can download gated weights.
HF_TOKEN=""
if [[ -f "$HF_CACHE/token" ]]; then
    HF_TOKEN="$(cat "$HF_CACHE/token")"
fi

docker run --rm -d \
    --name "$NAME" \
    --gpus '"device=2,3"' \
    --network host \
    --ipc=host \
    --shm-size=16g \
    -e NPROC=2 \
    -e PORT=8770 \
    -e HF_HOME=/root/.cache/huggingface \
    -e HF_TOKEN="$HF_TOKEN" \
    -e SEED_URL=http://127.0.0.1:8765/seed \
    -v "$HF_CACHE":/root/.cache/huggingface \
    "$IMAGE"

echo "Container started: $NAME"
echo "Tail logs with:    docker logs -f $NAME"
echo "Stop with:         docker stop $NAME"
echo
echo "Wait for '[server] rank0 listening on 0.0.0.0:8770' before clicking Render."
docker logs -f "$NAME"
