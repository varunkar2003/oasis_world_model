#!/usr/bin/env bash
# One-shot installer for the native cosmos-predict2.5 path (Docker route).
#
# Prereqs on the host:
#   - Docker installed (check: `docker --version`)
#   - You are in the `docker` group, or willing to use sudo
#   - nvidia-container-toolkit installed and configured for Docker
#       check: `docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi`
#   - HF login already done on the host (hf auth login) so we can pass the token
#
# What this script does:
#   1. Clones nvidia-cosmos/cosmos-predict2.5 into ../cosmos-predict2.5
#   2. Builds their base Docker image (takes 15-30 min, downloads CUDA + deps)
#   3. Builds our derived image (cosmos25-server) with our FastAPI server on top
#
# Total disk: ~60 GB for Docker layers + weights cache.
set -euo pipefail
cd "$(dirname "$0")"

REPO_DIR="../cosmos-predict2.5"
BASE_TAG="cosmos-predict2.5:latest"
SERVER_TAG="cosmos25-server:latest"

# --- 1. Clone repo ---
if [[ ! -d "$REPO_DIR" ]]; then
    echo "[install] cloning cosmos-predict2.5..."
    git clone https://github.com/nvidia-cosmos/cosmos-predict2.5 "$REPO_DIR"
else
    echo "[install] $REPO_DIR exists, skipping clone"
fi

# --- 2. Build base image (their Dockerfile) ---
if ! docker image inspect "$BASE_TAG" >/dev/null 2>&1; then
    echo "[install] building base image $BASE_TAG (15-30 min)..."
    docker build -t "$BASE_TAG" -f "$REPO_DIR/Dockerfile" "$REPO_DIR"
else
    echo "[install] base image $BASE_TAG already built"
fi

# --- 3. Build our derived image with the FastAPI server ---
echo "[install] building $SERVER_TAG ..."
docker build \
    --build-arg BASE_IMAGE="$BASE_TAG" \
    -t "$SERVER_TAG" \
    -f cosmos25/Dockerfile \
    cosmos25/

echo
echo "Done. Next:"
echo "  1. Accept the 2.5 license at https://huggingface.co/nvidia/Cosmos-Predict2.5-14B"
echo "  2. Make sure seed_server.py is running on the host (./run_seed_server.sh)"
echo "  3. Start the new cosmos service: ./run_cosmos25.sh"
echo "     First launch will download ~30 GB of 2.5 weights into ~/.cache/huggingface"
