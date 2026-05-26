#!/usr/bin/env bash
# Install Cosmos dependencies and accept the NVIDIA Open Model License.
# Run from the world_model directory after setup.sh has succeeded.
set -euo pipefail

cd "$(dirname "$0")"
source .venv/bin/activate

# diffusers >= 0.34 is required for Cosmos2VideoToWorldPipeline.
# cosmos_guardrail is the safety filter that ships separately from diffusers.
pip install -U "diffusers>=0.34" transformers accelerate imageio imageio-ffmpeg cosmos_guardrail

echo
echo "Next step: accept the NVIDIA Open Model License on the model page:"
echo "  https://huggingface.co/nvidia/Cosmos-Predict2-14B-Video2World"
echo "Then make sure you're logged in via 'hf auth login' (you should already be)."
echo
echo "After that, in a fresh terminal run: ./run_cosmos_server.sh"
echo "The first launch downloads ~10 GB of weights and takes a few minutes."
