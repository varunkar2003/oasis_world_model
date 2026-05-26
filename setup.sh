#!/usr/bin/env bash
# One-time setup on the Linux GPU box. Run from the project root.
set -euo pipefail

# 1. Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel

# 2. PyTorch + torchvision pinned to a CUDA build your driver supports.
#    Driver reports CUDA 12.7 in nvidia-smi → cu124 wheels work (forward compatible).
#    DO NOT install torch and torchvision separately or pip will pull a newer torch
#    built against CUDA 12.8 and you'll get "driver too old" at runtime.
pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision

# 3. Everything else (torch is already installed and won't be overwritten).
pip install -r requirements.txt

# 4. Hugging Face: log in once so Flux weights download (Flux requires accepting the license).
#    Get a token at https://huggingface.co/settings/tokens and run:
#       huggingface-cli login
echo
echo "Next step: run 'huggingface-cli login' if you haven't accepted the Flux license."
echo "Then in one terminal: ./run_seed_server.sh"
echo "And in another:       ./run_game.sh"
