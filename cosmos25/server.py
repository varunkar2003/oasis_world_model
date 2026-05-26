"""torchrun-launched FastAPI server wrapping cosmos-predict2.5 Inference.

Launched by entrypoint.sh:
    torchrun --nproc_per_node=2 server.py --port 8770

Rank 0 owns the HTTP socket; ranks 1..N-1 block on a broadcast for work,
then call generate() in lockstep with rank 0 so context-parallelism works.

POST /render  {"character": "...", "world": "..."}  -> MP4 bytes
GET /health   -> {"ok": true}
"""
from __future__ import annotations

import argparse
import io
import os
import tempfile
import time
from pathlib import Path

import requests
import torch
import torch.distributed as dist
from PIL import Image

from cosmos_predict2.config import SetupArguments, InferenceArguments
from cosmos_predict2.inference import Inference


OUTPUT_DIR = Path("/tmp/cosmos_out")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SEED_DIR = Path("/tmp/cosmos_seeds")
SEED_DIR.mkdir(parents=True, exist_ok=True)

# Host's seed_server runs on the host network; we use --network host on the
# container so 127.0.0.1 inside the container = the host's localhost.
SEED_URL = os.environ.get("SEED_URL", "http://127.0.0.1:8765/seed")


def setup_distributed():
    """Initialize torch.distributed if launched under torchrun."""
    if not dist.is_available():
        return 0, 1
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        return rank, world
    return 0, 1


def build_inference() -> Inference:
    """Construct the Cosmos Inference object on this rank."""
    world = dist.get_world_size() if dist.is_initialized() else 1
    setup = SetupArguments(
        output_dir=OUTPUT_DIR,
        model="14B/post-trained",
        context_parallel_size=world,
        offload_guardrail_models=True,
        offload_text_encoder=True,
    )
    return Inference(setup)


def fetch_seed_image(character: str, world: str, seed: int | None) -> Path:
    """Call host's seed_server (SDXL) for a photorealistic seed image."""
    print(f"[server] fetching seed image from {SEED_URL}")
    resp = requests.post(
        SEED_URL,
        json={"character": character, "world": world, "seed": seed, "style": "photoreal"},
        timeout=180,
    )
    resp.raise_for_status()
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    path = SEED_DIR / f"seed_{int(time.time()*1000)}.png"
    img.save(path)
    print(f"[server] saved seed -> {path}")
    return path


def build_cosmos_prompt(character: str, world: str) -> str:
    character = character.strip() or "person"
    world = world.strip() or "outdoor scene"
    return (
        f"A continuous first-person POV video of a {character} walking through {world}. "
        f"The scene evolves naturally over five seconds with subtle camera motion. "
        f"Cinematic photorealistic footage, natural lighting, smooth motion."
    )


def render_once(inf: Inference, prompt: str, input_path: str, seed: int) -> Path:
    sample = InferenceArguments(
        name=f"req_{int(time.time()*1000)}",
        prompt=prompt,
        input_path=input_path,
        seed=seed,
    )
    paths = inf.generate([sample], output_dir=OUTPUT_DIR)
    return Path(paths[0])


def serve_rank0(inf: Inference, port: int):
    """Rank 0: own the HTTP socket. Broadcast each request to peer ranks."""
    from fastapi import FastAPI
    from fastapi.responses import Response
    from pydantic import BaseModel
    import uvicorn

    class RenderRequest(BaseModel):
        character: str
        world: str
        seed: int | None = None

    app = FastAPI()

    @app.get("/health")
    def health():
        return {"ok": True, "world_size": dist.get_world_size() if dist.is_initialized() else 1}

    @app.post("/render")
    def render(req: RenderRequest):
        seed_path = fetch_seed_image(req.character, req.world, req.seed)
        prompt = build_cosmos_prompt(req.character, req.world)
        seed_int = req.seed if req.seed is not None else int(time.time()) & 0xFFFF
        print(f"[server] rank0 render: {prompt[:120]}...")

        # Broadcast work to peer ranks so they enter generate() in lockstep.
        if dist.is_initialized() and dist.get_world_size() > 1:
            payload = [prompt, str(seed_path), seed_int]
            dist.broadcast_object_list(payload, src=0)

        t0 = time.perf_counter()
        out_path = render_once(inf, prompt, str(seed_path), seed_int)
        dt = time.perf_counter() - t0
        print(f"[server] rank0 done in {dt:.1f}s -> {out_path}")
        return Response(content=out_path.read_bytes(), media_type="video/mp4")

    print(f"[server] rank0 listening on 0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


def serve_peer(inf: Inference, rank: int):
    """Other ranks: block on broadcast, then enter generate() with the same args."""
    print(f"[server] rank{rank} waiting for broadcasts")
    while True:
        payload = [None, None, None]
        dist.broadcast_object_list(payload, src=0)
        prompt, input_path, seed_int = payload
        if prompt is None:
            break
        print(f"[server] rank{rank} generating...")
        render_once(inf, prompt, input_path, int(seed_int))
        print(f"[server] rank{rank} done")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()

    rank, world = setup_distributed()
    print(f"[server] rank={rank} world={world}")
    inf = build_inference()
    if rank == 0:
        serve_rank0(inf, args.port)
    else:
        serve_peer(inf, rank)


if __name__ == "__main__":
    main()
