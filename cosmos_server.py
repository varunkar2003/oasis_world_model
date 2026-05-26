"""Cosmos-Predict2-2B-Video2World HTTP service.

Generates ~5-second photorealistic video clips from (character, world) prompts.
Pin to GPU 1 on the Linux box (it has ~40 GB free):

    CUDA_VISIBLE_DEVICES=1 python cosmos_server.py

POST /render  {"character": "...", "world": "..."}  -> MP4 bytes
"""
from __future__ import annotations

import io
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import requests
import torch
from diffusers import Cosmos2VideoToWorldPipeline
from diffusers.utils import export_to_video, load_image
from fastapi import FastAPI
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel

from config import CONFIG
from prompts import build_cosmos_prompt


pipe = None


class RenderRequest(BaseModel):
    character: str
    world: str
    seed: int | None = None


def fetch_photoreal_seed(character: str, world: str, seed: int | None) -> Image.Image:
    url = f"http://{CONFIG.seed_server_host}:{CONFIG.seed_server_port}/seed"
    resp = requests.post(
        url,
        json={"character": character, "world": world, "seed": seed, "style": "photoreal"},
        timeout=180,
    )
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGB")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipe
    print(f"[cosmos] loading {CONFIG.cosmos_model_id}")
    n_gpus = torch.cuda.device_count()
    print(f"[cosmos] visible GPUs: {n_gpus}")

    # safety_checker=None skips the cosmos_guardrail dependency.
    # If you want NVIDIA's safety filter back, pip install cosmos_guardrail
    # and remove the kwarg.
    common_kwargs = dict(
        torch_dtype=torch.bfloat16,
        safety_checker=None,
    )
    if n_gpus >= 2:
        # Bias weights onto cuda:0 so cuda:1 keeps headroom for VAE decode
        # activations (the OOM source). Numbers tuned for 2× 48 GB minus
        # ~10 GB of other processes per card.
        max_memory = {0: "36GiB", 1: "26GiB"}
        print(f"[cosmos] device_map='balanced' max_memory={max_memory}")
        pipe = Cosmos2VideoToWorldPipeline.from_pretrained(
            CONFIG.cosmos_model_id,
            device_map="balanced",
            max_memory=max_memory,
            **common_kwargs,
        )
    else:
        print("[cosmos] single GPU mode (use 2B variant or CPU offload for 14B)")
        pipe = Cosmos2VideoToWorldPipeline.from_pretrained(
            CONFIG.cosmos_model_id,
            **common_kwargs,
        )
        try:
            pipe.to("cuda")
        except torch.cuda.OutOfMemoryError:
            print("[cosmos] OOM on single GPU — enabling model CPU offload")
            pipe.enable_model_cpu_offload()

    # Show where each component actually landed.
    if hasattr(pipe, "hf_device_map") and pipe.hf_device_map:
        print("[cosmos] device map:")
        for name, dev in pipe.hf_device_map.items():
            print(f"  {name:30s} -> {dev}")
    else:
        for name in ("transformer", "vae", "text_encoder"):
            comp = getattr(pipe, name, None)
            if comp is not None and hasattr(comp, "device"):
                print(f"  {name:30s} -> {comp.device}")

    # Memory savers — drop ~5-10 GB during VAE decode at negligible speed cost.
    if hasattr(pipe, "vae") and pipe.vae is not None:
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
            print("[cosmos] vae slicing on")
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
            print("[cosmos] vae tiling on")

    print(f"[cosmos] ready on {CONFIG.cosmos_server_host}:{CONFIG.cosmos_server_port}")
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"ok": pipe is not None}


@app.post("/render")
def render(req: RenderRequest):
    assert pipe is not None
    print(f"[cosmos] render character={req.character!r}  world={req.world!r}")

    seed_image = fetch_photoreal_seed(req.character, req.world, req.seed)
    prompt = build_cosmos_prompt(req.character, req.world)
    print(f"[cosmos] prompt: {prompt[:160]}...")

    generator = None
    if req.seed is not None:
        # Use the first device the pipe lives on; with device_map="balanced"
        # there's no single "cuda" so we resolve it from the executed module.
        device = torch.device("cuda", 0)
        generator = torch.Generator(device=device).manual_seed(req.seed)

    result = pipe(
        image=seed_image,
        prompt=prompt,
        num_inference_steps=CONFIG.cosmos_num_steps,
        generator=generator,
    )
    frames = result.frames[0]

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        export_to_video(frames, tf.name, fps=CONFIG.cosmos_fps)
        mp4_bytes = Path(tf.name).read_bytes()
        Path(tf.name).unlink(missing_ok=True)

    print(f"[cosmos] rendered {len(frames)} frames, {len(mp4_bytes)} bytes")
    return Response(content=mp4_bytes, media_type="video/mp4")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=CONFIG.cosmos_server_host, port=CONFIG.cosmos_server_port)
