"""Flux text-to-image HTTP service that produces Oasis seed frames.

Pin to GPU 3 on the Linux box:
    CUDA_VISIBLE_DEVICES=3 python seed_server.py
"""
import io
from contextlib import asynccontextmanager

import torch
from diffusers import AutoPipelineForText2Image
from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel

from config import CONFIG
from prompts import build_seed_prompt


pipe = None


class SeedRequest(BaseModel):
    character: str
    world: str
    seed: int | None = None
    style: str = "minecraft"  # or "photoreal" for the Cosmos pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipe
    print(f"[seed] loading {CONFIG.flux_model_id} (pin with CUDA_VISIBLE_DEVICES={CONFIG.flux_gpu})")
    pipe = AutoPipelineForText2Image.from_pretrained(
        CONFIG.flux_model_id,
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    print("[seed] ready on", CONFIG.seed_server_host, CONFIG.seed_server_port)
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/seed")
def seed(req: SeedRequest):
    assert pipe is not None
    positive, _ = build_seed_prompt(req.character, req.world, req.style)
    print(f"[seed/{req.style}] {positive[:140]}...")

    generator = None
    if req.seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(req.seed)

    image = pipe(
        positive,
        height=CONFIG.frame_height,
        width=CONFIG.frame_width,
        num_inference_steps=CONFIG.flux_num_steps,
        guidance_scale=CONFIG.flux_guidance_scale,
        generator=generator,
    ).images[0]

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.get("/health")
def health():
    return {"ok": pipe is not None}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=CONFIG.seed_server_host, port=CONFIG.seed_server_port)
