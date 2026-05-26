"""Browser-based game loop. SSH-friendly: no display needed on the GPU box.

Pin to GPU 2 on the Linux box:
    CUDA_VISIBLE_DEVICES=2 python game_web.py

Then from your laptop, forward port 8080 over your dev tunnel and open
    http://127.0.0.1:8080
in a browser. The page asks for character + world prompts, calls the seed
server, then streams Oasis frames over WebSocket while sending keyboard
and mouse input back.
"""
from __future__ import annotations

import asyncio
import io
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import requests
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from PIL import Image
from pydantic import BaseModel

from config import CONFIG
from oasis_inference import OasisAction, make_backend


STATIC_DIR = Path(__file__).parent / "static"

MOUSE_SENSITIVITY = 0.003

# Lazy: created and loaded on the first WebSocket connection so we don't grab
# a GPU just to serve the UI / the /render proxy.
backend = None
_backend_loaded = False


def get_backend():
    global backend, _backend_loaded
    if backend is None:
        backend = make_backend()
    if not _backend_loaded:
        backend.load()
        _backend_loaded = True
    return backend


def request_seed_frame(character: str, world: str, seed: int | None = None) -> np.ndarray:
    url = f"http://{CONFIG.seed_server_host}:{CONFIG.seed_server_port}/seed"
    print(f"[game] POST {url}  character={character!r}  world={world!r}")
    resp = requests.post(
        url,
        json={"character": character, "world": world, "seed": seed},
        timeout=180,
    )
    resp.raise_for_status()
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    if img.size != (CONFIG.frame_width, CONFIG.frame_height):
        img = img.resize((CONFIG.frame_width, CONFIG.frame_height))
    return np.array(img)


def encode_jpeg(frame_rgb: np.ndarray, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(frame_rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def make_action(keys: set[str], buttons: list[bool], mouse_dx: float, mouse_dy: float) -> OasisAction:
    hotbar = 0
    for i in range(1, 10):
        if str(i) in keys:
            hotbar = i
            break
    return OasisAction(
        forward="w" in keys,
        back="s" in keys,
        left="a" in keys,
        right="d" in keys,
        jump=" " in keys,
        sneak="shift" in keys,
        sprint="control" in keys,
        attack=bool(buttons[0]) if len(buttons) > 0 else False,
        use=bool(buttons[2]) if len(buttons) > 2 else False,
        drop="q" in keys,
        inventory="e" in keys,
        hotbar=hotbar,
        mouse_dx=mouse_dx * MOUSE_SENSITIVITY,
        mouse_dy=mouse_dy * MOUSE_SENSITIVITY,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Oasis is loaded lazily on first WebSocket connect; no GPU touched here.
    yield


app = FastAPI(lifespan=lifespan)


class RenderRequest(BaseModel):
    character: str
    world: str
    seed: int | None = None


@app.get("/")
def index():
    return HTMLResponse((STATIC_DIR / "index.html").read_text())


@app.post("/render")
def render(req: RenderRequest):
    """Proxy to cosmos_server. Returns MP4 bytes."""
    url = f"http://{CONFIG.cosmos_server_host}:{CONFIG.cosmos_server_port}/render"
    print(f"[game] proxy /render -> {url}")
    try:
        # Diffusers 14B path can take ~90 min on Ada without TP; allow 2 h.
        # Native cosmos25 (when wired) runs in ~3 min so timeout is non-issue.
        resp = requests.post(
            url,
            json={"character": req.character, "world": req.world, "seed": req.seed},
            timeout=7200,
        )
    except requests.ConnectionError:
        return Response(
            content=b"cosmos_server is not running. start it with: ./run_cosmos_server.sh",
            status_code=503,
            media_type="text/plain",
        )
    return Response(content=resp.content, status_code=resp.status_code, media_type=resp.headers.get("content-type", "video/mp4"))


@app.websocket("/ws")
async def ws(socket: WebSocket):
    await socket.accept()
    print("[game] client connected")

    state = {
        "keys": set(),
        "buttons": [False, False, False],
        "mouse_dx": 0.0,
        "mouse_dy": 0.0,
        "running": False,
    }
    target_dt = 1.0 / CONFIG.target_fps
    stop = asyncio.Event()

    async def handle_init_or_reseed(msg: dict) -> None:
        character = msg.get("character", "knight in iron armor")
        world = msg.get("world", "haunted forest at dusk")
        await socket.send_json({"type": "status", "msg": "generating seed image..."})
        seed_frame = await asyncio.to_thread(request_seed_frame, character, world)
        get_backend().reset(seed_frame)
        await socket.send_bytes(await asyncio.to_thread(encode_jpeg, seed_frame))
        await socket.send_json({"type": "status", "msg": "ready"})
        state["running"] = True

    async def receive_loop() -> None:
        try:
            while not stop.is_set():
                msg = await socket.receive_json()
                t = msg.get("type")
                if t in ("init", "reseed"):
                    state["running"] = False
                    await handle_init_or_reseed(msg)
                elif t == "action":
                    state["keys"] = {str(k).lower() for k in msg.get("keys", [])}
                    state["buttons"] = msg.get("buttons", [False, False, False])
                    state["mouse_dx"] += float(msg.get("mouse_dx", 0))
                    state["mouse_dy"] += float(msg.get("mouse_dy", 0))
        except WebSocketDisconnect:
            pass
        finally:
            stop.set()

    async def step_loop() -> None:
        try:
            while not stop.is_set():
                if not state["running"]:
                    await asyncio.sleep(0.05)
                    continue

                action = make_action(
                    state["keys"], state["buttons"],
                    state["mouse_dx"], state["mouse_dy"],
                )
                state["mouse_dx"] = 0.0
                state["mouse_dy"] = 0.0

                t0 = time.perf_counter()
                frame = await asyncio.to_thread(get_backend().step, action)
                jpeg = await asyncio.to_thread(encode_jpeg, frame)
                try:
                    await socket.send_bytes(jpeg)
                except Exception:
                    stop.set()
                    return

                elapsed = time.perf_counter() - t0
                await asyncio.sleep(max(0, target_dt - elapsed))
        finally:
            stop.set()

    await asyncio.gather(receive_loop(), step_loop(), return_exceptions=True)
    print("[game] client disconnected")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=CONFIG.game_host, port=CONFIG.game_port)
