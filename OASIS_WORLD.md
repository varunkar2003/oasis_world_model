# Oasis World

Local pipeline that turns text prompts into either a playable Minecraft-style world (interactive, Oasis 500M) or a short photorealistic video (non-interactive, Cosmos-Predict2 14B). Runs entirely on a multi-GPU Linux box; browser UI accessed over a dev tunnel.

## What it does

| Mode | What you get | Speed | Quality |
|---|---|---|---|
| **Play (Oasis)** | Live first-person Minecraft world. WASD + mouse + space. The world drifts after ~30 s and turns into colored static — press Enter to re-prompt. | ~5 fps | 360p, Minecraft only |
| **Render (Cosmos 14B)** | 5-second photorealistic MP4 from your prompts. Non-interactive — generate-and-watch. | ~91 min/clip (diffusers) or ~3 min (native cosmos25 in Docker) | 480p, real-world |
| **Render (Cosmos 2B, optional)** | Same shape as 14B, lower quality, much faster. | ~90 s/clip | 480p, real-world |

## Architecture

```
Browser (your laptop)
  │
  │  http://127.0.0.1:8088   (via VSCode dev tunnel / port forward)
  ▼
┌─────────────────────────────────────────────────────────────┐
│  game_web.py   (port 8088, no GPU until Play clicked)       │
│  serves UI · WS for Oasis play · HTTP proxy for /render     │
└──┬───────────────────────────────────────────┬──────────────┘
   │ /seed (POST)                              │ /render (POST)
   ▼                                           ▼
┌──────────────────────┐               ┌──────────────────────┐
│ seed_server.py       │               │ cosmos_server.py     │
│ port 8765 · GPU 1    │               │ port 8770 · GPU 2+3  │
│ SDXL-Turbo or Flux   │               │ Cosmos 14B (sharded) │
└──────────────────────┘               └──────────────────────┘
                                       ┌──────────────────────┐
                                       │ ALT: cosmos25 Docker │
                                       │ port 8770 · GPU 2+3  │
                                       │ native CP=2 · ~3 min │
                                       └──────────────────────┘

Play mode also touches the Oasis backend in game_web (lazy-loaded on GPU 1).
```

## Hardware

- **GPUs**: minimum 2× ≥48 GB cards (developed on 4× RTX 6000 Ada). 2B-only path fits on 1× 48 GB.
- **NVIDIA driver**: 565+ supports the diffusers paths. Native cosmos25 needs 570+ OR Docker (driver 525+).
- **Disk**: ~80 GB for model weights cached at `~/.cache/huggingface` (SDXL ~14 GB, Oasis ~3 GB, Cosmos 14B ~39 GB, optional Cosmos 2.5 ~30 GB).

## Initial setup (one-time)

```bash
# Repo lives at ~/TW-34/fb/world_model
cd ~/TW-34/fb/world_model
chmod +x setup.sh install_oasis.sh install_cosmos.sh
       run_seed_server.sh run_game.sh run_cosmos_server.sh

# 1. Python venv + PyTorch (cu124, matches driver 565)
./setup.sh
source .venv/bin/activate
hf auth login        # paste an HF token from huggingface.co/settings/tokens

# 2. Oasis (for Play mode) — clones open-oasis + downloads weights
./install_oasis.sh

# 3. Cosmos diffusers path (for Render mode) — installs diffusers>=0.34, accept license at
#    https://huggingface.co/nvidia/Cosmos-Predict2-14B-Video2World
./install_cosmos.sh

# 4. OPTIONAL: native cosmos25 with Docker for fast 14B renders (~3 min vs 91 min)
#    Requires Docker + nvidia-container-toolkit, accept license at
#    https://huggingface.co/nvidia/Cosmos-Predict2.5-14B
./install_cosmos25.sh
```

## Running

Three terminals, in this order. Each prints a "ready" line — wait for it before starting the next.

| Terminal | Command | GPU | Wait for |
|---|---|---|---|
| **A** | `./run_seed_server.sh` | 1 | `[seed] ready on 127.0.0.1 8765` |
| **B** | `./run_cosmos_server.sh` OR `./run_cosmos25.sh` | 2+3 | `[cosmos] ready` / `rank0 listening` |
| **C** | `./run_game.sh` | none | `Uvicorn running on http://127.0.0.1:8088` |

Then forward port **8088** through your VSCode dev tunnel (PORTS tab → forward a port → 8088 → click the globe). Open the resulting `https://*-8088.devtunnels.ms` URL in any browser.

You'll see two buttons:
- **play (oasis · minecraft · live)** — clicks straight into the live game loop. Oasis loads on first click (~10 s), then renders ~5 fps.
- **render (cosmos · real-world · ~90s)** — submits the prompts to cosmos_server. Wait for the MP4.

## Switching modes

### Faster 14B renders (~3 min instead of 91 min)
After running `install_cosmos25.sh`, swap terminal B's command from `./run_cosmos_server.sh` to `./run_cosmos25.sh`. Same port (8770), `game_web` doesn't care which is on the other end.

### Cosmos 2B for fast iteration
In `config.py`:
```python
cosmos_model_id: str = "nvidia/Cosmos-Predict2-2B-Video2World"
```
In `run_cosmos_server.sh`, pin to one GPU (no sharding needed):
```bash
CUDA_VISIBLE_DEVICES=2 python cosmos_server.py
```
Restart terminal B. Renders drop to ~90 s, quality drops noticeably.

### Disable mock Oasis (run real weights)
In `config.py`:
```python
oasis_use_mock: bool = False
```
Restart terminal C. First Play click will load Oasis (~10 s) and start real DiT inference.

## Tradeoffs

| Choice | What you trade |
|---|---|
| Oasis vs Cosmos | Interactive but Minecraft-only · Photoreal but non-interactive |
| Cosmos 14B diffusers | Best quality · 91 min per clip · no extra install |
| Cosmos 14B native (cosmos25) | Best quality · ~3 min per clip · 45 min Docker install |
| Cosmos 2B | Lower but good quality · ~90 s per clip · fits on one GPU |
| Flux seed | Sharper seeds · gated (license accept) |
| SDXL-Turbo seed | Open · slightly softer than Flux |

## File layout

```
world_model/
├── config.py                     # all knobs in one place
├── prompts.py                    # Minecraft + photoreal prompt templates
├── seed_server.py                # SDXL/Flux HTTP service
├── game_web.py                   # browser UI + WS for Oasis + /render proxy
├── oasis_inference.py            # OasisAction + Mock + Real backends
├── cosmos_server.py              # Cosmos 14B/2B via diffusers
├── cosmos25/                     # native cosmos-predict2.5 Docker path
│   ├── Dockerfile
│   ├── entrypoint.sh
│   └── server.py                 # torchrun-launched FastAPI w/ rank broadcast
├── static/index.html             # browser UI (canvas + buttons + video player)
├── requirements.txt
├── setup.sh                      # venv + cu124 PyTorch
├── install_oasis.sh              # open-oasis repo + weights
├── install_cosmos.sh             # diffusers + cosmos_guardrail
├── install_cosmos25.sh           # clones cosmos-predict2.5, builds Docker
├── run_seed_server.sh
├── run_game.sh
├── run_cosmos_server.sh          # diffusers cosmos path
└── run_cosmos25.sh               # native cosmos25 path (Docker)
```

## Troubleshooting

**"403 GatedRepoError" on Flux or Cosmos**
You haven't accepted the license. Visit the model page on HuggingFace, click Agree, then `hf auth login` if you weren't already.

**"driver too old" on torch.cuda init**
You installed cu128 wheels with a driver that only supports cu127. Reinstall: `pip uninstall torch torchvision; pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision`.

**"address already in use" on port 8088 / 8770**
Old process is still bound. Change the port in `config.py` and re-forward in VSCode, or `lsof -i :PORT` to find and kill it.

**OOM during Cosmos render**
Open `cosmos_server.py`, drop the `max_memory` for cuda:1 (e.g. `1: "22GiB"`), and confirm `pipe.vae.enable_tiling()` is in the lifespan. If still OOM, switch to 2B.

**Render times out at 10 min in game_web**
Fixed — timeout is now 7200 s. If you still see it, the new `game_web.py` wasn't copied to the box. Re-copy and restart terminal C.

**"cosmos_guardrail is not installed"**
`source .venv/bin/activate` first (check your prompt shows `(.venv)`), then `pip install cosmos_guardrail`. Or set `safety_checker=None` in the pipeline call (already done in `cosmos_server.py`).

**Browser shows "captured" but mouse does nothing in Play mode**
The canvas has pointer-lock but the Oasis backend isn't loaded yet (lazy). Wait ~10 s after the first Start click for `[oasis] REAL backend ready`.

**14B render works on server but browser shows "error"**
The browser → game_web leg timed out (proxies often kill idle HTTP after 10-20 min). The MP4 was generated though — patch `cosmos_server.py` to also write each MP4 to disk and retrieve from there.

## Honest limits

- **Oasis 500M is the only public Oasis weight set.** No bigger version is downloadable; production Oasis runs on Etched's proprietary Sohu hardware.
- **Cosmos 14B on RTX 6000 Ada without NVLink is genuinely slow** — diffusers device_map ≈ 91 min per clip; native cosmos25 with CP=2 ≈ 3 min. For sub-minute 14B, you need H100/B200 with NVLink (rent a cloud GPU).
- **Drift in Oasis Play mode is inherent to the 500M open weights.** Re-seeding (Enter) is the fix.
- **The "character" prompt only shapes what's visible in first-person view** (held items, hands). There is no third-person character to customize in either model.
