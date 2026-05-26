"""Adapter around the Oasis-500M world model.

Two backends:

  MockOasis  - pans/tints the seed frame in response to actions. Lets you
               exercise the loop without the real weights.

  RealOasis  - calls into the etched-ai/open-oasis repo. Requires:
                 1. Clone https://github.com/etched-ai/open-oasis into the
                    path at CONFIG.oasis_repo_path (default ../open-oasis).
                 2. Download both weight files from HuggingFace Etched/oasis-500m
                    into the paths at CONFIG.oasis_dit_ckpt / oasis_vae_ckpt.
                 3. Flip CONFIG.oasis_use_mock = False.

The game loop only depends on the small OasisBackend interface below.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import CONFIG


# 25-dim VPT-style action vector. Order MUST match open-oasis/utils.py ACTION_KEYS.
ACTION_KEYS = [
    "inventory", "ESC",
    "hotbar.1", "hotbar.2", "hotbar.3", "hotbar.4", "hotbar.5",
    "hotbar.6", "hotbar.7", "hotbar.8", "hotbar.9",
    "forward", "back", "left", "right",
    "cameraX", "cameraY",
    "jump", "sneak", "sprint", "swapHands",
    "attack", "use", "pickItem", "drop",
]


@dataclass
class OasisAction:
    """User-facing action. Booleans are key states; mouse deltas in radians."""
    forward: bool = False
    back: bool = False
    left: bool = False
    right: bool = False
    jump: bool = False
    sneak: bool = False
    sprint: bool = False
    attack: bool = False
    use: bool = False
    drop: bool = False
    inventory: bool = False
    hotbar: int = 0  # 0 = unchanged, 1-9 = slot
    mouse_dx: float = 0.0
    mouse_dy: float = 0.0


def action_to_vec(action: OasisAction) -> list[float]:
    """Map an OasisAction to the 25-dim vector that the model consumes."""
    vec = [0.0] * len(ACTION_KEYS)

    def set(name: str, value: float) -> None:
        vec[ACTION_KEYS.index(name)] = value

    set("inventory", float(action.inventory))
    if 1 <= action.hotbar <= 9:
        set(f"hotbar.{action.hotbar}", 1.0)
    set("forward", float(action.forward))
    set("back",    float(action.back))
    set("left",    float(action.left))
    set("right",   float(action.right))
    set("jump",    float(action.jump))
    set("sneak",   float(action.sneak))
    set("sprint",  float(action.sprint))
    set("attack",  float(action.attack))
    set("use",     float(action.use))
    set("drop",    float(action.drop))

    scale = CONFIG.oasis_camera_radians_per_step
    cam_x = max(-1.0, min(1.0, action.mouse_dx / scale)) if scale else 0.0
    cam_y = max(-1.0, min(1.0, action.mouse_dy / scale)) if scale else 0.0
    set("cameraX", cam_x)
    set("cameraY", cam_y)
    return vec


class OasisBackend:
    def load(self) -> None: ...
    def reset(self, seed_frame_rgb: np.ndarray) -> None: ...
    def step(self, action: OasisAction) -> np.ndarray: ...


class MockOasis(OasisBackend):
    """Fakes Oasis by panning/tinting the seed frame in response to actions."""

    def __init__(self) -> None:
        self._frame: np.ndarray | None = None
        self._yaw: float = 0.0
        self._pitch: float = 0.0

    def load(self) -> None:
        print("[oasis] MOCK backend active. Set CONFIG.oasis_use_mock=False to use real weights.")

    def reset(self, seed_frame_rgb: np.ndarray) -> None:
        self._frame = seed_frame_rgb.copy()
        self._yaw = 0.0
        self._pitch = 0.0

    def step(self, action: OasisAction) -> np.ndarray:
        assert self._frame is not None
        self._yaw += action.mouse_dx
        self._pitch = float(np.clip(self._pitch + action.mouse_dy, -1.4, 1.4))
        h, w = self._frame.shape[:2]
        shift = int((self._yaw / (2 * np.pi)) * w) % w
        out = np.roll(self._frame, -shift, axis=1)
        if action.forward:
            out = np.clip(out.astype(np.int16) + 8, 0, 255).astype(np.uint8)
        if action.back:
            out = np.clip(out.astype(np.int16) - 8, 0, 255).astype(np.uint8)
        return out


class RealOasis(OasisBackend):
    """DiT + ViT-VAE inference following open-oasis/generate.py.

    Maintains a sliding context of latent frames + action history. Each step:
      1. Append a fresh noise chunk to the latent buffer.
      2. Run `CONFIG.oasis_ddim_steps` DDIM denoising iterations on the last frame,
         conditioned on the windowed context and action sequence.
      3. VAE-decode the new latent into an RGB frame.
      4. Trim context if it exceeds `model.max_frames`.
    """

    SCALING_FACTOR = 0.07843137255
    MAX_NOISE_LEVEL = 1000
    NOISE_ABS_MAX = 20.0
    STABILIZATION_LEVEL = 15

    def __init__(self) -> None:
        self.device = "cuda"
        self.model = None         # DiT
        self.vae = None           # ViT-VAE
        self.alphas_cumprod = None
        self.noise_range = None
        self.x = None             # (1, T, C, h, w) latent buffer
        self.actions = None       # (1, T, 25)
        self.max_frames = 16      # filled from self.model.max_frames at load

    def _import_open_oasis(self):
        repo = Path(CONFIG.oasis_repo_path).expanduser().resolve()
        if not repo.is_dir():
            raise FileNotFoundError(
                f"open-oasis repo not found at {repo}. "
                f"git clone https://github.com/etched-ai/open-oasis into that path, "
                f"or update CONFIG.oasis_repo_path."
            )
        sys.path.insert(0, str(repo))
        try:
            from dit import DiT_models
            from vae import VAE_models
            from utils import sigmoid_beta_schedule
        except ImportError as e:
            raise ImportError(
                f"Importing from {repo} failed: {e}. "
                f"Make sure the repo is the etched-ai/open-oasis tree."
            ) from e
        return DiT_models, VAE_models, sigmoid_beta_schedule

    def _load_ckpt(self, module, path: str) -> None:
        import torch
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {p}. "
                f"Run: huggingface-cli download Etched/oasis-500m {p.name} --local-dir {p.parent}"
            )
        if p.suffix == ".safetensors":
            from safetensors.torch import load_model
            load_model(module, str(p), strict=False)
        else:
            ckpt = torch.load(str(p), weights_only=True, map_location="cpu")
            module.load_state_dict(ckpt, strict=False)

    def load(self) -> None:
        import torch
        from einops import rearrange  # noqa: F401  (sanity check; rearrange used below)

        DiT_models, VAE_models, sigmoid_beta_schedule = self._import_open_oasis()

        print("[oasis] loading DiT-S/2 ...")
        self.model = DiT_models["DiT-S/2"]()
        self._load_ckpt(self.model, CONFIG.oasis_dit_ckpt)
        self.model = self.model.to(self.device).eval()

        print("[oasis] loading ViT-L/20 VAE ...")
        self.vae = VAE_models["vit-l-20-shallow-encoder"]()
        self._load_ckpt(self.vae, CONFIG.oasis_vae_ckpt)
        self.vae = self.vae.to(self.device).eval()

        # Pre-compute DDIM schedule.
        betas = sigmoid_beta_schedule(self.MAX_NOISE_LEVEL).float().to(self.device)
        alphas = 1.0 - betas
        ac = torch.cumprod(alphas, dim=0)
        self.alphas_cumprod = ac.view(-1, 1, 1, 1)

        steps = CONFIG.oasis_ddim_steps
        self.noise_range = torch.linspace(
            -1, self.MAX_NOISE_LEVEL - 1, steps + 1, device=self.device
        )

        if hasattr(self.model, "max_frames"):
            self.max_frames = int(self.model.max_frames)
        print(f"[oasis] REAL backend ready. ddim_steps={steps}, context={self.max_frames} frames")

    def reset(self, seed_frame_rgb: np.ndarray) -> None:
        import torch
        from einops import rearrange
        from torch import autocast

        assert self.vae is not None and self.model is not None, "call load() first"

        H, W = seed_frame_rgb.shape[:2]
        # (H, W, 3) uint8 -> (1, 1, 3, H, W) float in [0, 1]
        img = torch.from_numpy(seed_frame_rgb).to(self.device).float() / 255.0
        img = img.permute(2, 0, 1).unsqueeze(0).unsqueeze(0)  # (1, 1, 3, H, W)

        x = rearrange(img, "b t c h w -> (b t) c h w")
        with torch.no_grad(), autocast("cuda", dtype=torch.half):
            x = self.vae.encode(x * 2 - 1).mean * self.SCALING_FACTOR

        patch = self.vae.patch_size
        x = rearrange(
            x, "(b t) (h w) c -> b t c h w",
            t=1, h=H // patch, w=W // patch,
        )
        self.x = x
        self.actions = torch.zeros(
            (1, 1, len(ACTION_KEYS)), dtype=torch.float32, device=self.device
        )

    def step(self, action: OasisAction) -> np.ndarray:
        import torch
        from einops import rearrange
        from torch import autocast

        assert self.x is not None and self.actions is not None, "call reset() first"

        # Append the new action.
        a_vec = torch.tensor(action_to_vec(action), dtype=torch.float32, device=self.device)
        self.actions = torch.cat([self.actions, a_vec.view(1, 1, -1)], dim=1)

        # Append a noise chunk for the new frame.
        B, T, C, h, w = self.x.shape
        chunk = torch.randn((B, 1, C, h, w), device=self.device).clamp(
            -self.NOISE_ABS_MAX, self.NOISE_ABS_MAX
        )
        self.x = torch.cat([self.x, chunk], dim=1)
        i = self.x.shape[1] - 1  # new frame index (0-based)
        start = max(0, i + 1 - self.max_frames)

        steps = CONFIG.oasis_ddim_steps
        for noise_idx in reversed(range(1, steps + 1)):
            t_ctx = torch.full((B, i), self.STABILIZATION_LEVEL - 1,
                               dtype=torch.long, device=self.device)
            t = torch.full((B, 1), int(self.noise_range[noise_idx].item()),
                           dtype=torch.long, device=self.device)
            t_next = torch.full((B, 1), int(self.noise_range[noise_idx - 1].item()),
                                dtype=torch.long, device=self.device)
            t_next = torch.where(t_next < 0, t, t_next)
            t_full = torch.cat([t_ctx, t], dim=1)
            t_next_full = torch.cat([t_ctx, t_next], dim=1)

            x_curr = self.x[:, start:].clone()
            t_full = t_full[:, start:]
            t_next_full = t_next_full[:, start:]

            with torch.no_grad(), autocast("cuda", dtype=torch.half):
                v = self.model(x_curr, t_full, self.actions[:, start : i + 1])

            a_curr = self.alphas_cumprod[t_full]
            x_start = a_curr.sqrt() * x_curr - (1 - a_curr).sqrt() * v
            x_noise = ((1 / a_curr).sqrt() * x_curr - x_start) / (1 / a_curr - 1).sqrt()

            a_next = self.alphas_cumprod[t_next_full].clone()
            a_next[:, :-1] = torch.ones_like(a_next[:, :-1])
            if noise_idx == 1:
                a_next[:, -1:] = torch.ones_like(a_next[:, -1:])
            x_pred = a_next.sqrt() * x_start + x_noise * (1 - a_next).sqrt()
            self.x[:, -1:] = x_pred[:, -1:]

        # Trim context to keep memory bounded.
        if self.x.shape[1] > self.max_frames:
            self.x = self.x[:, -self.max_frames:]
            self.actions = self.actions[:, -self.max_frames:]

        # Decode the last frame.
        latent = self.x[:, -1:] / self.SCALING_FACTOR
        latent = rearrange(latent, "b t c h w -> (b t) (h w) c")
        with torch.no_grad(), autocast("cuda", dtype=torch.half):
            decoded = self.vae.decode(latent)
        decoded = rearrange(decoded, "(b t) c h w -> b t c h w", t=1)
        frame = ((decoded[0, 0] + 1) / 2).clamp(0, 1)
        frame = (frame * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        return frame


def make_backend() -> OasisBackend:
    return MockOasis() if CONFIG.oasis_use_mock else RealOasis()
