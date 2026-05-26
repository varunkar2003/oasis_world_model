from dataclasses import dataclass


@dataclass
class Config:
    flux_gpu: int = 1
    oasis_gpu: int = 1  # only relevant if you start game_web with Oasis (now lazy-loaded)

    seed_server_host: str = "127.0.0.1"
    seed_server_port: int = 8765

    # Web game server (browser UI). Bind to 127.0.0.1 so a dev tunnel can forward it.
    game_host: str = "127.0.0.1"
    game_port: int = 8088

    # Cosmos video-generation service (non-interactive, photorealistic).
    # 14B variant sharded across two 48 GB GPUs (~28 GB per card).
    # CUDA_VISIBLE_DEVICES is set in run_cosmos_server.sh; device_map="balanced"
    # in cosmos_server.py splits the model across whatever it sees.
    cosmos_server_host: str = "127.0.0.1"
    cosmos_server_port: int = 8770
    cosmos_model_id: str = "nvidia/Cosmos-Predict2-14B-Video2World"
    cosmos_num_steps: int = 35
    cosmos_fps: int = 16
    cosmos_num_frames: int = 80  # ~5 s at 16 fps

    frame_width: int = 640
    frame_height: int = 360
    target_fps: int = 12
    window_scale: int = 2

    # Seed text-to-image model. Default is SDXL-Turbo (not gated, fast, decent quality).
    # If you accept the Flux.1-schnell license on HuggingFace and run `huggingface-cli login`,
    # switch this to "black-forest-labs/FLUX.1-schnell" for noticeably better seeds.
    # Other drop-in options: "stabilityai/sdxl-turbo", "stable-diffusion-v1-5/stable-diffusion-v1-5".
    flux_model_id: str = "stabilityai/sdxl-turbo"
    flux_num_steps: int = 4
    flux_guidance_scale: float = 0.0

    # Path to the cloned open-oasis repo (https://github.com/etched-ai/open-oasis).
    # Its `dit.py`, `vae.py`, `utils.py` are imported directly via sys.path.
    oasis_repo_path: str = "../open-oasis"

    # Weight files downloaded from Etched/oasis-500m on HuggingFace.
    # Defaults assume they sit inside the open-oasis repo dir.
    oasis_dit_ckpt: str = "../open-oasis/oasis500m.safetensors"
    oasis_vae_ckpt: str = "../open-oasis/vit-l-20.safetensors"

    # Real-time tuning. The generate.py default is 10 ddim steps per frame;
    # 4 is the lowest that still produces coherent frames on RTX 6000 Ada.
    oasis_ddim_steps: int = 4

    # Mouse-delta sensitivity. mouse_dx/dy come in radians and the model expects
    # cameraX/Y in [-1, 1] per step. radians / this value = camera axis input.
    # 0.35 rad ≈ 20° per tick is the cap before clamping.
    oasis_camera_radians_per_step: float = 0.35

    # Flip to False once you've cloned open-oasis and downloaded the weights.
    oasis_use_mock: bool = True


CONFIG = Config()
