"""Prompt templates for the two seed-image styles and the Cosmos video prompt."""

MINECRAFT_STYLE_TAGS = (
    "Minecraft, blocky voxel art, low-poly, 16-bit pixel textures, "
    "first-person view, hands visible at bottom of frame, "
    "wide field of view, vibrant colors"
)

PHOTOREAL_STYLE_TAGS = (
    "photorealistic, cinematic, natural lighting, shallow depth of field, "
    "first-person POV, hands visible at bottom of frame, "
    "ultra detailed, 35mm film grain, color graded"
)

NEGATIVE_PROMPT = (
    "third-person, character body in frame, blurry, deformed, "
    "low quality, watermark, text, signature"
)


def build_seed_prompt(character: str, world: str, style: str = "minecraft") -> tuple[str, str]:
    """Compose a seed-image prompt. style ∈ {'minecraft', 'photoreal'}."""
    character = character.strip() or "player"
    world = world.strip() or "open field"

    if style == "photoreal":
        tags = PHOTOREAL_STYLE_TAGS
    else:
        tags = MINECRAFT_STYLE_TAGS

    positive = (
        f"First-person view in {world}. "
        f"The player is a {character}; their hands and held items are visible at the bottom of the frame. "
        f"{tags}."
    )
    return positive, NEGATIVE_PROMPT


def build_cosmos_prompt(character: str, world: str) -> str:
    """Compose the text prompt fed directly to Cosmos alongside the seed image."""
    character = character.strip() or "person"
    world = world.strip() or "outdoor scene"
    return (
        f"A continuous first-person POV video of a {character} walking through {world}. "
        f"The scene evolves naturally over five seconds with subtle camera motion. "
        f"Cinematic photorealistic footage, natural lighting, smooth motion."
    )
