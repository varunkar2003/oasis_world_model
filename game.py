"""Pygame game loop. Pin to GPU 2 on the Linux box:

    CUDA_VISIBLE_DEVICES=2 python game.py

Controls
--------
    W/A/S/D ........ move
    Space .......... jump
    Shift .......... sneak
    Ctrl ........... sprint
    Mouse .......... look (window grabs mouse on focus)
    Left click ..... attack / mine
    Right click .... use / place
    Q .............. drop
    E .............. inventory
    1-9 ............ hotbar
    Enter .......... re-prompt the world (asks in the terminal)
    F .............. toggle fullscreen
    Esc ............ release mouse, then quit
"""
from __future__ import annotations

import io
import sys
import time

import numpy as np
import pygame
import requests
from PIL import Image

from config import CONFIG
from oasis_inference import OasisAction, make_backend


MOUSE_SENSITIVITY = 0.003  # radians per pixel of mouse motion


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


def keys_to_action(keys, mouse_buttons, mouse_rel) -> OasisAction:
    hotbar = 0
    for i in range(1, 10):
        if keys[getattr(pygame, f"K_{i}")]:
            hotbar = i
            break
    return OasisAction(
        forward=keys[pygame.K_w],
        back=keys[pygame.K_s],
        left=keys[pygame.K_a],
        right=keys[pygame.K_d],
        jump=keys[pygame.K_SPACE],
        sneak=keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT],
        sprint=keys[pygame.K_LCTRL] or keys[pygame.K_RCTRL],
        attack=bool(mouse_buttons[0]),
        use=bool(mouse_buttons[2]),
        drop=keys[pygame.K_q],
        inventory=keys[pygame.K_e],
        hotbar=hotbar,
        mouse_dx=mouse_rel[0] * MOUSE_SENSITIVITY,
        mouse_dy=mouse_rel[1] * MOUSE_SENSITIVITY,
    )


def prompt_from_stdin() -> tuple[str, str]:
    print("Character prompt (e.g. 'knight in iron armor'): ", end="", flush=True)
    character = sys.stdin.readline().strip() or "knight in iron armor"
    print("World prompt     (e.g. 'haunted forest at dusk'): ", end="", flush=True)
    world = sys.stdin.readline().strip() or "haunted forest at dusk"
    return character, world


def grab_mouse(grab: bool) -> None:
    pygame.event.set_grab(grab)
    pygame.mouse.set_visible(not grab)


def main() -> None:
    character, world = prompt_from_stdin()

    backend = make_backend()
    backend.load()

    seed_frame = request_seed_frame(character, world)
    backend.reset(seed_frame)

    pygame.init()
    win_w = CONFIG.frame_width * CONFIG.window_scale
    win_h = CONFIG.frame_height * CONFIG.window_scale
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("world_model — Oasis demo")
    clock = pygame.time.Clock()
    grab_mouse(True)
    mouse_captured = True
    fullscreen = False

    frame = seed_frame
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if mouse_captured:
                        grab_mouse(False)
                        mouse_captured = False
                    else:
                        running = False
                elif event.key == pygame.K_RETURN:
                    grab_mouse(False)
                    character, world = prompt_from_stdin()
                    seed_frame = request_seed_frame(character, world)
                    backend.reset(seed_frame)
                    frame = seed_frame
                    grab_mouse(True)
                    mouse_captured = True
                elif event.key == pygame.K_f:
                    fullscreen = not fullscreen
                    flags = pygame.FULLSCREEN if fullscreen else 0
                    screen = pygame.display.set_mode((win_w, win_h), flags)
            elif event.type == pygame.MOUSEBUTTONDOWN and not mouse_captured:
                grab_mouse(True)
                mouse_captured = True

        keys = pygame.key.get_pressed()
        mouse_buttons = pygame.mouse.get_pressed()
        mouse_rel = pygame.mouse.get_rel() if mouse_captured else (0, 0)

        action = keys_to_action(keys, mouse_buttons, mouse_rel)

        t0 = time.perf_counter()
        frame = backend.step(action)
        step_ms = (time.perf_counter() - t0) * 1000

        surf = pygame.image.frombuffer(frame.tobytes(), (frame.shape[1], frame.shape[0]), "RGB")
        surf = pygame.transform.scale(surf, (win_w, win_h))
        screen.blit(surf, (0, 0))

        fps = clock.get_fps()
        pygame.display.set_caption(f"world_model — {fps:5.1f} fps — step {step_ms:5.1f} ms")
        pygame.display.flip()
        clock.tick(CONFIG.target_fps)

    pygame.quit()


if __name__ == "__main__":
    main()
