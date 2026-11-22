"""Playable game (M3): fixed-step simulation, smooth camera, HUD, debug panel, replays.

The sim runs at a fixed 60 Hz via an accumulator; rendering is free-running. Wall-clock time
is used here (viewer only) and never inside ``hillflip.sim``. Every run records its input
and, on game over, is saved as a replay (config hash, seed, actions, final digest).

Controls:  Up/W = hood up   Down/S = hood down   both = stop the spin   (neither = free spin)
           R next seed   Backspace retry   Tab debug panel   F terrain overlay   Space pause
           Esc quit
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from hillflip.sim.config import SimConfig
from hillflip.sim.replay import Replay
from hillflip.sim.state import Action, keys_to_action
from hillflip.sim.world import World

from .hud import Hud
from .render import draw_car
from .terrain_view import TerrainView, ViewOptions

MAX_FRAME_S = 0.1  # clamp huge frame gaps so the sim never has to catch up in one go


class GameApp:
    def __init__(self, pg, seed: int = 0, config: SimConfig | None = None,
                 replay_dir: str | None = "replays") -> None:
        self.pg = pg
        self.config = config or SimConfig()
        self.view = TerrainView(pg)
        self.hud = Hud(pg)
        self.view_opts = ViewOptions(mode="plain", legend=False, chunks=False, labels=False,
                                     hud=False)
        self.show_debug = False
        self.paused = False
        self.replay_dir = replay_dir
        self.last_replay_path: Path | None = None
        self.up = self.down = False
        self.new_run(seed)

    # ---- run lifecycle --------------------------------------------------- #
    def new_run(self, seed: int) -> None:
        self.seed = seed
        self.world = World(self.config, seed)
        self.actions: list[int] = []
        self._digest = hashlib.sha256()
        self._digest.update(self.world.state.to_bytes())
        self._acc = 0.0
        self._air_steps = 0
        self.saved = False
        s = self.world.state
        self.cam_x, self.cam_y = s.x, s.y
        self.cam_scale = self.config.physics.px_per_m

    def next_seed(self) -> None:
        self.new_run(self.seed + 1)

    def retry(self) -> None:
        self.new_run(self.seed)

    # ---- simulation ------------------------------------------------------ #
    def advance(self, up: bool, down: bool, dt: float) -> None:
        """Feed wall-clock time and the key state; runs as many fixed steps as are due."""
        self.up, self.down = up, down
        if self.paused or self.world.state.done:
            return
        step_dt = self.config.physics.dt
        self._acc += min(dt, MAX_FRAME_S)
        action = keys_to_action(up, down)
        while self._acc >= step_dt and not self.world.state.done:
            self._acc -= step_dt
            state = self.world.step(action)
            self.actions.append(int(action))
            self._digest.update(state.to_bytes())
            grounded = state.front_contact or state.rear_contact
            self._air_steps = 0 if grounded else self._air_steps + 1
        if self.world.state.done and not self.saved:
            self._save_replay()

    def _save_replay(self) -> None:
        self.saved = True
        if not self.replay_dir:
            return
        rep = Replay(
            config_hash=self.config.hash(), seed=self.seed, actions=list(self.actions),
            final_digest=self._digest.hexdigest(),
        )
        Path(self.replay_dir).mkdir(parents=True, exist_ok=True)
        path = Path(self.replay_dir) / f"seed{self.seed}_{self.world.state.distance:.0f}m.json"
        rep.save(path)
        self.last_replay_path = path

    # ---- camera + drawing ------------------------------------------------ #
    def update_camera(self, dt: float) -> None:
        s = self.world.state
        cfg = self.config
        speed = (s.vx**2 + s.vy**2) ** 0.5
        target_scale = cfg.physics.px_per_m * (1.0 - 0.40 * min(speed / cfg.fuel.v_max, 1.0))
        # Zoom out while high above the ground so the landing stays in view.
        above = max(0.0, s.y - float(self.world.terrain.height(s.x)) - 2.0)
        target_scale *= max(0.5, 1.0 - 0.045 * above)
        target_x = s.x + max(0.0, min(s.vx * 0.45, 14.0))  # look ahead
        k = min(1.0, dt * 4.0)
        self.cam_x += (target_x - self.cam_x) * min(1.0, dt * 6.0)
        self.cam_y += (s.y - self.cam_y) * k
        self.cam_scale += (target_scale - self.cam_scale) * min(1.0, dt * 2.0)

    def draw(self, surf) -> None:
        self.view.render(surf, self.world.terrain, self.cam_x, self.cam_y, self.cam_scale,
                         self.view_opts)
        draw_car(self.pg, surf, self.world.car, self.cam_x, self.cam_y, self.cam_scale,
                 self.world.death_zone)
        air_s = self._air_steps * self.config.physics.dt
        self.hud.draw(surf, self.world, self.up, self.down, air_s)
        if self.show_debug:
            name = Action(keys_to_action(self.up, self.down)).name
            self.hud.draw_debug(surf, self.world, name, 1.0 / self.config.physics.dt)

    def toggle_terrain_overlay(self) -> None:
        plain = self.view_opts.mode == "plain"
        self.view_opts.mode = "features" if plain else "plain"
        self.view_opts.labels = self.view_opts.mode == "features"


def run(seed: int = 0, width: int = 1280, height: int = 720, replay_dir: str | None = "replays",
        max_frames: int | None = None) -> None:
    """Interactive game loop. ``max_frames`` lets tests run a few headless frames."""
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
    pygame.display.set_caption("Hill Flip Racer")
    clock = pygame.time.Clock()
    app = GameApp(pygame, seed, replay_dir=replay_dir)
    frames = 0
    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_r:
                    app.next_seed()
                elif ev.key == pygame.K_BACKSPACE:
                    app.retry()
                elif ev.key == pygame.K_TAB:
                    app.show_debug = not app.show_debug
                elif ev.key == pygame.K_f:
                    app.toggle_terrain_overlay()
                elif ev.key == pygame.K_SPACE:
                    app.paused = not app.paused
        keys = pygame.key.get_pressed()
        up = bool(keys[pygame.K_UP] or keys[pygame.K_w])
        down = bool(keys[pygame.K_DOWN] or keys[pygame.K_s])
        app.advance(up, down, dt)
        app.update_camera(dt)
        app.draw(screen)
        pygame.display.flip()
        frames += 1
        if max_frames is not None and frames >= max_frames:
            break
    pygame.font.quit()
    pygame.display.quit()
