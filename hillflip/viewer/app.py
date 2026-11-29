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
import math
import os
from pathlib import Path

from hillflip.sim.car import CarPose, lerp_pose
from hillflip.sim.config import SimConfig
from hillflip.sim.replay import Replay
from hillflip.sim.state import Action, keys_to_action
from hillflip.sim.world import World

from .hud import Hud, Popups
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
        self.popups = Popups(self.hud)
        self.view_opts = ViewOptions(mode="plain", legend=False, chunks=False, labels=False,
                                     hud=False)
        self.show_debug = False
        self.paused = False
        self.replay_dir = replay_dir
        self.last_replay_path: Path | None = None
        self.up = self.down = False
        self.interpolate = True  # blend two sim steps so the picture is smooth at any FPS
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
        self.popups.reset()
        self.saved = False
        s = self.world.state
        self.prev_pose = self.cur_pose = self.world.car.pose()
        self.cam_x, self.cam_y = s.x, s.y
        self.cam_scale = self.config.physics.px_per_m
        self._speed_smooth = 0.0
        self._above_smooth = 0.0

    def next_seed(self) -> None:
        self.new_run(self.seed + 1)

    def retry(self) -> None:
        self.new_run(self.seed)

    # ---- simulation ------------------------------------------------------ #
    def advance(self, up: bool, down: bool, dt: float) -> None:
        """Feed wall-clock time and the key state; runs as many fixed steps as are due."""
        self.up, self.down = up, down
        if self.paused:
            return
        self.popups.update(dt)
        if self.world.state.done:
            return
        step_dt = self.config.physics.dt
        self._acc += min(dt, MAX_FRAME_S)
        action = keys_to_action(up, down)
        while self._acc >= step_dt and not self.world.state.done:
            self._acc -= step_dt
            state = self.world.step(action)
            self.prev_pose, self.cur_pose = self.cur_pose, self.world.car.pose()
            self.actions.append(int(action))
            self.popups.feed(self.world.events)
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
    @property
    def alpha(self) -> float:
        """How far we are between the last two simulation steps (0..1)."""
        if not self.interpolate or self.paused or self.world.state.done:
            return 1.0
        return max(0.0, min(self._acc / self.config.physics.dt, 1.0))

    def render_pose(self) -> CarPose:
        return lerp_pose(self.prev_pose, self.cur_pose, self.alpha)

    def update_camera(self, dt: float) -> None:
        """Frame-rate independent, heavily smoothed camera driven by the *interpolated* car.

        The camera never reacts to the chassis bobbing or to single-step speed changes: speed
        and height-above-ground are low-pass filtered before they steer zoom and look-ahead.
        """
        cfg = self.config
        pose = self.render_pose()
        x, y = pose.chassis_pos
        s = self.world.state
        speed = math.hypot(s.vx, s.vy)
        ground = float(self.world.terrain.height(x))

        def ease(rate: float) -> float:
            return 1.0 - math.exp(-rate * max(dt, 0.0))

        self._speed_smooth += (speed - self._speed_smooth) * ease(2.5)
        self._above_smooth += (max(0.0, y - ground - 2.0) - self._above_smooth) * ease(2.0)
        fast = min(self._speed_smooth / cfg.fuel.v_max, 1.0)
        target_scale = cfg.physics.px_per_m * (1.0 - 0.40 * fast)
        target_scale *= max(0.5, 1.0 - 0.045 * self._above_smooth)
        look = min(self._speed_smooth * 0.45, 14.0)

        self.cam_scale += (target_scale - self.cam_scale) * ease(2.0)
        self.cam_x += (x + look - self.cam_x) * ease(7.0)
        self.cam_y += (y - self.cam_y) * ease(3.0)

    def snapped_camera(self) -> tuple[float, float]:
        """Camera position on the pixel grid: terrain and car shift by whole pixels together."""
        sc = self.cam_scale
        return round(self.cam_x * sc) / sc, round(self.cam_y * sc) / sc

    def draw(self, surf) -> None:
        cx, cy = self.snapped_camera()
        self.view.render(surf, self.world.terrain, cx, cy, self.cam_scale, self.view_opts)
        draw_car(self.pg, surf, self.world.car, self.render_pose(), cx, cy, self.cam_scale,
                 self.world.death_zone)
        air_s = self._air_steps * self.config.physics.dt
        note = ""
        if self.world.state.done:
            # The game-over overlay replaces the live popups; keep the one useful fact.
            land = self.popups.landing
            note = land.sub if land is not None and land.text == "CRASH" else ""
        self.hud.draw(surf, self.world, self.up, self.down, air_s, note)
        if not self.world.state.done:
            self.popups.draw(surf)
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
    try:  # vsync keeps frame pacing even; fall back gracefully where unsupported
        screen = pygame.display.set_mode((width, height), pygame.RESIZABLE | pygame.SCALED,
                                         vsync=1)
    except pygame.error:
        screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
    pygame.display.set_caption("Hill Flip Racer")
    clock = pygame.time.Clock()
    app = GameApp(pygame, seed, replay_dir=replay_dir)
    frames = 0
    running = True
    while running:
        dt = clock.tick(144) / 1000.0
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
