"""Playable game (M3): fixed-step simulation, smooth camera, HUD, debug panel, replays.

The sim runs at a fixed 60 Hz via an accumulator; rendering is free-running. Wall-clock time
is used here (viewer only) and never inside ``hillflip.sim``. Every run records its input
and, on game over, is saved as a replay (config hash, seed, actions, final digest).

Controls:  Up/W = hood up   Down/S = hood down   both = stop the spin   (neither = free spin)
           R next seed   Backspace retry   Tab debug panel   F terrain overlay   Space pause
           T live tuning panel (see ``tuning_panel``)   Esc quit

Time scale (M4.1): the sim steps at ``view.time_scale`` times real time (default 0.8, a little
slow-motion so long flights are easier to read). It only changes how fast wall-clock time feeds
the fixed-step accumulator; the simulation, replays and the AI never see it.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
from pathlib import Path

import yaml

from hillflip.sim.car import CarPose, lerp_pose
from hillflip.sim.config import SimConfig
from hillflip.sim.replay import Replay
from hillflip.sim.state import Action, keys_to_action
from hillflip.sim.tuning import BY_PATH, LIVE, NEXT_RUN, SETTINGS, get_value, overrides, set_value
from hillflip.sim.world import World

from .hud import Hud, Popups
from .render import draw_car
from .terrain_view import TerrainView, ViewOptions
from .tuning_panel import TuningPanel

MAX_FRAME_S = 0.1  # clamp huge frame gaps so the sim never has to catch up in one go


class GameApp:
    def __init__(self, pg, seed: int = 0, config: SimConfig | None = None,
                 replay_dir: str | None = "replays") -> None:
        self.pg = pg
        # ``config`` is the tuning config: what the sliders show and the next run starts with.
        # Every run plays on its own copy, so live edits never rewrite a finished run's config.
        self.config = config or SimConfig()
        self.defaults = SimConfig()
        self.notice_text, self.notice_age, self.notice_bad = "", 0.0, False
        self.view_size = (1280, 720)
        self.tuning = TuningPanel(self)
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
        self.world = self._build_world(seed)
        self._start_hash = self.world.config.hash()  # the config this run *started* with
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

    def _build_world(self, seed: int) -> World:
        """A world on a private copy of the tuning config; refuses unplayable terrain."""
        try:
            return World(copy.deepcopy(self.config), seed)
        except ValueError as err:
            # e.g. hills too steep to climb. Fall back to the last terrain that worked.
            fallback = getattr(self, "world", None)
            for s in SETTINGS:
                if s.mode == NEXT_RUN:
                    ref = fallback.config if fallback is not None else self.defaults
                    set_value(self.config, s.path, get_value(ref, s.path))
            self.notify(f"terrain refused ({err}); kept the previous terrain settings", bad=True)
            return World(copy.deepcopy(self.config), seed)

    # ---- tuning ---------------------------------------------------------- #
    def set_setting(self, path: str, value: float) -> float:
        """Change one registered setting; live ones reach the running world immediately."""
        s = BY_PATH[path]
        value = s.snap(value)
        set_value(self.config, path, value)
        if s.mode == LIVE and not self.world.state.done:
            self.world.apply_setting(path, value)
        return value

    @property
    def pending_restart(self) -> bool:
        """True when a terrain setting differs from the run in progress."""
        return any(
            s.mode == NEXT_RUN
            and abs(get_value(self.config, s.path) - get_value(self.world.config, s.path)) > 1e-9
            for s in SETTINGS)

    def save_tuning(self, path: str = "tuned.yaml") -> dict:
        """Write only the settings that differ from the defaults (paste them to share them)."""
        changes = overrides(self.config, self.defaults)
        if not changes:
            self.notify("nothing differs from the defaults")
            return changes
        text = yaml.safe_dump(changes, sort_keys=True)
        Path(path).write_text(text, encoding="utf-8")
        print(f"--- saved to {path} ---\n{text}", flush=True)
        self.notify(f"saved {sum(len(v) for v in changes.values())} changes to {path}")
        return changes

    def notify(self, text: str, bad: bool = False) -> None:
        self.notice_text, self.notice_age, self.notice_bad = text, 0.0, bad

    def next_seed(self) -> None:
        self.new_run(self.seed + 1)

    def retry(self) -> None:
        self.new_run(self.seed)

    # ---- simulation ------------------------------------------------------ #
    def advance(self, up: bool, down: bool, dt: float) -> None:
        """Feed wall-clock time and the key state; runs as many fixed steps as are due."""
        self.up, self.down = up, down
        if self.notice_text:
            self.notice_age += dt
            if self.notice_age > 5.0:
                self.notice_text = ""
        if self.paused:
            return
        self.popups.update(dt)
        if self.world.state.done:
            return
        step_dt = self.config.physics.dt
        self._acc += min(dt, MAX_FRAME_S) * self.config.view.time_scale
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
            config_hash=self._start_hash, seed=self.seed, actions=list(self.actions),
            final_digest=self._digest.hexdigest(), settings=list(self.world.setting_log),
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

        above = max(0.0, y - ground - 1.5)
        self._speed_smooth += (speed - self._speed_smooth) * ease(2.5)
        # quick to zoom out as the car climbs, slow to zoom back in
        self._above_smooth += (above - self._above_smooth) * ease(6.0 if above > self._above_smooth
                                                                  else 1.5)
        fast = min(self._speed_smooth / cfg.fuel.v_max, 1.0)
        base = cfg.physics.px_per_m
        speed_scale = base * (1.0 - 0.40 * fast)
        # Big air (M4.1): zoom out until the car *and* the ground below it fit on screen.
        frame_scale = 0.88 * self.view_size[1] / (self._above_smooth + 10.0)
        target_scale = max(base * cfg.view.min_zoom, min(speed_scale, frame_scale))
        look = min(self._speed_smooth * 0.45, 14.0)
        # high up, aim between the car and the ground so the landing is on screen
        w_air = min(max((self._above_smooth - 8.0) / 20.0, 0.0), 1.0)
        target_y = y - w_air * 0.5 * max(y - ground, 0.0)

        self.cam_scale += (target_scale - self.cam_scale) * ease(2.5)
        self.cam_x += (x + look - self.cam_x) * ease(7.0)
        self.cam_y += (target_y - self.cam_y) * ease(3.0)

    def snapped_camera(self) -> tuple[float, float]:
        """Camera position on the pixel grid: terrain and car shift by whole pixels together."""
        sc = self.cam_scale
        return round(self.cam_x * sc) / sc, round(self.cam_y * sc) / sc

    def draw(self, surf) -> None:
        self.view_size = surf.get_size()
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
        scoring = self.config.scoring
        self.popups.hang = air_s * scoring.hang_pts_per_s if air_s >= 1.0 else 0.0
        self.hud.draw(surf, self.world, self.up, self.down, air_s, note,
                      time_scale=self.config.view.time_scale)
        if not self.world.state.done:
            self.popups.draw(surf)
        if self.notice_text and not self.tuning.visible:
            self.hud._text(surf, self.notice_text, (surf.get_width() / 2, surf.get_height() - 70),
                           self.hud_notice_color(), center=True)
        self.tuning.draw(surf, self.hud)
        if self.show_debug and not self.tuning.visible:
            name = Action(keys_to_action(self.up, self.down)).name
            self.hud.draw_debug(surf, self.world, name, 1.0 / self.config.physics.dt)

    def hud_notice_color(self) -> tuple[int, int, int]:
        return (240, 80, 70) if self.notice_bad else (228, 232, 242)

    def toggle_terrain_overlay(self) -> None:
        plain = self.view_opts.mode == "plain"
        self.view_opts.mode = "features" if plain else "plain"
        self.view_opts.labels = self.view_opts.mode == "features"


def run(seed: int = 0, width: int = 1280, height: int = 720, replay_dir: str | None = "replays",
        max_frames: int | None = None, config: SimConfig | None = None) -> None:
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
    app = GameApp(pygame, seed, config=config, replay_dir=replay_dir)
    frames = 0
    running = True
    while running:
        dt = clock.tick(144) / 1000.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif app.tuning.handle_event(ev, screen.get_size()):
                continue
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
