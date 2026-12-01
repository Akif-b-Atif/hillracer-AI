"""Simulation core: Pymunk space, fixed-step loop, orchestration (SDS 2, 3, 4, 7).

Rules this module must always obey (SDS 2.3):
  * fixed dt, fixed solver iterations
  * all randomness derived from the run seed (terrain never touches ``self.rng``)
  * no wall-clock time, no rendering, no input devices

Tilt keys go through ``TiltController`` (ramps, press overshoot, volatile tilt-down), scaled
by how much of the car is on the ground (SDS 4.2).
"""

from __future__ import annotations

import numpy as np
import pymunk

from . import fuel as fuel_model
from .airtime import AirTracker, StepInfo
from .car import Car, Contacts
from .config import SimConfig
from .controls import TiltController
from .events import JumpEnded
from .scoring import JumpResult, ScoreBook
from .state import Action, EndReason, SimState
from .terrain import Terrain, TerrainCollider
from .tuning import BY_PATH, LIVE, get_value, set_value


class World:
    def __init__(self, config: SimConfig | None = None, seed: int = 0) -> None:
        self.config = config or SimConfig()
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)  # reserved for barrels (M5)
        self._build()

    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        cfg = self.config
        self.space = pymunk.Space()
        self.space.gravity = (0.0, -cfg.physics.gravity)
        self.space.iterations = cfg.physics.solver_iterations
        self.space.collision_slop = cfg.physics.collision_slop
        # NOTE: do not use space.damping for air drag. Pymunk applies it to angular
        # velocity as well, which would break free-spin momentum conservation
        # (SDS 3.2). Drag is applied manually in Car.apply_drag() instead.
        self.space.damping = 1.0

        # Terrain depends only on the seed (counter-based per-chunk streams).
        self.terrain = Terrain(cfg.terrain, self.seed)
        self.collider = TerrainCollider(self.space, self.terrain)
        self.collider.update(0.0, force=True)

        half = cfg.car.wheelbase / 2.0
        ground = float(np.max(self.terrain.height(np.array([-half, half]))))
        self.car = Car(self.space, cfg.car, cfg.suspension, 0.0, ground)
        self.tilt = TiltController(cfg.torque)
        self.air = AirTracker(cfg, self.terrain)
        self.score = ScoreBook()
        self.events: list = []  # events from the latest step (HUD popups, analysis)
        self.setting_log: list[tuple[int, str, float]] = []  # live changes, for replays
        self.chassis = self.car.chassis

        self.step_count = 0
        self.fuel = cfg.fuel.capacity
        self.distance = 0.0
        self.end_reason = EndReason.RUNNING
        self.death_zone: str | None = None  # which hull part touched terrain
        self._contacts = Contacts(False, False, None)
        self._airness = 0.0  # 0 on the ground .. 1 fully airborne (tilt authority)
        self._hull_time = 0.0
        self._hull_peak = 0.0
        self._has_moved = False
        self._stall_s = 0.0
        self._state = self._snapshot()

    # ------------------------------------------------------------------ #
    @property
    def state(self) -> SimState:
        return self._state

    @property
    def contacts(self) -> Contacts:
        return self._contacts

    def apply_setting(self, path: str, value: float) -> float:
        """Change a *live* tuning setting between steps (M4.1) and return the value applied.

        The change is clamped to the setting's range and logged with the step it takes effect
        on, so ``rollout`` can reproduce it exactly: a run you tuned while playing replays bit
        for bit. Only settings the simulation reads every step are accepted; terrain is built
        once per run and is rejected here.
        """
        setting = BY_PATH.get(path)
        if setting is None or setting.mode != LIVE:
            raise ValueError(f"{path!r} cannot be changed during a run")
        value = setting.clamp(value)
        if get_value(self.config, path) != value:
            set_value(self.config, path, value)
            self.setting_log.append((self.step_count, path, value))
        return value

    def step(self, action: int | Action = Action.NONE) -> SimState:
        """Advance exactly one fixed timestep. No-op once the run has ended."""
        if self.end_reason != EndReason.RUNNING:
            return self._state
        cfg = self.config
        dt = cfg.physics.dt
        action = Action(action)

        # Tilt authority fades in after leaving the ground (no torque cliff at takeoff).
        t = cfg.torque
        if self._contacts.grounded:
            self._airness = max(0.0, self._airness - dt / 0.03)
        else:
            self._airness = min(1.0, self._airness + dt / max(t.air_blend_s, 1e-6))
        scale = t.ground_factor + (t.air_factor - t.ground_factor) * self._airness
        tilt_torque = self.tilt.update(action, dt) * scale
        v_target = fuel_model.target_speed(self.fuel, cfg.fuel)

        self.space.gravity = (0.0, -cfg.physics.gravity)  # live-tunable (M4.1)
        self.car.apply_drag(cfg.physics.air_drag, cfg.physics.angular_drag, dt)
        self.collider.update(float(self.chassis.position.x))
        sub = cfg.physics.substeps
        h = dt / sub
        damp = t.both_damping_per_step ** (1.0 / sub)
        fatal: str | None = None
        # Wheel contact is measured once per step (hysteresis keeps it stable); the motor
        # only needs a stable "is this tire on the ground" answer.
        front, rear = self.car.update_wheel_contacts()
        for _ in range(sub):
            reaction = self.car.drive(v_target, front, rear)
            self.chassis.torque = reaction + tilt_torque
            if action == Action.BOTH:
                self.chassis.angular_velocity *= damp
            self.space.step(h)
            fatal = self._hull_check(h) or fatal
            if fatal:
                break
        self.step_count += 1

        self._contacts = Contacts(front, rear, fatal)
        speed = self.car.speed
        self._update_jumps(int(action))
        self.distance = max(self.distance, float(self.chassis.position.x))
        self.fuel = max(0.0, self.fuel - fuel_model.burn_rate(speed, cfg.fuel) * dt)

        self._check_end(speed, dt)
        self._state = self._snapshot()
        return self._state

    def _hull_check(self, h: float) -> str | None:
        """Forgiving hull rule: a brush is survivable; sustained or hard contact is fatal."""
        c = self.config.car
        zone, impulse = self.car.hull_contact()
        if zone is None:
            self._hull_time = 0.0
            self._hull_peak = 0.0
            return None
        self._hull_time += h
        self._hull_peak = max(self._hull_peak, impulse)
        if self._hull_time >= c.hull_grace_s or self._hull_peak >= c.hull_death_impulse:
            return zone
        return None

    def _update_jumps(self, action: int) -> None:
        b = self.chassis
        clearance = self.car.hull_clearance() if self.air.needs_clearance else None
        self.events = self.air.update(
            StepInfo(
                step=self.step_count,
                front=self._contacts.front,
                rear=self._contacts.rear,
                fatal=self._contacts.fatal_zone is not None,
                angle=float(b.angle),
                x=float(b.position.x),
                vy=float(b.velocity.y),
                action=action,
                clearance=clearance,
                vx=float(b.velocity.x),
            )
        )
        for ev in self.events:
            if isinstance(ev, JumpEnded):
                self._bank(ev.result)

    def _bank(self, result: JumpResult) -> None:
        self.score.record(result)
        if result.banked:
            self.fuel = min(self.config.fuel.capacity, self.fuel + result.fuel_gain)

    def _check_end(self, speed: float, dt: float) -> None:
        cfg = self.config
        if self._contacts.fatal_zone is not None:
            self.end_reason = EndReason.DEATH_BODY
            self.death_zone = self._contacts.fatal_zone
            return
        if self.chassis.position.y < cfg.physics.kill_plane_y:
            self.end_reason = EndReason.OUT_OF_BOUNDS
            return
        # "Has moved" needs forward motion: the settling drop at spawn must not count.
        if abs(self.chassis.velocity.x) >= cfg.fuel.stall_speed:
            self._has_moved = True
        if speed >= cfg.fuel.stall_speed:
            self._stall_s = 0.0
        elif self._has_moved:
            self._stall_s += dt
            if self._stall_s >= cfg.fuel.stall_time_s:
                self.end_reason = EndReason.STALL

    def _snapshot(self) -> SimState:
        b = self.chassis
        return SimState(
            step=self.step_count,
            time=self.step_count * self.config.physics.dt,
            x=float(b.position.x),
            y=float(b.position.y),
            angle=float(b.angle),
            vx=float(b.velocity.x),
            vy=float(b.velocity.y),
            omega=float(b.angular_velocity),
            fuel=float(self.fuel),
            distance=float(self.distance),
            end_reason=self.end_reason,
            front_contact=self._contacts.front,
            rear_contact=self._contacts.rear,
            tilt_up=self.tilt.up,
            tilt_down=self.tilt.down_effective,
            air_time=self.air.air_time,
            rot_acc=self.air.rot_acc,
            inverted_s=self.air.inverted_s,
            pending_points=self.air.pending_points,
            total_style=self.score.total_style,
            handsfree=self.air.handsfree,
            jumps=self.score.jumps,
        )
