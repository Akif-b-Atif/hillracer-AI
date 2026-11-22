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
from .car import Car, Contacts
from .config import SimConfig
from .controls import TiltController
from .state import Action, EndReason, SimState
from .terrain import Terrain, TerrainCollider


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
        self.collider.update(0.0)

        half = cfg.car.wheelbase / 2.0
        ground = float(np.max(self.terrain.height(np.array([-half, half]))))
        self.car = Car(self.space, cfg.car, cfg.suspension, 0.0, ground)
        self.tilt = TiltController(cfg.torque)
        self.chassis = self.car.chassis

        self.step_count = 0
        self.fuel = cfg.fuel.capacity
        self.distance = 0.0
        self.end_reason = EndReason.RUNNING
        self.death_zone: str | None = None  # which hull part touched terrain
        self._contacts = Contacts(False, False, None)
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

    def step(self, action: int | Action = Action.NONE) -> SimState:
        """Advance exactly one fixed timestep. No-op once the run has ended."""
        if self.end_reason != EndReason.RUNNING:
            return self._state
        cfg = self.config
        dt = cfg.physics.dt
        action = Action(action)

        v_target = fuel_model.target_speed(self.fuel, cfg.fuel)
        reaction = self.car.drive(v_target, self._contacts.front, self._contacts.rear)
        scale = cfg.torque.ground_factor if self._contacts.grounded else cfg.torque.air_factor
        self.chassis.torque = reaction + self.tilt.update(action, dt) * scale
        if action == Action.BOTH:
            self.chassis.angular_velocity *= cfg.torque.both_damping_per_step
        self.car.apply_drag(cfg.physics.air_drag, cfg.physics.angular_drag, dt)

        self.collider.update(float(self.chassis.position.x))
        self.space.step(dt)
        self.step_count += 1

        self._contacts = self.car.contacts()
        speed = self.car.speed
        self.distance = max(self.distance, float(self.chassis.position.x))
        self.fuel = max(0.0, self.fuel - fuel_model.burn_rate(speed, cfg.fuel) * dt)

        self._check_end(speed, dt)
        self._state = self._snapshot()
        return self._state

    # ------------------------------------------------------------------ #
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
        )
