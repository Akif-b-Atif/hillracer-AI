"""Simulation core: Pymunk space, fixed-step loop, orchestration (SDS 2, 3).

M0 NOTE: the body here is a *placeholder* box on a flat floor. It exists so the
determinism harness, replay format and CI have a real physics step to verify.
M1 replaces the floor with seeded terrain; M2 replaces the box with the real car.

Rules this module must always obey (SDS 2.3):
  * fixed dt, fixed solver iterations
  * all randomness from a single seeded numpy Generator
  * no wall-clock time, no rendering, no input devices
"""

from __future__ import annotations

import math

import numpy as np
import pymunk

from .config import SimConfig
from .state import Action, EndReason, SimState


class World:
    def __init__(self, config: SimConfig | None = None, seed: int = 0) -> None:
        self.config = config or SimConfig()
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self._build()

    # ------------------------------------------------------------------ #
    def _build(self) -> None:
        cfg = self.config
        self.space = pymunk.Space()
        self.space.gravity = (0.0, -cfg.physics.gravity)
        self.space.iterations = cfg.physics.solver_iterations
        # NOTE: do not use space.damping for air drag. Pymunk applies it to angular
        # velocity as well, which would break free-spin momentum conservation
        # (SDS 3.2). Drag is applied manually in _apply_drag() instead.
        self.space.damping = 1.0

        floor = pymunk.Segment(self.space.static_body, (-1.0e4, 0.0), (1.0e4, 0.0), 0.1)
        floor.friction = 1.0
        self.space.add(floor)

        c = cfg.car
        mass = c.chassis_mass
        size = (c.chassis_length, c.chassis_height)
        moment = pymunk.moment_for_box(mass, size)
        self.chassis = pymunk.Body(mass, moment)
        # The seeded RNG is what makes different seeds produce different runs.
        self.chassis.position = (0.0, 3.0 + float(self.rng.uniform(0.0, 1.0)))
        self.chassis.velocity = (float(self.rng.uniform(4.0, 8.0)), 0.0)
        shape = pymunk.Poly.create_box(self.chassis, size)
        shape.friction = 0.8
        shape.elasticity = 0.2
        self.space.add(self.chassis, shape)

        self.step_count = 0
        self.fuel = cfg.fuel.capacity
        self.distance = 0.0
        self.end_reason = EndReason.RUNNING
        self._state = self._snapshot()

    # ------------------------------------------------------------------ #
    @property
    def state(self) -> SimState:
        return self._state

    def step(self, action: int | Action = Action.NONE) -> SimState:
        """Advance exactly one fixed timestep. No-op once the run has ended."""
        if self.end_reason != EndReason.RUNNING:
            return self._state
        cfg = self.config
        action = Action(action)

        self._apply_action(action)
        self._apply_drag()
        self.space.step(cfg.physics.dt)
        self.step_count += 1

        speed = math.hypot(*self.chassis.velocity)
        burn = cfg.fuel.base_burn + cfg.fuel.burn_per_speed * speed
        self.fuel = max(0.0, self.fuel - burn * cfg.physics.dt)
        self.distance = max(self.distance, float(self.chassis.position.x))

        if self.chassis.position.y < cfg.physics.kill_plane_y:
            self.end_reason = EndReason.OUT_OF_BOUNDS

        self._state = self._snapshot()
        return self._state

    # ------------------------------------------------------------------ #
    def _apply_action(self, action: Action) -> None:
        t = self.config.torque
        if action == Action.UP:
            self.chassis.torque = t.up_peak
        elif action == Action.DOWN:
            self.chassis.torque = -t.up_peak * t.down_peak_ratio
        elif action == Action.BOTH:
            self.chassis.angular_velocity *= t.both_damping_per_step
        # Action.NONE: free rotation, nothing applied

    def _apply_drag(self) -> None:
        """Linear drag on velocity; angular drag only if explicitly configured (default 0)."""
        p = self.config.physics
        b = self.chassis
        b.velocity = b.velocity * (1.0 - p.air_drag * p.dt)
        if p.angular_drag:
            b.angular_velocity *= 1.0 - p.angular_drag * p.dt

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
        )
