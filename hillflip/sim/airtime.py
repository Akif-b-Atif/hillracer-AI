"""Airborne tracking and jump lifecycle (SDS 5.1).

A jump begins when both wheels have been off the ground for ``airborne_debounce_steps``
consecutive steps, and ends at first wheel contact. A landing then has a short settle
window: it only counts (grade, banking) if no hull part touches the ground inside that
window, so "landing, then rolling over onto the roof" banks nothing. If the car bounces
back into the air during the window, the landing is finalized and a new jump starts.

The tracker never affects the physics; it only reads per-step information.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from .config import SimConfig
from .events import JumpEnded, JumpStarted
from .landing import grade_landing
from .scoring import crashed_jump, hang_points, score_jump
from .tricks import TrickDetector, wrap_angle


class Phase(Enum):
    GROUND = 0
    AIR = 1
    LANDING = 2


@dataclass(frozen=True)
class StepInfo:
    step: int
    front: bool  # wheel contacts after this step
    rear: bool
    fatal: bool  # a hull part touched terrain
    angle: float  # chassis angle (rad)
    x: float
    vy: float
    action: int
    clearance: float | None  # closest hull-to-ground distance (only supplied when needed)
    vx: float = 0.0


@dataclass
class _Jump:
    takeoff_x: float
    air_steps: int
    theta: float


@dataclass
class _Landing:
    first_step: int
    second_step: int | None
    td_angle: float
    td_vy: float
    td_vx: float
    td_x: float
    min_clear: float
    bounce: int = 0


class AirTracker:
    def __init__(self, cfg: SimConfig, terrain) -> None:
        self.cfg = cfg
        self.terrain = terrain
        self.dt = cfg.physics.dt
        self.detector = TrickDetector(cfg.tricks, self.dt)
        self.phase = Phase.GROUND
        self._jump: _Jump | None = None
        self._landing: _Landing | None = None
        self._cand = 0
        self._cand_theta = 0.0
        self._cand_keys = False
        self._last_angle: float | None = None
        self._last_vy = 0.0
        self._last_vx = 0.0
        self._ground_x = 0.0
        self._settle_steps = max(1, round(cfg.landing.settle_s / self.dt))
        self._debounce = cfg.tricks.airborne_debounce_steps

    # ---- readouts for the state / AI -------------------------------------- #
    @property
    def needs_clearance(self) -> bool:
        return self.phase is not Phase.GROUND

    @property
    def air_time(self) -> float:
        return self._jump.air_steps * self.dt if self.phase is Phase.AIR and self._jump else 0.0

    @property
    def rot_acc(self) -> float:
        return self._jump.theta if self.phase is Phase.AIR and self._jump else 0.0

    @property
    def inverted_s(self) -> float:
        return self.detector.inv_streak if self.phase is Phase.AIR else 0.0

    @property
    def handsfree(self) -> bool:
        return self.phase is Phase.AIR and self.detector.handsfree_valid

    @property
    def pending_points(self) -> float:
        if self.phase is Phase.GROUND or self._jump is None:
            return 0.0
        air = self._jump.air_steps * self.dt
        return self.detector.pending_points(air) + hang_points(air, self.cfg.scoring)

    # ---- per-step update --------------------------------------------------- #
    def update(self, i: StepInfo) -> list:
        events: list = []
        grounded = i.front or i.rear
        dtheta = 0.0 if self._last_angle is None else wrap_angle(i.angle - self._last_angle)

        if self.phase is Phase.GROUND:
            self._on_ground(i, grounded, dtheta, events)
        elif self.phase is Phase.AIR:
            self._in_air(i, grounded, dtheta, events)
        else:
            self._landing_step(i, grounded, events)

        if grounded:
            self._ground_x = i.x
        self._last_angle = i.angle
        self._last_vy = i.vy
        self._last_vx = i.vx
        return events

    def _on_ground(self, i: StepInfo, grounded: bool, dtheta: float, events: list) -> None:
        if grounded or i.fatal:
            self._cand = 0
            self._cand_theta = 0.0
            self._cand_keys = False
            return
        self._cand += 1
        self._cand_theta += dtheta
        self._cand_keys = self._cand_keys or i.action != 0
        if self._cand >= self._debounce:
            self._jump = _Jump(self._ground_x, self._cand, self._cand_theta)
            self.detector.reset()
            self.detector.keys_used = self._cand_keys
            self.phase = Phase.AIR
            self._cand = 0
            events.append(JumpStarted(i.step))
            events.extend(self._detect(i))

    def _detect(self, i: StepInfo) -> list:
        j = self._jump
        return self.detector.update(j.theta, i.angle, i.action, j.air_steps * self.dt, i.clearance)

    def _in_air(self, i: StepInfo, grounded: bool, dtheta: float, events: list) -> None:
        if i.fatal:
            self._end_crash(events)
            return
        if grounded:
            tc = self.cfg.tricks
            clear = i.clearance if i.clearance is not None else math.inf
            self._landing = _Landing(
                first_step=i.step,
                second_step=i.step if (i.front and i.rear) else None,
                td_angle=self._last_angle if self._last_angle is not None else i.angle,
                td_vy=self._last_vy,
                td_vx=self._last_vx,
                td_x=i.x,
                min_clear=clear,
            )
            self.phase = Phase.LANDING
            if i.clearance is not None:
                events.extend(self.detector.observe_clearance(i.clearance, tc.close_call_landing_m))
            return
        j = self._jump
        j.air_steps += 1
        j.theta += dtheta
        events.extend(self._detect(i))

    def _landing_step(self, i: StepInfo, grounded: bool, events: list) -> None:
        L = self._landing
        if i.fatal:
            self._end_crash(events)
            return
        if i.clearance is not None:
            L.min_clear = min(L.min_clear, i.clearance)
            events.extend(
                self.detector.observe_clearance(i.clearance, self.cfg.tricks.close_call_landing_m)
            )
        if i.front and i.rear and L.second_step is None:
            L.second_step = i.step
        L.bounce = 0 if grounded else L.bounce + 1
        if L.bounce >= self._debounce:
            self._finalize(events)
            self.phase = Phase.GROUND
            self._cand, self._cand_theta, self._cand_keys = L.bounce, 0.0, i.action != 0
        elif i.step - L.first_step >= self._settle_steps:
            self._finalize(events)
            self.phase = Phase.GROUND
            self._cand = 0

    # ---- ending a jump ------------------------------------------------------ #
    def _finalize(self, events: list) -> None:
        j, L, cfg = self._jump, self._landing, self.cfg
        airtime = j.air_steps * self.dt
        gap_s = math.inf if L.second_step is None else (L.second_step - L.first_step) * self.dt
        slope = float(self.terrain.slope(L.td_x))
        err = wrap_angle(L.td_angle - math.atan(slope))
        # Speed into the ground: velocity component along the slope normal.
        into = -(L.td_vy - slope * L.td_vx) / math.sqrt(1.0 + slope * slope)
        landing = grade_landing(cfg.landing, err, gap_s, max(into, 0.0), L.min_clear)
        tricks = self.detector.finalize(
            airtime, self.terrain, cfg.terrain, j.takeoff_x, L.td_x, L.td_angle, slope
        )
        if airtime >= cfg.landing.min_grade_air_s or tricks:
            events.append(JumpEnded(score_jump(tricks, landing, airtime, cfg.scoring)))
        self._jump = self._landing = None

    def _end_crash(self, events: list) -> None:
        j, cfg = self._jump, self.cfg
        airtime = j.air_steps * self.dt
        tricks = self.detector.tricks(airtime)
        if airtime >= cfg.landing.min_grade_air_s or tricks:
            events.append(JumpEnded(crashed_jump(tricks, airtime, cfg.scoring)))
        self._jump = self._landing = None
        self.phase = Phase.GROUND
        self._cand = 0
