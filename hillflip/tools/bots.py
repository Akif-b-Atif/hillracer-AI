"""Simple scripted drivers, for tests, fairness checks and baselines (not the RL agent).

``LevelBot`` does what a careful player does: do nothing on the ground, and in the air steer
the car to land level with the slope below it. It never attempts tricks, so it measures how
survivable the terrain and car are for an attentive but unambitious driver.
"""

from __future__ import annotations

import math

from hillflip.sim.state import Action
from hillflip.sim.tricks import wrap_angle

BRAKE_K = 7.5  # rad/s of spin that the "both keys" brake removes per radian of travel


class LevelBot:
    def __init__(self, tol: float = 0.10, spin_tol: float = 0.4, lookahead_s: float = 0.5,
                 brake_band: float = 0.35) -> None:
        self.tol = tol
        self.brake_band = brake_band  # wide enough that braking does not chatter with pushing
        self.spin_tol = spin_tol
        self.lookahead_s = lookahead_s

    def act(self, world) -> int:
        s = world.state
        if s.front_contact or s.rear_contact:
            return Action.NONE
        target = math.atan(world.terrain.slope(s.x + self.lookahead_s * max(s.vx, 0.0)))
        err = wrap_angle(s.angle - target)  # positive: hood too high
        stop_err = err + s.omega / BRAKE_K  # where the car ends up if we brake now
        if abs(stop_err) <= self.brake_band and abs(s.omega) > self.spin_tol:
            return Action.BOTH
        if abs(err) <= self.tol and abs(s.omega) <= self.spin_tol:
            return Action.NONE
        return Action.DOWN if stop_err > 0 else Action.UP


def run_bot(world, bot, max_seconds: float = 60.0):
    steps = int(max_seconds / world.config.physics.dt)
    for _ in range(steps):
        if world.step(bot.act(world)).done:
            break
    return world


class FlipBot:
    """Does ``rotations`` full flips in the air (negative = hood-down front flips), then lands
    level, like a player going for a trick. Uses the sim's own jump state (``rot_acc``), so it
    exercises exactly what the AI will observe."""

    def __init__(self, rotations: int = -1, tol: float = 0.15, brake_band: float = 0.35) -> None:
        self.target = rotations * 2.0 * math.pi
        self.tol = tol
        self.brake_band = brake_band
        self._level = LevelBot(tol=0.10)
        self._done = False

    def act(self, world) -> int:
        s = world.state
        if s.front_contact or s.rear_contact or s.air_time <= 0.0:
            return Action.NONE
        remaining = s.rot_acc - self.target  # > 0: still needs hood-down rotation (if target < 0)
        stop = remaining + s.omega / BRAKE_K  # where the car ends up if we brake now
        if not self._done and abs(remaining) <= self.tol and abs(s.omega) <= 0.4:
            self._done = True
        if self._done:
            return self._level.act(world)
        if abs(stop) <= self.brake_band and abs(s.omega) > 0.4:
            return Action.BOTH
        return Action.DOWN if stop > 0 else Action.UP
