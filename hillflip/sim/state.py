"""Action space and the immutable per-step state snapshot (SDS 4.1, 2.3)."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from enum import IntEnum


class Action(IntEnum):
    """4 discrete actions, identical for humans and the AI."""

    NONE = 0  # free rotation, momentum conserved; only state that earns handsfree
    UP = 1  # tilt hood up
    DOWN = 2  # tilt hood down
    BOTH = 3  # active angular damping


class EndReason(IntEnum):
    RUNNING = 0
    DEATH_BODY = 1
    STALL = 2
    OUT_OF_BOUNDS = 3


def keys_to_action(up: bool, down: bool) -> Action:
    """Shared by keyboard input and any agent that thinks in key states."""
    return Action((1 if up else 0) | (2 if down else 0))


@dataclass(frozen=True)
class SimState:
    step: int
    time: float
    x: float
    y: float
    angle: float
    vx: float
    vy: float
    omega: float
    fuel: float
    distance: float
    end_reason: EndReason = EndReason.RUNNING
    front_contact: bool = False
    rear_contact: bool = False
    tilt_up: float = 0.0  # tilt-up torque level, 0..1 (ramp state)
    tilt_down: float = 0.0  # tilt-down level incl. press overshoot, 0..1+
    # Jump state (M4): what the AI will observe about the current jump
    air_time: float = 0.0  # seconds in the current jump (0 when on the ground)
    rot_acc: float = 0.0  # accumulated rotation this jump, rad (hood-down is negative)
    inverted_s: float = 0.0  # current continuous time upside down
    pending_points: float = 0.0  # base trick points detected so far this jump
    total_style: float = 0.0  # style points banked this run
    handsfree: bool = False  # in the air and no key touched yet
    jumps: int = 0  # jumps banked this run

    @property
    def done(self) -> bool:
        return self.end_reason != EndReason.RUNNING

    def to_bytes(self) -> bytes:
        """Exact float64 bytes. Used for bit-identical determinism checks."""
        return struct.pack(
            "<qdddddddddbbbdddddddbq",
            self.step,
            self.time,
            self.x,
            self.y,
            self.angle,
            self.vx,
            self.vy,
            self.omega,
            self.fuel,
            self.distance,
            int(self.end_reason),
            int(self.front_contact),
            int(self.rear_contact),
            self.tilt_up,
            self.tilt_down,
            self.air_time,
            self.rot_acc,
            self.inverted_s,
            self.pending_points,
            self.total_style,
            int(self.handsfree),
            self.jumps,
        )

    def digest(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()
