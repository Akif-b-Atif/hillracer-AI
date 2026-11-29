"""Events the simulation emits each step (for HUD popups, replays and analysis).

They never feed back into the simulation, so they cannot affect determinism.
"""

from __future__ import annotations

from dataclasses import dataclass

from .scoring import JumpResult
from .tricks import TrickCancelled, TrickPerformed


@dataclass(frozen=True)
class JumpStarted:
    step: int


@dataclass(frozen=True)
class JumpEnded:
    result: JumpResult


Event = JumpStarted | TrickPerformed | TrickCancelled | JumpEnded
