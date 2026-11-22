"""Tilt torque model: the deliberately finicky feel (SDS 4.1, 4.2).

Everything here is deterministic. There is no random noise: the volatility comes from
mechanics the player can learn.

  * tilt-UP is smooth: slow ramp to a modest peak, no overshoot.
  * tilt-DOWN is volatile: a much higher peak, a fast ramp and a torque spike on key
    press that decays, so a tap nudges and a hold spins hard.
  * releasing either key lets its torque fall away quickly (``release_s``).
  * BOTH keys apply no tilt torque (the world applies active angular damping instead),
    NONE leaves the car free to spin on its momentum.

The ramp state is exposed so the AI can observe it (``SimState.tilt_up/tilt_down``).
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import TorqueConfig
from .state import Action


def _approach(value: float, target: float, step: float) -> float:
    if value < target:
        return min(value + step, target)
    return max(value - step, target)


@dataclass
class TiltController:
    cfg: TorqueConfig
    up: float = 0.0  # ramp level 0..1
    down: float = 0.0  # ramp level 0..1
    overshoot: float = 0.0  # extra tilt-down level from the press spike
    _prev: Action = Action.NONE

    @property
    def down_effective(self) -> float:
        return self.down + self.overshoot

    def update(self, action: Action, dt: float) -> float:
        """Advance the ramps one step. Returns signed unscaled torque (N*m, + = hood up)."""
        c = self.cfg
        up_held = action == Action.UP
        down_held = action == Action.DOWN

        self.up = _approach(self.up, 1.0 if up_held else 0.0,
                            dt / (c.up_ramp_s if up_held else c.release_s))
        self.down = _approach(self.down, 1.0 if down_held else 0.0,
                              dt / (c.down_ramp_s if down_held else c.release_s))

        if down_held:
            if self._prev != Action.DOWN:
                self.overshoot = c.down_overshoot  # spike on key press
            else:
                decay = c.down_overshoot * dt / c.overshoot_decay_s
                self.overshoot = max(0.0, self.overshoot - decay)
        else:
            self.overshoot = 0.0
        self._prev = action

        return c.up_peak * self.up - c.up_peak * c.down_peak_ratio * self.down_effective
