"""Trick detection (SDS 5.2). Pure logic: fed rotation, orientation, keys and clearance.

One ``TrickDetector`` lives for one jump. Live ``update`` calls return events as tricks
happen (for popups); ``tricks()`` returns the full provisional list at any time, and
``finalize`` adds the tricks that can only be judged at touchdown (slope match, gap jump).
Points are only banked by the caller if the landing is survived.

Rotation model: ``theta`` is the accumulated chassis rotation this jump (hood-up positive).
A *run* is rotation in one direction; it ends when the car retreats more than
``flip_reversal_deg`` from its extreme. A run of length L completes
``floor((L + 360 - flip_threshold) / 360)`` flips, so the first flip counts at 330 deg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .config import TerrainConfig, TricksConfig

TRICK_LABELS = {
    "frontflip": "FRONT FLIP",
    "backflip": "BACK FLIP",
    "double_flip": "DOUBLE FLIP",
    "alternate_flip": "ALTERNATE FLIP",
    "inverted_hold": "INVERTED HOLD",
    "handsfree": "HANDSFREE",
    "close_call": "CLOSE CALL",
    "slope_match": "SLOPE MATCH",
    "gap_jump": "GAP JUMP",
}


@dataclass(frozen=True)
class Trick:
    name: str
    points: float
    detail: str = ""


@dataclass(frozen=True)
class TrickPerformed:  # live event: a trick was just detected (not yet banked)
    name: str
    points: float
    detail: str = ""


@dataclass(frozen=True)
class TrickCancelled:  # live event: a pending trick was voided (e.g. handsfree broken)
    name: str


def wrap_angle(a: float) -> float:
    """Wrap to (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class _Run:
    direction: int  # +1 hood-up (backflip), -1 hood-down (frontflip)
    start: float
    extreme: float
    flips: int = 0

    @property
    def length(self) -> float:
        return abs(self.extreme - self.start)


@dataclass
class TrickDetector:
    cfg: TricksConfig
    dt: float
    runs: list[_Run] = field(default_factory=list)  # finished runs
    run: _Run | None = None
    reversals: int = 0
    inv_streak: float = 0.0
    holds: list[float] = field(default_factory=list)  # finished holds (>= min length)
    inv_announced: bool = False
    keys_used: bool = False
    handsfree_announced: bool = False
    close_call: bool = False
    _announced_alt: set[int] = field(default_factory=set)

    def reset(self) -> None:
        self.__dict__.update(TrickDetector(self.cfg, self.dt).__dict__)

    # ---- live updates ---------------------------------------------------- #
    def update(self, theta: float, angle: float, action: int, airtime: float,
               clearance: float | None) -> list:
        events: list = []
        cfg = self.cfg
        self._update_rotation(theta, events)

        # inverted hold: world-upside-down within the window, continuously
        inverted = abs(wrap_angle(angle - math.pi)) <= math.radians(cfg.inverted_window_deg)
        if inverted:
            self.inv_streak += self.dt
            if self.inv_streak >= cfg.inverted_min_s and not self.inv_announced:
                self.inv_announced = True
                events.append(TrickPerformed("inverted_hold", cfg.pts_inverted_base))
        else:
            self._end_hold()

        # handsfree: no key touched for the whole jump
        if action != 0:
            self.keys_used = True
            if self.handsfree_announced:
                self.handsfree_announced = False
                events.append(TrickCancelled("handsfree"))
        elif (not self.keys_used and airtime >= cfg.handsfree_min_air_s
              and not self.handsfree_announced):
            self.handsfree_announced = True
            events.append(TrickPerformed("handsfree", cfg.pts_handsfree))

        if clearance is not None:
            events.extend(self.observe_clearance(clearance, cfg.close_call_air_m))
        return events

    def observe_clearance(self, clearance: float, threshold: float) -> list:
        """A hull part passed close to the ground without touching it."""
        if not self.close_call and 0.0 < clearance < threshold:
            self.close_call = True
            return [TrickPerformed("close_call", self.cfg.pts_close_call)]
        return []

    def _update_rotation(self, theta: float, events: list) -> None:
        cfg = self.cfg
        hyst = math.radians(cfg.flip_reversal_deg)
        if self.run is None:
            if abs(theta) >= hyst:
                self.run = _Run(1 if theta > 0 else -1, 0.0, theta)
            else:
                return
        r = self.run
        if (theta - r.extreme) * r.direction > 0:
            r.extreme = theta
        elif (r.extreme - theta) * r.direction > hyst:
            self.runs.append(r)
            r = self.run = _Run(-r.direction, r.extreme, theta)
        n = int((r.length + math.radians(360.0 - cfg.flip_threshold_deg)) // (2.0 * math.pi))
        if n > r.flips:
            r.flips = n
            name, pts = self._flip_trick(r)
            events.append(TrickPerformed(name, pts, self._flip_detail(r)))
            prev = self.runs[-1] if self.runs else None
            idx = len(self.runs)
            if n == 1 and prev is not None and prev.flips >= 1 and idx not in self._announced_alt:
                self._announced_alt.add(idx)
                self.reversals += 1
                events.append(TrickPerformed("alternate_flip", cfg.pts_alternate_per_reversal))

    def _end_hold(self) -> None:
        if self.inv_streak >= self.cfg.inverted_min_s:
            self.holds.append(self.inv_streak)
        self.inv_streak = 0.0
        self.inv_announced = False

    # ---- results --------------------------------------------------------- #
    def _flip_trick(self, r: _Run) -> tuple[str, float]:
        c = self.cfg
        if r.flips == 1:
            return ("frontflip" if r.direction < 0 else "backflip"), c.pts_flip
        return "double_flip", c.pts_double_flip + c.pts_extra_flip * (r.flips - 2)

    @staticmethod
    def _flip_detail(r: _Run) -> str:
        side = "front" if r.direction < 0 else "back"
        return f"{side} x{r.flips}" if r.flips > 1 else side

    def _hold_points(self, length: float) -> float:
        c = self.cfg
        extra = int(max(length - c.inverted_min_s, 0.0) / 0.1 + 1e-9)
        return c.pts_inverted_base + c.pts_inverted_per_0_1s * extra

    @property
    def handsfree_valid(self) -> bool:
        return not self.keys_used

    def tricks(self, airtime: float) -> list[Trick]:
        """Everything detected so far, as it would bank if the jump ended now."""
        c = self.cfg
        out: list[Trick] = []
        all_runs = [*self.runs, *([self.run] if self.run else [])]
        for i, r in enumerate(all_runs):
            if r.flips >= 1:
                name, pts = self._flip_trick(r)
                out.append(Trick(name, pts, self._flip_detail(r)))
                prev = all_runs[i - 1] if i > 0 else None
                if r.flips >= 1 and prev is not None and prev.flips >= 1:
                    out.append(Trick("alternate_flip", c.pts_alternate_per_reversal))
        holds = list(self.holds)
        if self.inv_streak >= c.inverted_min_s:
            holds.append(self.inv_streak)
        for h in holds:
            out.append(Trick("inverted_hold", self._hold_points(h), f"{h:.1f} s"))
        if not self.keys_used and airtime >= c.handsfree_min_air_s:
            out.append(Trick("handsfree", c.pts_handsfree))
        if self.close_call:
            out.append(Trick("close_call", c.pts_close_call))
        return out

    def pending_points(self, airtime: float) -> float:
        return sum(t.points for t in self.tricks(airtime))

    def finalize(self, airtime: float, terrain, terrain_cfg: TerrainConfig, takeoff_x: float,
                 landing_x: float, landing_angle: float, landing_slope: float) -> list[Trick]:
        """Tricks banked at touchdown: everything live, plus slope match and gap jump."""
        c = self.cfg
        out = self.tricks(airtime)
        err = abs(wrap_angle(landing_angle - math.atan(landing_slope)))
        if (err <= math.radians(c.slope_match_tol_deg)
                and landing_slope <= -math.tan(math.radians(c.slope_match_min_descent_deg))
                and airtime >= c.slope_match_min_air_s):
            out.append(Trick("slope_match", c.pts_slope_match))
        if self._cleared_gap(terrain, terrain_cfg, takeoff_x, landing_x):
            out.append(Trick("gap_jump", c.pts_gap_jump))
        return out

    @staticmethod
    def _cleared_gap(terrain, tcfg: TerrainConfig, x0: float, x1: float) -> bool:
        """Terrain more than ``gap_min_depth_m`` below the takeoff-to-landing line over a
        contiguous span of at least ``gap_min_width_m`` (SDS 5.2)."""
        if x1 - x0 < tcfg.gap_min_width_m:
            return False
        step = 0.5
        xs = np.arange(x0, x1 + 1e-9, step)
        y0, y1 = float(terrain.height(x0)), float(terrain.height(x1))
        line = y0 + (y1 - y0) * (xs - x0) / (x1 - x0)
        deep = (line - np.asarray(terrain.height(xs))) >= tcfg.gap_min_depth_m
        best = run = 0
        for d in deep:
            run = run + 1 if d else 0
            best = max(best, run)
        return best * step >= tcfg.gap_min_width_m
