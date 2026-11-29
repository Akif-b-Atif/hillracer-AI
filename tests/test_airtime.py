import math

import numpy as np
import pytest

from hillflip.sim.airtime import AirTracker, Phase, StepInfo
from hillflip.sim.config import SimConfig, TerrainConfig
from hillflip.sim.events import JumpEnded, JumpStarted
from hillflip.sim.tricks import TrickPerformed, wrap_angle

DT = 1.0 / 60.0


class FlatTerrain:
    cfg = TerrainConfig()

    def height(self, x):
        return np.zeros_like(x, dtype=float) if np.ndim(x) else 0.0

    def slope(self, x):
        return 0.0


class Harness:
    """Drives an AirTracker with scripted per-step information."""

    def __init__(self):
        self.t = AirTracker(SimConfig(), FlatTerrain())
        self.step = 0
        self.events = []

    def feed(self, n, front=True, rear=True, fatal=False, angle=0.0, vy=0.0, action=0,
             clearance=None, angle_per_step=0.0):
        out = []
        for _ in range(n):
            self.step += 1
            ang = angle + angle_per_step * self.step
            out += self.t.update(StepInfo(self.step, front, rear, fatal, ang, 0.0, vy, action,
                                          clearance))
        self.events += out
        return out

    def air(self, n, **kw):
        return self.feed(n, front=False, rear=False, **kw)

    def kinds(self):
        return [type(e).__name__ for e in self.events]

    def ended(self):
        return [e.result for e in self.events if isinstance(e, JumpEnded)]


def test_a_jump_starts_only_after_three_airborne_steps():
    h = Harness()
    h.feed(5)
    h.air(2)
    h.feed(3)  # touched down again before the debounce: just a bump
    assert JumpStarted not in {type(e) for e in h.events}
    h.air(3)
    assert h.kinds().count("JumpStarted") == 1 and h.t.phase is Phase.AIR


def test_air_time_counts_every_airborne_step():
    h = Harness()
    h.feed(3)
    h.air(30)
    assert h.t.air_time == pytest.approx(30 * DT)


def test_rotation_accumulates_continuously_across_the_plus_minus_pi_boundary():
    h = Harness()
    h.feed(3)
    for k in range(1, 31):  # +0.5 rad per step, angle reported already wrapped
        h.air(1, angle=wrap_angle(0.5 * k))
    assert h.t.rot_acc == pytest.approx(15.0, abs=0.01)
    assert h.t.pending_points >= 0.0


def test_a_clean_landing_is_graded_and_banked_after_the_settle_window():
    h = Harness()
    h.feed(5)
    h.air(40, vy=-5.0)
    assert h.ended() == []
    h.feed(1, vy=0.0)  # touchdown
    assert h.t.phase is Phase.LANDING and h.ended() == []
    h.feed(30)  # settle window passes
    (r,) = h.ended()
    assert r.banked and r.grade == "S"  # level, both wheels together, soft
    assert r.airtime == pytest.approx(40 * DT)
    assert h.t.phase is Phase.GROUND


def test_hull_contact_in_the_air_is_a_crash_that_banks_nothing():
    h = Harness()
    h.feed(3)
    h.air(40, action=1)
    h.air(1, fatal=True)
    (r,) = h.ended()
    assert not r.banked and r.grade == "CRASH" and r.style == 0.0


def test_landing_then_hitting_the_hull_inside_the_window_voids_the_landing():
    h = Harness()
    h.feed(3)
    h.air(40)
    h.feed(5)  # wheels down...
    h.feed(1, fatal=True)  # ...then the roof comes over
    (r,) = h.ended()
    assert not r.banked and r.grade == "CRASH"


def test_bouncing_back_into_the_air_finalizes_the_landing_and_starts_a_new_jump():
    h = Harness()
    h.feed(3)
    h.air(40, vy=-4.0)
    h.feed(2)  # touchdown, then bounce
    h.air(4)
    h.air(10)
    assert h.kinds().count("JumpEnded") == 1  # first landing finalized by the bounce
    assert h.kinds().count("JumpStarted") == 2  # and the bounce is its own jump
    assert h.t.phase is Phase.AIR


def test_tiny_hops_with_no_tricks_are_not_reported():
    h = Harness()
    h.feed(3)
    h.air(8)  # 0.13 s: a bump, not a jump worth grading
    h.feed(40)
    assert h.ended() == []


def test_wheels_landing_together_beats_wheels_landing_apart():
    together, apart = Harness(), Harness()
    for h in (together, apart):
        h.feed(3)
        h.air(40, vy=-5.0)
    together.feed(1)
    together.feed(30)
    apart.feed(1, front=True, rear=False)
    apart.feed(3, front=True, rear=False)
    apart.feed(1)  # rear arrives 0.067 s after the front
    apart.feed(30)
    assert together.ended()[0].grade == "S"
    assert apart.ended()[0].grade == "A"  # 0.067 s apart is outside the S window


def test_a_wheel_that_never_lands_inside_the_window_costs_the_top_grades():
    h = Harness()
    h.feed(3)
    h.air(40, vy=-5.0)
    h.feed(40, front=True, rear=False)
    assert h.ended()[0].grade in {"B", "C", "F"}


def test_a_hands_off_jump_banks_handsfree():
    h = Harness()
    h.feed(3)
    h.air(80)
    h.feed(40)
    (r,) = h.ended()
    assert "handsfree" in [t.name for t in r.tricks]


def test_a_key_pressed_while_still_debouncing_counts_against_handsfree():
    h = Harness()
    h.feed(3)
    h.air(1, action=1)
    h.air(80)
    h.feed(40)
    (r,) = h.ended()
    assert "handsfree" not in [t.name for t in r.tricks]


def test_live_trick_events_arrive_while_still_in_the_air():
    h = Harness()
    h.feed(3)
    got = []
    for k in range(1, 130):
        got += [e for e in h.air(1, angle=-0.06 * k, action=1) if isinstance(e, TrickPerformed)]
    assert [e.name for e in got] == ["frontflip"]
    assert h.t.phase is Phase.AIR  # still airborne: the event came before landing


def test_clearance_is_only_requested_when_it_could_matter():
    h = Harness()
    assert not h.t.needs_clearance
    h.feed(3)
    h.air(5)
    assert h.t.needs_clearance
    h.feed(1)
    assert h.t.needs_clearance  # landing window
    h.feed(40)
    assert not h.t.needs_clearance


def test_close_call_during_the_jump_is_detected_from_clearance():
    h = Harness()
    h.feed(3)
    h.air(30, action=1, clearance=1.0)
    ev = h.air(1, action=1, clearance=0.1)
    assert [e.name for e in ev if isinstance(e, TrickPerformed)] == ["close_call"]


def test_readouts_reset_when_back_on_the_ground():
    h = Harness()
    h.feed(3)
    h.air(60)
    h.feed(40)
    assert (h.t.air_time, h.t.rot_acc, h.t.inverted_s, h.t.pending_points) == (0.0, 0.0, 0.0, 0.0)
    assert not h.t.handsfree


def test_angle_error_is_measured_against_the_slope_not_the_horizon():
    class Hill(FlatTerrain):
        def slope(self, x):
            return math.tan(math.radians(20))

    h = Harness()
    h.t.terrain = Hill()
    h.feed(3)
    h.air(40, vy=-4.0, angle=math.radians(20))
    h.feed(1, angle=math.radians(20))
    h.feed(30, angle=math.radians(20))
    assert h.ended()[0].landing.angle_error_deg < 1.0
