import math

import numpy as np
import pytest

from hillflip.sim.config import TerrainConfig, TricksConfig
from hillflip.sim.tricks import Trick, TrickCancelled, TrickDetector, TrickPerformed, wrap_angle

DT = 1.0 / 60.0
CFG = TricksConfig()


def det():
    return TrickDetector(CFG, DT)


def spin(d, thetas, angle=0.0, action=1, clearance=None):
    """Feed a rotation path (a key is held, so handsfree stays out of the way)."""
    events = []
    for i, th in enumerate(thetas):
        events += d.update(th, angle, action, (i + 1) * DT, clearance)
    return events


def path(*waypoints_deg, n=120):
    pts = [0.0]
    for deg in waypoints_deg:
        pts.append(math.radians(deg))
    return np.concatenate([np.linspace(a, b, n) for a, b in zip(pts, pts[1:], strict=False)])


def names(events):
    return [e.name for e in events if isinstance(e, TrickPerformed)]


def trick_names(d, air=2.0):
    return [t.name for t in d.tricks(air)]


# ---- flips ------------------------------------------------------------------ #
def test_frontflip_counts_at_330_degrees_hood_down_is_negative():
    d = det()
    assert names(spin(d, path(-329))) == []
    d = det()
    ev = spin(d, path(-331))
    assert names(ev) == ["frontflip"] and ev[0].points == CFG.pts_flip
    assert "front" in ev[0].detail


def test_backflip_is_hood_up_positive():
    d = det()
    assert names(spin(d, path(+340))) == ["backflip"]
    assert trick_names(d) == ["backflip"]


def test_double_flip_replaces_the_single_flip_it_extends():
    d = det()
    ev = spin(d, path(-700))
    assert names(ev) == ["frontflip", "double_flip"]  # live: single first, then the upgrade
    final = d.tricks(2.0)
    assert [t.name for t in final] == ["double_flip"]
    assert final[0].points == CFG.pts_double_flip


def test_three_flips_add_the_extra_flip_bonus():
    d = det()
    spin(d, path(-1070, n=300))
    (t,) = d.tricks(3.0)
    assert t.name == "double_flip"
    assert t.points == CFG.pts_double_flip + CFG.pts_extra_flip
    assert "x3" in t.detail


def test_alternate_flip_is_a_flip_followed_by_a_flip_the_other_way_in_one_jump():
    d = det()
    ev = spin(d, path(-360, -23))  # forward flip, then 337 degrees back
    assert names(ev) == ["frontflip", "backflip", "alternate_flip"]
    pts = {t.name: t.points for t in d.tricks(2.0)}
    assert pts["alternate_flip"] == CFG.pts_alternate_per_reversal
    assert sum(pts.values()) == CFG.pts_flip * 2 + CFG.pts_alternate_per_reversal


def test_a_flip_then_an_incomplete_reversal_is_not_alternate():
    d = det()
    spin(d, path(-360, -160))  # only 200 degrees back
    assert "alternate_flip" not in trick_names(d)


def test_small_wobbles_do_not_split_a_rotation_run():
    d = det()
    ev = spin(d, path(-200, -180, -360, n=60))  # a 20 degree wobble is under the 30 degree limit
    assert names(ev) == ["frontflip"]
    assert trick_names(d) == ["frontflip"]


def test_rotation_in_two_separate_directions_never_double_counts():
    d = det()
    spin(d, path(-200, 100, -360, n=80))
    assert "alternate_flip" not in trick_names(d)  # no run completed a flip before reversing


# ---- inverted hold ----------------------------------------------------------- #
def hold(d, steps, angle=math.pi):
    ev = []
    for i in range(steps):
        ev += d.update(0.0, angle, 1, (i + 1) * DT, None)
    return ev


def test_inverted_hold_needs_0_6_seconds_upside_down():
    d = det()
    assert hold(d, 34) == []
    assert [t.name for t in d.tricks(1.0)] == []
    d = det()
    ev = hold(d, 37)
    assert names(ev) == ["inverted_hold"]


def test_inverted_hold_scores_base_plus_ten_per_extra_tenth():
    d = det()
    hold(d, 62)  # 1.03 s
    (t,) = [t for t in d.tricks(1.1) if t.name == "inverted_hold"]
    assert t.points == CFG.pts_inverted_base + 4 * CFG.pts_inverted_per_0_1s


def test_inverted_window_is_plus_minus_45_degrees_of_upside_down():
    d = det()
    hold(d, 40, angle=math.pi + math.radians(40))
    assert "inverted_hold" in trick_names(d)
    d = det()
    hold(d, 40, angle=math.pi + math.radians(51))
    assert "inverted_hold" not in trick_names(d)


def test_two_separate_holds_each_score():
    d = det()
    hold(d, 40)
    hold(d, 5, angle=0.0)  # back upright
    hold(d, 40)
    holds = [t for t in d.tricks(2.0) if t.name == "inverted_hold"]
    assert len(holds) == 2


# ---- handsfree --------------------------------------------------------------- #
def test_handsfree_needs_a_full_second_in_the_air_with_no_keys():
    d = det()
    ev = []
    for i in range(70):
        ev += d.update(0.0, 0.0, 0, (i + 1) * DT, None)
    assert names(ev) == ["handsfree"]
    assert "handsfree" in trick_names(d, air=1.2)
    assert "handsfree" not in trick_names(d, air=0.8)  # too short


def test_pressing_a_key_cancels_pending_handsfree_and_voids_it():
    d = det()
    for i in range(65):
        d.update(0.0, 0.0, 0, (i + 1) * DT, None)
    ev = d.update(0.0, 0.0, 1, 66 * DT, None)
    assert ev == [TrickCancelled("handsfree")]
    assert "handsfree" not in trick_names(d, air=2.0)
    for i in range(70):  # releasing again does not bring it back
        d.update(0.0, 0.0, 0, (70 + i) * DT, None)
    assert "handsfree" not in trick_names(d, air=2.0)


def test_both_keys_count_as_a_key():
    d = det()
    d.update(0.0, 0.0, 3, DT, None)
    assert not d.handsfree_valid


# ---- close call -------------------------------------------------------------- #
def test_close_call_is_a_near_miss_not_a_touch():
    d = det()
    assert d.observe_clearance(0.20, CFG.close_call_air_m) == []
    assert d.observe_clearance(0.0, CFG.close_call_air_m) == []  # touching is a crash, not this
    assert names(d.observe_clearance(0.10, CFG.close_call_air_m)) == ["close_call"]
    assert d.observe_clearance(0.05, CFG.close_call_air_m) == []  # once per jump
    assert trick_names(d, air=0.5) == ["close_call"]


def test_landing_close_call_uses_the_tighter_threshold():
    d = det()
    assert d.observe_clearance(0.12, CFG.close_call_landing_m) == []
    assert names(d.observe_clearance(0.08, CFG.close_call_landing_m)) == ["close_call"]


# ---- slope match and gap jump (judged at touchdown) --------------------------- #
class StubTerrain:
    def __init__(self, height_fn):
        self.h = height_fn

    def height(self, x):
        return self.h(np.asarray(x, dtype=float)) if np.ndim(x) else float(self.h(np.float64(x)))


def finalize(d, terrain, air=1.0, x0=0.0, x1=20.0, angle=0.0, slope=0.0):
    return {t.name for t in d.finalize(air, terrain, TerrainConfig(), x0, x1, angle, slope)}


FLAT = StubTerrain(lambda x: np.zeros_like(x))


def test_slope_match_needs_a_descent_over_15_degrees_matched_within_10():
    slope = -math.tan(math.radians(25))
    assert "slope_match" in finalize(det(), FLAT, angle=math.atan(slope) + 0.05, slope=slope)
    assert "slope_match" not in finalize(det(), FLAT, angle=math.atan(slope) + 0.4, slope=slope)
    shallow = -math.tan(math.radians(10))
    assert "slope_match" not in finalize(det(), FLAT, angle=math.atan(shallow), slope=shallow)
    assert "slope_match" not in finalize(det(), FLAT, air=0.3, angle=math.atan(slope), slope=slope)
    uphill = math.tan(math.radians(25))
    assert "slope_match" not in finalize(det(), FLAT, angle=math.atan(uphill), slope=uphill)


def test_gap_jump_needs_a_deep_wide_valley_under_the_flight_line():
    def valley(depth, x_from, x_to):
        return StubTerrain(lambda x: np.where((x >= x_from) & (x <= x_to), -depth, 0.0))

    assert "gap_jump" in finalize(det(), valley(4.0, 10, 25), x0=5, x1=30)
    assert "gap_jump" not in finalize(det(), valley(2.0, 10, 25), x0=5, x1=30)  # too shallow
    assert "gap_jump" not in finalize(det(), valley(4.0, 10, 15), x0=5, x1=30)  # too narrow (5 m)
    assert "gap_jump" not in finalize(det(), FLAT, x0=5, x1=30)  # nothing below you
    assert "gap_jump" not in finalize(det(), valley(4.0, 10, 25), x0=5, x1=9)  # didn't span it


def test_wrap_angle():
    assert abs(wrap_angle(3 * math.pi)) == pytest.approx(math.pi)
    assert wrap_angle(0.3) == pytest.approx(0.3)
    assert wrap_angle(-4.0) == pytest.approx(-4.0 + 2 * math.pi)


def test_trick_is_a_value_object():
    assert Trick("frontflip", 100.0) == Trick("frontflip", 100.0, "")
