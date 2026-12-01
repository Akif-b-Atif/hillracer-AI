import math

import pytest

from hillflip.sim.config import LandingConfig, ScoringConfig
from hillflip.sim.landing import GRADES, grade_landing, upgrade
from hillflip.sim.scoring import (
    ScoreBook,
    air_factor,
    crashed_jump,
    fuel_gain,
    hang_points,
    score_jump,
    style_points,
)
from hillflip.sim.tricks import Trick

L = LandingConfig()
S = ScoringConfig()


def grade(angle_deg=0.0, gap=0.0, vy=5.0, clearance=0.4):
    """``vy`` is the impact speed into the ground (m/s)."""
    return grade_landing(L, math.radians(angle_deg), gap, vy, clearance)


# ---- landing grades (SDS 6.1) ------------------------------------------------- #
def test_perfect_landing_is_S_and_doubles_style():
    g = grade(angle_deg=4, gap=0.01, vy=6)
    assert g.grade == "S" and g.multiplier == 2.0


@pytest.mark.parametrize(
    "kwargs, expected, mult",
    [
        (dict(angle_deg=12, gap=0.05), "A", 1.5),
        (dict(angle_deg=5, gap=0.05), "A", 1.5),  # wheels not quite together: not S
        (dict(angle_deg=20, gap=0.2), "B", 1.0),
        (dict(angle_deg=30, gap=0.2), "C", 0.75),
        (dict(angle_deg=40, gap=0.2), "F", 0.5),
    ],
)
def test_grade_bands(kwargs, expected, mult):
    g = grade(**kwargs)
    assert (g.grade, g.multiplier) == (expected, mult)


def test_S_needs_a_soft_touchdown():
    assert grade(angle_deg=2, gap=0.0, vy=L.s_max_impact_speed + 1).grade == "A"


def test_hard_impact_or_scraping_the_hull_is_F_however_clean_the_angle():
    assert grade(angle_deg=0, gap=0, vy=L.hard_impact_speed + 0.5).grade == "F"
    assert grade(angle_deg=0, gap=0, clearance=L.f_clearance_m - 0.02).grade == "F"


def test_a_wheel_that_never_touches_down_cannot_be_S_or_A():
    assert grade(angle_deg=2, gap=math.inf).grade == "B"


def test_upgrade_moves_one_tier_and_stops_at_S():
    assert upgrade("F") == "C" and upgrade("A") == "S" and upgrade("S") == "S"
    assert GRADES[0] == "F" and GRADES[-1] == "S"


# ---- style and fuel (SDS 6.2, 6.3) ---------------------------------------------- #
def test_air_factor_grows_with_airtime_up_to_a_cap():
    assert air_factor(0.0, S) == 1.0
    assert air_factor(2.0, S) == pytest.approx(1.0 + S.air_coeff * 2.0**S.air_exponent)
    assert air_factor(8.0, S) > air_factor(4.0, S) > air_factor(2.0, S)
    assert air_factor(S.air_cap_s, S) == air_factor(S.air_cap_s + 10.0, S)


def test_with_exponent_above_one_long_flights_pay_disproportionately():
    """M4.1: the high-speed loop. Doubling the airtime more than doubles the air bonus."""
    assert S.air_exponent > 1.0
    assert (air_factor(8.0, S) - 1.0) > 2.0 * (air_factor(4.0, S) - 1.0)


def test_diminishing_returns_come_back_with_an_exponent_below_one():
    soft = ScoringConfig(air_exponent=0.8)
    late = air_factor(5.0, soft) - air_factor(4.0, soft)
    early = air_factor(2.0, soft) - air_factor(1.0, soft)
    assert late < early


def test_hang_time_alone_is_worth_points():
    assert hang_points(0.0, S) == 0.0
    assert hang_points(10.0, S) == pytest.approx(10.0 * S.hang_pts_per_s)
    assert hang_points(10.0, ScoringConfig(hang_pts_per_s=0.0)) == 0.0


def test_style_is_tricks_times_landing_times_air():
    assert style_points(100.0, 2.0, 2.0, S) == pytest.approx(100.0 * 2.0 * air_factor(2.0, S))
    full = style_points(100.0, 2.0, 2.0, S)
    assert style_points(100.0, 0.5, 2.0, S) == pytest.approx(0.25 * full)


def test_fuel_gain_is_proportional_then_capped_per_jump():
    assert fuel_gain(100.0, S) == pytest.approx(100.0 * S.fuel_per_style)
    assert fuel_gain(1.0e6, S) == S.per_jump_fuel_cap
    assert fuel_gain(1.0e6, S, cap_scale=1.5) == pytest.approx(S.per_jump_fuel_cap * 1.5)


def test_score_jump_assembles_the_whole_result():
    tricks = [Trick("frontflip", 100.0), Trick("handsfree", 120.0)]
    landing = grade(angle_deg=3, gap=0.0)
    r = score_jump(tricks, landing, 2.0, S)
    hang = hang_points(2.0, S)
    assert r.banked and r.grade == "S" and r.hang_points == pytest.approx(hang)
    assert r.base_points == pytest.approx(220.0 + hang)
    assert r.style == pytest.approx((220.0 + hang) * 2.0 * air_factor(2.0, S))
    assert r.fuel_gain == pytest.approx(min(r.style * S.fuel_per_style, S.per_jump_fuel_cap))


def test_a_crash_banks_nothing_but_remembers_what_was_lost():
    r = crashed_jump([Trick("frontflip", 100.0)], 1.5, S)
    assert not r.banked and r.style == 0.0 and r.fuel_gain == 0.0
    assert r.grade == "CRASH" and r.base_points == pytest.approx(100.0 + hang_points(1.5, S))


def test_scorebook_tracks_run_totals():
    book = ScoreBook()
    good = score_jump([Trick("frontflip", 100.0)], grade(angle_deg=3, gap=0.0), 2.0, S)
    pair = [Trick("backflip", 100.0), Trick("close_call", 90.0)]
    ok = score_jump(pair, grade(angle_deg=20, gap=1), 3.0, S)
    book.record(good)
    book.record(ok)
    book.record(crashed_jump([Trick("frontflip", 100.0)], 4.0, S))
    assert book.jumps == 2 and book.tricks_landed == 3
    assert book.total_style == pytest.approx(good.style + ok.style)
    assert book.best_grade == "S"
    assert book.longest_air == 4.0  # a crash still counts as air time
    assert book.trick_counts == {"frontflip": 1, "backflip": 1, "close_call": 1}
