"""M4 end to end: real physics, real trick detection, landing grades and fuel conversion."""

import math

import pytest

from hillflip.sim.config import SimConfig
from hillflip.sim.events import JumpEnded, JumpStarted
from hillflip.sim.tricks import TrickCancelled, TrickPerformed
from hillflip.sim.world import World
from hillflip.tools.bots import FlipBot


def flat_world():
    cfg = SimConfig()
    cfg.terrain.spawn_flat_m = 1.0e6
    return World(cfg, 0)


def launched(air_s, vx=15.0):
    """A car rolling on flat ground that leaves it for about ``air_s`` seconds of air.

    Expressed as hang time so the tests do not depend on the gravity setting (hang time is
    2 * vy / g)."""
    w = flat_world()
    for _ in range(60):
        w.step(0)
    vy = 0.5 * air_s * w.config.physics.gravity
    for b in w.car.bodies:
        b.velocity = (vx, vy)
    return w


def dropped(air_s=None, height=None):
    """A car released ``height`` m up, or from the height that gives ``air_s`` seconds of fall."""
    w = flat_world()
    if height is None:
        height = 0.5 * w.config.physics.gravity * air_s**2
    for b in w.car.bodies:
        b.position = (b.position.x, b.position.y + height)
    return w


def play(w, bot=None, max_steps=600, until_result=True):
    """Run a bot; returns (all events, the JumpEnded result or None)."""
    events, result = [], None
    for _ in range(max_steps):
        w.step(bot.act(w) if bot else 0)
        events += w.events
        for e in w.events:
            if isinstance(e, JumpEnded):
                result = e.result
        if w.state.done or (until_result and result):
            break
    return events, result


# ---- tricks, grades and fuel -------------------------------------------------- #
def test_a_front_flip_is_detected_graded_banked_and_turned_into_fuel():
    w = launched(2.3)
    w.fuel = 40.0
    events, r = play(w, FlipBot(-1))
    assert isinstance(events[0], JumpStarted)
    assert [e.name for e in events if isinstance(e, TrickPerformed)] == ["frontflip"]
    assert r.banked and r.grade in "SAB" and [t.name for t in r.tricks] == ["frontflip"]
    assert r.fuel_gain == pytest.approx(r.style * w.config.scoring.fuel_per_style)
    assert w.state.total_style == pytest.approx(r.style) and w.state.jumps == 1
    assert w.score.trick_counts == {"frontflip": 1}
    # fuel rose by the gain (minus the little burned during the jump)
    assert w.fuel > 40.0 + r.fuel_gain - 4.0


def test_a_back_flip_is_hood_up_rotation():
    _, r = play(launched(2.3), FlipBot(+1))
    assert r.banked and [t.name for t in r.tricks] == ["backflip"]


def test_a_double_flip_pays_far_more_than_a_single_and_hits_the_per_jump_cap():
    w = launched(5.0)
    events, r = play(w, FlipBot(-2))
    live = [e.name for e in events if isinstance(e, TrickPerformed)]
    assert live[:2] == ["frontflip", "double_flip"]  # single flip first, then upgraded
    names = [t.name for t in r.tricks]  # a long flight can add recovery tricks after it
    assert r.banked and "double_flip" in names and "frontflip" not in names
    _, single = play(launched(2.3), FlipBot(-1))
    assert r.style > 2.5 * single.style
    assert r.fuel_gain <= w.config.scoring.per_jump_fuel_cap + 1e-9


def test_fuel_never_exceeds_the_tank():
    w = launched(5.0)
    w.fuel = w.config.fuel.capacity
    play(w, FlipBot(-2))
    assert w.fuel <= w.config.fuel.capacity


def test_a_hands_off_drop_earns_handsfree_and_its_landing_grade():
    w = dropped(1.02)
    w.fuel = 45.0
    events, r = play(w)
    assert any(isinstance(e, TrickPerformed) and e.name == "handsfree" for e in events)
    assert r.banked and [t.name for t in r.tricks] == ["handsfree"]
    assert r.landing.grade in "SAB"
    assert w.fuel > 45.0


def test_touching_a_key_voids_pending_handsfree():
    w = dropped(1.15)
    cancelled = False
    result = None
    for i in range(300):
        w.step(1 if i == 64 else 0)  # one nudge after handsfree is announced (at 1.0 s)
        cancelled |= any(isinstance(e, TrickCancelled) for e in w.events)
        for e in w.events:
            if isinstance(e, JumpEnded):
                result = e.result
        if result:
            break
    assert cancelled and "handsfree" not in [t.name for t in result.tricks]


def test_landing_on_the_roof_banks_nothing_even_after_a_trick():
    w = dropped(height=2.0)
    ch = w.chassis
    ch.angle = math.pi
    half = w.config.car.wheelbase / 2
    rest = w.config.suspension.rest_fraction * w.config.suspension.travel
    for wheel, wx in zip(w.car.wheels, (half, -half), strict=True):
        wheel.position = ch.local_to_world((wx, w.car.groove_top_y - rest))
    fuel_before = w.fuel
    _, r = play(w, until_result=False, max_steps=200)
    assert w.state.done and w.death_zone in {"roof", "hood", "rear"}
    assert r is not None and not r.banked and r.grade == "CRASH"
    assert w.state.total_style == 0.0 and w.score.jumps == 0
    assert w.fuel <= fuel_before  # no conversion happened


# ---- what the AI observes ---------------------------------------------------- #
def test_state_exposes_jump_information_during_a_flip():
    w = launched(2.3)
    bot = FlipBot(-1)
    seen_air = seen_pending = False
    for _ in range(400):
        s = w.step(bot.act(w))
        if s.air_time > 0.5:
            seen_air = True
            assert s.rot_acc <= 0.0 + 1e-9  # hood-down so far
        if s.pending_points >= 100.0 and s.air_time > 0.0:
            seen_pending = True
            assert s.rot_acc < -math.radians(300)
        if s.jumps:
            break
    assert seen_air and seen_pending
    assert w.state.pending_points == 0.0 and w.state.air_time == 0.0  # banked, back to zero


def test_handsfree_flag_in_the_state_clears_on_the_first_key():
    w = dropped(1.0)
    for _ in range(20):
        w.step(0)
    assert w.state.handsfree and w.state.air_time > 0
    w.step(2)
    assert not w.state.handsfree


# ---- hull clearance and determinism ------------------------------------------ #
def test_hull_clearance_matches_the_geometry():
    w = dropped(height=2.0)
    for _ in range(3):
        w.step(0)
    # lowest hull edge, minus the corner radius
    expected = w.chassis.position.y + w.car.hull_bottom_y - 0.02
    assert w.car.hull_clearance() == pytest.approx(expected, abs=0.03)


def test_hull_clearance_ignores_the_wheels_and_bails_out_when_far_away():
    w = dropped(height=30.0)
    w.step(0)
    assert w.car.hull_clearance() == math.inf


def test_the_same_inputs_give_identical_events_and_scores():
    def run():
        w = launched(2.3)
        events, r = play(w, FlipBot(-1))
        log = [(type(e).__name__, getattr(e, "name", None), getattr(e, "points", None))
               for e in events]
        return log, r.style, w.fuel

    assert run() == run()


def test_trick_state_is_part_of_the_replay_digest():
    from hillflip.sim.determinism import rollout

    cfg = SimConfig()
    cfg.terrain.spawn_flat_m = 1.0e6
    acts = [0] * 120 + [2] * 40 + [0] * 120
    assert rollout(cfg, 3, acts)[1] == rollout(cfg, 3, acts)[1]
