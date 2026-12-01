"""M4.1 big-air pass: the tuning registry, live settings, terrain knobs, hang pay, the loop."""

import copy
import json
import math

import numpy as np
import pytest

from hillflip.sim.airtime import AirTracker, StepInfo
from hillflip.sim.config import SimConfig, TerrainConfig
from hillflip.sim.determinism import random_actions, rollout
from hillflip.sim.events import JumpEnded
from hillflip.sim.replay import Replay
from hillflip.sim.terrain import Terrain
from hillflip.sim.tuning import BY_PATH, LIVE, NEXT_RUN, SETTINGS, VIEW, get_value, overrides
from hillflip.sim.world import World
from hillflip.tools.bots import AirBot, LevelBot
from hillflip.tools.economy_report import measure


# ---- the registry ------------------------------------------------------------------ #
def test_every_setting_exists_in_the_config_and_its_default_is_in_range():
    cfg = SimConfig()
    assert len({s.path for s in SETTINGS}) == len(SETTINGS)
    for s in SETTINGS:
        assert s.lo < s.hi and s.step > 0 and s.mode in (LIVE, NEXT_RUN, VIEW)
        value = get_value(cfg, s.path)  # raises if the path is wrong
        assert s.lo <= value <= s.hi, s.path
        assert s.snap(value) == pytest.approx(value), f"{s.path}: default is off the step grid"


def test_snap_clamps_and_rounds_to_the_step():
    s = BY_PATH["physics.gravity"]
    assert s.snap(-5.0) == s.lo and s.snap(99.0) == s.hi
    assert s.snap(2.6) == pytest.approx(2.5) and s.snap(2.7) == pytest.approx(2.75)


def test_overrides_lists_only_what_changed():
    cfg = SimConfig()
    assert overrides(cfg, SimConfig()) == {}
    cfg.physics.gravity = 4.0
    cfg.view.time_scale = 1.0
    assert overrides(cfg, SimConfig()) == {"physics": {"gravity": 4.0},
                                           "view": {"time_scale": 1.0}}


def test_tuned_values_round_trip_through_yaml_overrides(tmp_path):
    import yaml

    cfg = SimConfig()
    cfg.physics.gravity = 4.0
    cfg.terrain.ramp_scale = 1.5
    path = tmp_path / "tuned.yaml"
    path.write_text(yaml.safe_dump(overrides(cfg, SimConfig())))
    back = SimConfig.load_yaml(path)  # partial YAML: everything else stays default
    assert back.physics.gravity == 4.0 and back.terrain.ramp_scale == 1.5
    assert back.fuel == SimConfig().fuel


def test_the_view_section_is_not_part_of_the_config_hash():
    a, b = SimConfig(), SimConfig()
    b.view.time_scale = 0.3
    assert a.hash() == b.hash()
    b.physics.gravity += 1.0
    assert a.hash() != b.hash()


# ---- live settings ----------------------------------------------------------------- #
def test_apply_setting_clamps_logs_and_skips_no_ops():
    w = World(SimConfig(), 0)
    for _ in range(5):
        w.step(0)
    assert w.apply_setting("physics.gravity", 99.0) == BY_PATH["physics.gravity"].hi
    assert w.setting_log == [(5, "physics.gravity", BY_PATH["physics.gravity"].hi)]
    w.apply_setting("physics.gravity", BY_PATH["physics.gravity"].hi)  # unchanged
    assert len(w.setting_log) == 1


@pytest.mark.parametrize("path", ["terrain.ramp_scale", "view.time_scale", "physics.dt",
                                  "nonsense.field"])
def test_only_live_settings_can_change_during_a_run(path):
    with pytest.raises(ValueError):
        World(SimConfig(), 0).apply_setting(path, 1.0)


def test_gravity_is_live():
    w = World(SimConfig(), 0)
    w.step(0)
    w.apply_setting("physics.gravity", 7.0)
    w.step(0)
    assert w.space.gravity[1] == pytest.approx(-7.0)


def test_lower_gravity_hangs_longer_for_the_same_launch():
    def air_time(g):
        cfg = SimConfig()
        cfg.terrain.spawn_flat_m = 1.0e6
        cfg.physics.gravity = g
        w = World(cfg, 0)
        for _ in range(60):
            w.step(0)
        for b in w.car.bodies:
            b.velocity = (15.0, 6.0)
        for _ in range(900):
            w.step(0)
            for e in w.events:
                if isinstance(e, JumpEnded):
                    return e.result.airtime
        raise AssertionError("never landed")

    assert air_time(2.0) > 1.8 * air_time(4.0)


def _tuned_run(steps=900):
    cfg = SimConfig()
    w = World(copy.deepcopy(cfg), 3)  # the run owns its copy; ``cfg`` stays the start config
    acts = random_actions(5, steps)
    for i, a in enumerate(acts):
        if i == 120:
            w.apply_setting("physics.gravity", 5.0)
        if i == 400:
            w.apply_setting("fuel.v_max", 30.0)
            w.apply_setting("scoring.fuel_per_style", 0.03)
        w.step(a)
        if w.state.done:
            break
    return cfg, acts[: w.state.step], list(w.setting_log)


def test_a_run_tuned_while_playing_replays_bit_for_bit(tmp_path):
    cfg, acts, log = _tuned_run()
    assert [(s, p) for s, p, _ in log] == [(120, "physics.gravity"), (400, "fuel.v_max"),
                                           (400, "scoring.fuel_per_style")]
    rep = Replay.record(cfg, 3, acts, log)
    assert rep.verify(cfg) and cfg.hash() == SimConfig().hash()  # verifying leaves cfg alone
    path = tmp_path / "r.json"
    rep.save(path)
    again = Replay.load(path)
    assert again.settings == rep.settings and again.verify(cfg)
    # the log matters: without it the replay diverges
    assert rollout(cfg, 3, acts)[1] != rollout(cfg, 3, acts, log)[1]


def test_version_1_replays_still_load(tmp_path):
    cfg = SimConfig()
    rep = Replay.record(cfg, 1, random_actions(1, 60))
    path = tmp_path / "old.json"
    rep.save(path)
    data = json.loads(path.read_text())
    data["format_version"] = 1
    data.pop("settings")
    path.write_text(json.dumps(data))
    old = Replay.load(path)
    assert old.settings == [] and old.verify(cfg)


# ---- terrain knobs ------------------------------------------------------------------ #
def _features(cfg, seed=2, chunks=20, kind=None):
    t = Terrain(cfg, seed)
    return [f for i in range(chunks) for f in t.chunk(i).features if kind in (None, f.kind)]


def test_feature_density_makes_terrain_busier():
    low, high = TerrainConfig(feature_density=0.7), TerrainConfig(feature_density=2.5)
    assert len(_features(high)) > 1.5 * len(_features(low))


def test_ramp_scale_scales_ramp_heights():
    def mean_rise(cfg):  # the ramp's own rise: the knot height before it drops back down
        return np.mean([max(k[1] for k in f.knots) for f in _features(cfg, kind="ramp")])

    assert mean_rise(TerrainConfig(ramp_scale=1.4)) > 1.2 * mean_rise(TerrainConfig())


def test_bump_scale_scales_whoop_amplitude():
    small = _features(TerrainConfig(bump_scale=0.5), kind="whoops")
    large = _features(TerrainConfig(bump_scale=1.5), kind="whoops")
    assert small and np.mean([f.level for f in large]) > 2.0 * np.mean([f.level for f in small])


def test_the_default_course_is_dense_with_ramps():
    ramps = len(_features(TerrainConfig(), chunks=25, kind="ramp"))  # 5 km
    assert ramps >= 20  # about 7 per km; the M4 course had about 3


# ---- landings: speed into the slope ---------------------------------------------------- #
class SlopeTerrain:
    cfg = TerrainConfig()

    def __init__(self, slope):
        self._slope = slope

    def height(self, x):
        return self._slope * np.asarray(x, dtype=float)

    def slope(self, x):
        return self._slope


def _landing(slope, vx, vy):
    t = AirTracker(SimConfig(), SlopeTerrain(slope))
    events, step = [], 0
    for front in [True] * 4 + [False] * 60 + [True] * 40:
        step += 1
        grounded = front
        events += t.update(StepInfo(step, grounded, grounded, False, math.atan(slope), 0.0,
                                    vy if not grounded else 0.0, 0, 0.5, vx))
    return next(e.result for e in events if isinstance(e, JumpEnded))


def test_landing_impact_is_the_speed_into_the_slope_not_the_vertical_speed():
    flat = _landing(0.0, 30.0, -12.0)
    matched = _landing(-0.4, 30.0, -12.0)  # a descent exactly along the flight path
    wall = _landing(0.6, 30.0, -12.0)  # landing on the face of the next ramp
    assert flat.landing.impact_speed == pytest.approx(12.0, abs=0.1)
    assert matched.landing.impact_speed == pytest.approx(0.0, abs=0.1)
    assert wall.landing.impact_speed > 2 * flat.landing.impact_speed


# ---- hang pay ---------------------------------------------------------------------- #
def _hop(air_s):
    cfg = SimConfig()
    cfg.terrain.spawn_flat_m = 1.0e6
    w = World(cfg, 0)
    for _ in range(60):
        w.step(0)
    for b in w.car.bodies:
        b.velocity = (15.0, 0.5 * air_s * cfg.physics.gravity)
    bot, pending = LevelBot(), 0.0
    for _ in range(1200):
        w.step(bot.act(w))
        pending = max(pending, w.state.pending_points)
        for e in w.events:
            if isinstance(e, JumpEnded):
                return w, e.result, pending
    raise AssertionError("never landed")


def test_a_trickless_jump_still_earns_for_its_hang_time():
    w, r, _ = _hop(4.0)
    assert r.banked and r.hang_points > 0
    assert r.hang_points == pytest.approx(w.config.scoring.hang_pts_per_s * r.airtime)
    assert r.fuel_gain > 0


def test_pending_points_include_hang_time_while_airborne():
    w, r, pending = _hop(4.0)
    assert pending > 0.8 * r.hang_points


def test_longer_flights_pay_disproportionately_more_fuel():
    _, short, _ = _hop(2.0)
    _, long_, _ = _hop(6.0)
    assert long_.airtime > 2.5 * short.airtime
    assert long_.fuel_gain > 4.0 * short.fuel_gain


# ---- the loop ------------------------------------------------------------------------ #
def test_higher_fuel_means_higher_speed_and_longer_flights():
    cfg = SimConfig()
    low = measure(cfg, 12.0, "air", range(3), 40.0)
    high = measure(cfg, 80.0, "air", range(3), 40.0)
    assert high.speed > 1.6 * low.speed
    assert high.air_p90 > 1.6 * low.air_p90


def test_the_fuel_loop_is_a_fight_at_the_bottom_and_pays_at_speed():
    cfg = SimConfig()
    plain_low = measure(cfg, 10.0, "level", range(4), 45.0)
    plain_high = measure(cfg, 75.0, "level", range(4), 45.0)
    skilled_low = measure(cfg, 10.0, "air", range(4), 45.0)
    assert plain_low.net < 0.2  # no tricks, no progress: low fuel is survival
    assert skilled_low.net > plain_low.net  # tricks are what pull you out of it
    assert plain_high.net > 0.5  # at speed even plain flying pays for itself


def test_big_air_reaches_the_targeted_hang_times():
    row = measure(SimConfig(), 100.0, "level", range(6), 60.0)
    assert row.air_p90 >= 7.0 and row.air_max >= 9.0  # M4: the best jump was 2.3 s


def test_air_bot_flips_only_when_the_jump_is_long_enough():
    cfg = SimConfig()
    cfg.terrain.spawn_flat_m = 1.0e6
    for air_s, flips in ((0.8, False), (4.0, True)):
        w = World(cfg, 0)
        for _ in range(60):
            w.step(0)
        for b in w.car.bodies:
            b.velocity = (15.0, 0.5 * air_s * cfg.physics.gravity)
        bot, spin = AirBot(), 0.0
        for _ in range(600):
            w.step(bot.act(w))
            spin = max(spin, abs(w.state.rot_acc))
            if w.state.jumps or w.state.done:
                break
        assert (spin > math.radians(200)) == flips


def test_level_bot_aims_at_the_predicted_landing_point():
    cfg = SimConfig()
    cfg.terrain.spawn_flat_m = 1.0e6
    w = World(cfg, 0)
    for _ in range(60):
        w.step(0)
    for b in w.car.bodies:
        b.velocity = (20.0, 10.0)
    for _ in range(10):
        w.step(0)
    s = w.state
    flight = 2.0 * s.vy / cfg.physics.gravity
    assert LevelBot()._aim_x(w) == pytest.approx(s.x + s.vx * flight, rel=0.25)
