"""Regression tests for the M3.1 feel pass: smooth, sturdy and fair driving."""

import math

import numpy as np
import pytest

from hillflip.sim.config import SimConfig, TerrainConfig
from hillflip.sim.terrain import FEATURE_KINDS, Terrain
from hillflip.sim.world import World
from hillflip.tools.bots import LevelBot, run_bot


def flat_cfg():
    cfg = SimConfig()
    cfg.terrain.spawn_flat_m = 1.0e6
    # Cruise tests need a speed the car actually reaches within the run. At the big-air top
    # speed (M4.1) it is still accelerating, and hard acceleration at low gravity lifts the
    # nose a little, which is correct but not what these tests measure.
    cfg.fuel.v_max = 18.0
    return cfg


def cruise_metrics(cfg, seed=0, steps=420, skip=150):
    """High-frequency motion of the chassis while cruising with no input."""
    w = World(cfg, seed)
    ys, angs, changes, prev = [], [], 0, None
    for i in range(steps):
        s = w.step(0)
        assert not s.done
        if i >= skip:
            ys.append(s.y)
            angs.append(s.angle)
            c = (s.front_contact, s.rear_contact)
            changes += prev is not None and c != prev
            prev = c
    k = 30
    ker = np.ones(k) / k
    hp_y = (np.array(ys) - np.convolve(ys, ker, mode="same"))[k:-k]
    hp_a = (np.array(angs) - np.convolve(angs, ker, mode="same"))[k:-k]
    return changes, float(hp_y.std()), math.degrees(float(hp_a.std()))


# ---- smoothness ------------------------------------------------------------ #
def test_cruising_on_flat_ground_is_perfectly_smooth():
    changes, hp_y, hp_deg = cruise_metrics(flat_cfg())
    assert changes == 0, "wheel contact must not flicker"
    assert hp_y < 0.003, f"vertical jitter {hp_y * 1000:.1f} mm"  # was ~11 mm before M3.1
    assert hp_deg < 0.15, f"pitch jitter {hp_deg:.2f} deg"  # was ~0.8 deg


def test_cruising_over_smooth_hills_has_no_contact_flicker_or_jitter():
    cfg = SimConfig()
    cfg.terrain.feature_weights = {"rolling": 1.0}  # hills only
    cfg.fuel.v_max = 18.0
    changes, hp_y, hp_deg = cruise_metrics(cfg, seed=2, steps=900, skip=200)
    assert hp_y < 0.01 and hp_deg < 0.4
    assert changes <= 2  # at most the odd crest, never a flutter


def test_suspension_is_well_damped():
    cfg = SimConfig()
    m = cfg.car.chassis_mass / 2 + cfg.car.wheel_mass  # load on one corner
    zeta = cfg.suspension.damping / (2.0 * math.sqrt(cfg.suspension.stiffness * m))
    assert 0.55 <= zeta <= 1.0, f"damping ratio {zeta:.2f}"


def test_substeps_are_what_makes_it_smooth():
    one = flat_cfg()
    one.physics.substeps = 1
    _, hp_one, _ = cruise_metrics(one)
    _, hp_default, _ = cruise_metrics(flat_cfg())
    assert hp_default < hp_one / 3.0


@pytest.mark.parametrize("seed", range(6))
def test_random_keys_on_flat_ground_never_tip_the_car(seed):
    """M4.1: at low gravity the car sits near its wheelie limit under hard acceleration.

    With 400 N*m and 30% motor reaction, 3 of 10 random-input runs flipped on a flat road."""
    from hillflip.sim.determinism import random_actions

    cfg = SimConfig()
    cfg.terrain.spawn_flat_m = 1.0e6
    w = World(cfg, seed)
    for a in random_actions(seed, 60 * 15):
        assert not w.step(a).done, f"tipped over at step {w.state.step}"


def test_wheel_contact_has_hysteresis(monkeypatch):
    w = World(flat_cfg(), 0)
    car, cfg = w.car, w.config.car
    mid = (cfg.wheel_touch_gap + cfg.wheel_leave_gap) / 2
    seq = [0.0, mid, mid, cfg.wheel_leave_gap + 0.01, mid, cfg.wheel_touch_gap - 0.01, mid]
    expected = [True, True, True, False, False, True, True]
    out = []
    for g in seq:
        monkeypatch.setattr(car, "wheel_gaps", lambda g=g: (g, g))
        out.append(car.update_wheel_contacts()[0])
    assert out == expected


# ---- forgiving hull -------------------------------------------------------- #
def _hull_script(w, monkeypatch, frames):
    it = iter(frames)
    monkeypatch.setattr(w.car, "hull_contact", lambda: next(it, (None, 0.0)))
    for _ in range(40):
        w.step(0)
        if w.state.done:
            break
    return w


def test_a_brief_light_brush_is_survivable(monkeypatch):
    w = _hull_script(World(flat_cfg(), 0), monkeypatch, [("hood", 40.0)] * 5)
    assert not w.state.done


def test_sustained_hull_contact_is_fatal(monkeypatch):
    w = _hull_script(World(flat_cfg(), 0), monkeypatch, [("roof", 40.0)] * 400)
    assert w.state.done and w.death_zone == "roof"


def test_a_hard_hit_is_fatal_immediately(monkeypatch):
    cfg = flat_cfg()
    w = _hull_script(World(cfg, 0), monkeypatch, [("hood", cfg.car.hull_death_impulse + 1.0)])
    assert w.state.done and w.death_zone == "hood"
    assert w.state.step == 1


def test_contact_episodes_do_not_accumulate_across_brushes(monkeypatch):
    frames = ([("hood", 30.0)] * 6 + [(None, 0.0)] * 2) * 10  # many short brushes
    w = _hull_script(World(flat_cfg(), 0), monkeypatch, frames)
    assert not w.state.done


@pytest.mark.parametrize("pitch_deg", [-35, -25, 0, 25, 35])
def test_landings_up_to_35_degrees_off_level_are_survivable(pitch_deg):
    w = World(flat_cfg(), 0)
    ch = w.chassis
    for b in w.car.bodies:
        b.position = (b.position.x, b.position.y + 2.0)
    ch.angle = math.radians(pitch_deg)
    rest = 0.65 * w.config.suspension.travel
    half = w.config.car.wheelbase / 2
    for wheel, wx in zip(w.car.wheels, (half, -half), strict=True):
        wheel.position = ch.local_to_world((wx, w.car.groove_top_y - rest))
    for _ in range(150):
        w.step(0)
    assert not w.state.done, f"crashed landing {pitch_deg} deg off level ({w.death_zone})"


def test_a_level_keeping_driver_survives_the_default_terrain():
    """The fairness check: no 'trips over nothing'. Same terrain killed the M3 car quickly.

    Since M4.1 the course is far busier and the car much faster, and the bot aims at the
    predicted landing point of each flight rather than half a second ahead."""
    for seed in range(8):
        w = run_bot(World(SimConfig(), seed), LevelBot(), max_seconds=45.0)
        assert not w.state.done, f"seed {seed} died: {w.state.end_reason.name} {w.death_zone}"
        assert w.state.distance > 400


# ---- terrain: ups and downs ------------------------------------------------- #
def reversals_per_km(cfg, x0, x1, hyst=1.0, seeds=range(6)):
    out = []
    for seed in seeds:
        ys = Terrain(cfg, seed).height(np.arange(x0, x1, 0.5))
        pivot, direction, n = ys[0], 0, 0
        for y in ys:
            if direction == 0:
                if abs(y - pivot) > hyst:
                    direction = 1 if y > pivot else -1
                    pivot = y
            elif direction == 1:
                if y > pivot:
                    pivot = y
                elif pivot - y > hyst:
                    direction, n, pivot = -1, n + 1, y
            else:
                if y < pivot:
                    pivot = y
                elif y - pivot > hyst:
                    direction, n, pivot = 1, n + 1, y
        out.append(n / ((x1 - x0) / 1000.0))
    return float(np.mean(out))


def test_terrain_changes_direction_often_from_the_very_start():
    cfg = TerrainConfig()
    assert reversals_per_km(cfg, 0, 500) >= 30.0  # was ~9 in M3, ~22 after M3.1, ~42 after M4.1
    assert reversals_per_km(cfg, 500, 3000) >= 30.0  # was ~12 in M3, ~24 after M3.1, ~40 after M4.1


def test_whoops_exist_are_compact_and_smooth_at_their_ends():
    t = Terrain(TerrainConfig(), 4)
    found = [f for i in range(40) for f in t.chunk(i).features if f.kind == "whoops"]
    assert len(found) > 10 and "whoops" in FEATURE_KINDS
    cfg = t.cfg
    for f in found[:10]:
        assert cfg.whoops_amplitude_m[0] <= f.level <= cfg.whoops_amplitude_m[1] + 1e-9
        assert cfg.whoops_wavelength_m[0] <= f.edge <= cfg.whoops_wavelength_m[1] + 1e-9
        d_start = t._whoops(f, np.array([f.x0 - 1.0, f.x0, f.x1, f.x1 + 1.0]))
        assert np.allclose(d_start, 0.0, atol=1e-9)
        mid = t._whoops(f, np.linspace(f.x0, f.x1, 400))
        assert mid.max() > 0.5 * f.level and mid.min() < -0.5 * f.level  # real ups AND downs
