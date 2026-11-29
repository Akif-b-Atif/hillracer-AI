import math

import numpy as np
import pymunk
import pytest

from hillflip.sim.config import SimConfig, TerrainConfig
from hillflip.sim.terrain import FEATURE_KINDS, Terrain, TerrainCollider
from hillflip.sim.world import World

SEEDS = range(12)
CHUNKS = 40


def _all_samples(t, n=CHUNKS):
    for i in range(n):
        yield t.chunk_samples(i)


# ---- determinism ---------------------------------------------------------- #
def test_same_seed_same_terrain_regardless_of_query_order():
    cfg = TerrainConfig()
    a, b = Terrain(cfg, 5), Terrain(cfg, 5)
    xs = np.linspace(-100, 6000, 997)
    ya = a.height(xs)
    yb = np.empty_like(xs)
    for k in np.argsort(-xs):  # query far-to-near, one at a time
        yb[k] = b.height(float(xs[k]))
    assert np.array_equal(ya, yb)


def test_different_seeds_differ():
    cfg = TerrainConfig()
    xs = np.linspace(300, 3000, 200)
    assert not np.allclose(Terrain(cfg, 1).height(xs), Terrain(cfg, 2).height(xs))


def test_negative_seed_rejected():
    with pytest.raises(ValueError):
        Terrain(TerrainConfig(), -1)


# ---- shape ---------------------------------------------------------------- #
def test_spawn_zone_is_flat_and_left_of_start_is_flat():
    t = Terrain(TerrainConfig(), 3)
    xs = np.linspace(-500, t.cfg.spawn_flat_m, 200)
    assert np.all(t.height(xs) == 0.0)


def test_height_is_continuous_and_has_no_slope_jumps():
    for seed in SEEDS:
        t = Terrain(TerrainConfig(), seed)
        xs = np.arange(0.0, CHUNKS * t.cfg.chunk_length_m, 0.1)
        ys = t.height(xs)
        slope = np.diff(ys) / 0.1
        assert np.abs(np.diff(ys)).max() < 0.2, "height jump"
        # Ramp crests are deliberately sharp (about 1 m radius) but must stay smooth.
        assert np.abs(np.diff(slope)).max() < 0.5, f"slope jump seed {seed}"


def test_slope_is_continuous_at_every_knot_feature_edge_and_chunk_boundary():
    eps = 1e-4
    for seed in range(6):
        t = Terrain(TerrainConfig(), seed)
        points = [i * t.cfg.chunk_length_m for i in range(1, CHUNKS)]
        for i in range(CHUNKS):
            for f in t.chunk(i).features:
                points += [f.x0, f.x1]
                points += [f.x0 + k[0] for k in f.knots[1:-1]]
        for x in points:
            left = (t.height(x) - t.height(x - eps)) / eps
            right = (t.height(x + eps) - t.height(x)) / eps
            assert abs(left - right) < 0.02, f"slope kink at x={x:.2f}, seed {seed}"


def test_chunk_boundaries_are_seamless():
    t = Terrain(TerrainConfig(), 4)
    for i in range(1, CHUNKS):
        (_, y_prev), (_, y_next) = t.chunk_samples(i - 1), t.chunk_samples(i)
        assert y_prev[-1] == pytest.approx(y_next[0], abs=1e-9)


# ---- solvability ---------------------------------------------------------- #
def test_slopes_never_exceed_limits():
    cfg = TerrainConfig()
    up = math.tan(math.radians(cfg.max_drivable_slope_deg)) * 1.02
    down = math.tan(math.radians(cfg.max_descent_slope_deg)) * 1.02
    for seed in SEEDS:
        t = Terrain(cfg, seed)
        for xs, ys in _all_samples(t):
            s = np.diff(ys) / np.diff(xs)
            assert s.max() <= up, f"uphill too steep, seed {seed}"
            assert s.min() >= -down, f"downhill too steep, seed {seed}"


def test_base_slope_bound_is_enforced_at_construction():
    cfg = TerrainConfig()
    cfg.base_amplitude_m = 60.0
    with pytest.raises(ValueError, match="base hills"):
        Terrain(cfg, 0)


def test_level_offset_stays_within_limit_and_above_kill_plane():
    sim = SimConfig()
    cfg = sim.terrain
    for seed in SEEDS:
        t = Terrain(cfg, seed)
        for i in range(120):
            assert abs(t.chunk(i).offset_out) <= cfg.offset_limit_m + 1e-9
        ymin = min(ys.min() for _, ys in _all_samples(t, 120))
        assert ymin > sim.physics.kill_plane_y + 20


# ---- features ------------------------------------------------------------- #
def test_all_feature_kinds_appear_and_stay_inside_chunks():
    cfg = TerrainConfig()
    seen = set()
    for seed in SEEDS:
        t = Terrain(cfg, seed)
        for i in range(CHUNKS):
            ch = t.chunk(i)
            last_end = ch.x0
            for f in ch.features:
                seen.add(f.kind)
                assert f.x0 >= max(last_end, cfg.spawn_flat_m), "overlap or inside spawn zone"
                assert f.x1 <= ch.x1 - 10.0 + 1e-9, "feature too close to chunk edge"
                last_end = f.x1
    assert seen == set(FEATURE_KINDS)


def test_generated_gaps_satisfy_gap_jump_definition():
    cfg = TerrainConfig()
    n = 0
    for seed in SEEDS:
        t = Terrain(cfg, seed)
        for i in range(CHUNKS):
            for f in t.chunk(i).features:
                if f.kind != "gap":
                    continue
                n += 1
                depth = -min(k[1] for k in f.knots)
                floor = [k for k in f.knots if k[1] == -depth]
                width = floor[-1][0] - floor[0][0]
                assert depth >= cfg.gap_min_depth_m
                assert width >= cfg.gap_min_width_m
    assert n > 20


def test_descents_are_steep_enough_for_slope_match():
    cfg = TerrainConfig()
    steepest = []
    for seed in SEEDS:
        t = Terrain(cfg, seed)
        for i in range(CHUNKS):
            for f in t.chunk(i).features:
                if f.kind == "descent":
                    xs = np.linspace(f.x0, f.x1, 200)
                    steepest.append(-np.min(np.diff(t.height(xs)) / np.diff(xs)))
    assert steepest and max(steepest) > math.tan(math.radians(15.0))
    assert np.mean(steepest) > math.tan(math.radians(12.0))


def test_difficulty_ramps_then_caps():
    t = Terrain(TerrainConfig(), 0)
    assert t.difficulty(0.0) == 1.0
    assert t.difficulty(2000.0) > t.difficulty(500.0)
    assert t.difficulty(1.0e6) == t.cfg.difficulty_cap


# ---- collision geometry --------------------------------------------------- #
def test_collider_streams_chunks_around_the_car():
    space = pymunk.Space()
    t = Terrain(TerrainConfig(), 2)
    col = TerrainCollider(space, t)
    col.update(0.0, force=True)
    assert col.active_chunks == tuple(range(-t.cfg.chunks_behind, t.cfg.lookahead_chunks + 1))
    col.update(1000.0, force=True)  # chunk 5
    assert col.active_chunks == tuple(
        range(5 - t.cfg.chunks_behind, 5 + t.cfg.lookahead_chunks + 1)
    )
    n_per_chunk = int(t.cfg.chunk_length_m / t.cfg.segment_resolution_m)
    assert len(space.shapes) == n_per_chunk * len(col.active_chunks)


def test_collision_polyline_matches_height_function():
    space = pymunk.Space()
    t = Terrain(TerrainConfig(), 6)
    TerrainCollider(space, t).update(900.0, force=True)
    for x in (780.3, 850.0, 1003.7):
        hit = space.point_query_nearest((x, t.height(x)), 0.5, pymunk.ShapeFilter())
        assert hit is not None and hit.distance < 0.15


# ---- integration with the world ------------------------------------------ #
def test_world_car_sits_on_terrain_and_world_terrain_matches_standalone():
    w = World(SimConfig(), seed=9)
    for _ in range(60):
        w.step(0)
    assert not w.state.done
    assert w.contacts.front and w.contacts.rear
    assert w.state.y > w.terrain.height(w.state.x)  # chassis above the ground
    standalone = Terrain(SimConfig().terrain, 9)
    assert w.terrain.height(500.0) == standalone.height(500.0)


def test_terrain_does_not_consume_world_rng():
    w = World(SimConfig(), seed=1)
    for _ in range(100):
        w.step(0)
    assert w.rng.random() == np.random.default_rng(1).random()
