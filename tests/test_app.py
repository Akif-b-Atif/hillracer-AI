import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
pygame = pytest.importorskip("pygame")

from hillflip.sim.config import SimConfig  # noqa: E402
from hillflip.sim.replay import Replay  # noqa: E402
from hillflip.sim.state import Action, keys_to_action  # noqa: E402
from hillflip.viewer.app import GameApp, run  # noqa: E402

DT = 1.0 / 60.0


@pytest.fixture()
def app(tmp_path):
    pygame.display.init()
    pygame.font.init()
    cfg = SimConfig()
    cfg.view.time_scale = 1.0  # these tests count steps against wall-clock time
    a = GameApp(pygame, seed=0, config=cfg, replay_dir=str(tmp_path))
    yield a
    pygame.font.quit()
    pygame.display.quit()


def test_fixed_steps_follow_wall_clock_time_and_huge_gaps_are_clamped(app):
    app.advance(False, False, DT * 5.01)
    assert app.world.state.step == 5
    app.advance(False, False, 10.0)  # alt-tab freeze: must not simulate 10 s at once
    assert app.world.state.step <= 5 + 7


def test_key_state_becomes_the_recorded_action(app):
    app.advance(True, False, DT * 2.01)
    app.advance(False, True, DT * 2.01)
    app.advance(True, True, DT * 2.01)
    app.advance(False, False, DT * 2.01)
    assert app.actions == [1, 1, 2, 2, 3, 3, 0, 0]
    assert keys_to_action(True, True) == Action.BOTH


def test_pause_freezes_the_simulation(app):
    app.advance(False, False, DT * 3.01)
    app.paused = True
    app.advance(True, False, 1.0)
    assert app.world.state.step == 3


def _play_until_done(app, up=False, down=False, max_s=120):
    for _ in range(60 * max_s):
        app.advance(up, down, DT * 1.0001)
        if app.world.state.done:
            break
    assert app.world.state.done


def test_game_over_saves_a_replay_that_verifies_bit_for_bit(app, tmp_path):
    _play_until_done(app, down=True)  # holding hood-down flips the car onto its hood
    assert app.last_replay_path is not None and app.last_replay_path.exists()
    rep = Replay.load(app.last_replay_path)
    assert rep.seed == 0 and len(rep.actions) == app.world.state.step
    assert rep.verify(SimConfig())  # replaying the recorded input reproduces the run exactly
    n_files = len(list(tmp_path.glob("*.json")))
    app.advance(False, False, 1.0)
    assert len(list(tmp_path.glob("*.json"))) == n_files  # saved once only


def test_restart_keys_reset_the_run(app):
    app.advance(False, False, DT * 30)
    app.next_seed()
    assert app.seed == 1 and app.world.state.step == 0 and app.actions == []
    app.advance(False, False, DT * 10)
    app.retry()
    assert app.seed == 1 and app.world.state.step == 0


def test_draw_renders_hud_debug_panel_and_game_over(app):
    surf = pygame.Surface((960, 540))
    app.show_debug = True
    app.advance(True, False, DT * 20)
    app.update_camera(DT)
    app.draw(surf)
    green = sum(1 for x in range(20, 300, 4) if tuple(surf.get_at((x, 50)))[:3] == (95, 205, 120))
    assert green > 20, "fuel gauge should be drawn"
    _play_until_done(app, down=True)
    app.draw(surf)  # game-over overlay must not raise
    app.toggle_terrain_overlay()
    app.draw(surf)


def test_camera_zooms_out_when_the_car_is_high_above_the_ground(app):
    app.update_camera(DT)
    ground_scale = app.cam_scale
    for b in app.world.car.bodies:
        b.position = (b.position.x, b.position.y + 15.0)
    app.advance(False, False, DT * 2.01)  # two sim steps: both interpolation poses follow
    for _ in range(180):
        app.update_camera(DT)
    assert app.cam_scale < ground_scale * 0.8


def test_interactive_loop_runs_headless(tmp_path):
    run(seed=2, width=640, height=360, replay_dir=str(tmp_path), max_frames=5)


# ---- smoothness of what the player sees ----------------------------------- #
def _screen_wobble(interpolate):
    """Second difference of the car's on-screen position under uneven frame pacing."""
    import random
    import statistics

    pygame.display.init()
    pygame.font.init()
    cfg = SimConfig()
    cfg.terrain.spawn_flat_m = 1.0e6  # smooth flat road: any wobble is a rendering artefact
    a = GameApp(pygame, 0, cfg, replay_dir=None)
    a.interpolate = interpolate
    rnd = random.Random(1)
    xs, ys = [], []
    for _ in range(420):
        dt = rnd.uniform(0.008, 0.025)  # uneven frame pacing, like a real display
        a.advance(False, False, dt)
        a.update_camera(dt)
        pose = a.render_pose()
        cx, cy = a.snapped_camera()
        xs.append((pose.chassis_pos[0] - cx) * a.cam_scale + 640)
        ys.append(446 - (pose.chassis_pos[1] - cy) * a.cam_scale)
    pygame.font.quit()
    pygame.display.quit()
    xs, ys = xs[180:], ys[180:]
    d2x = [abs(xs[i + 1] - 2 * xs[i] + xs[i - 1]) for i in range(1, len(xs) - 1)]
    d2y = [abs(ys[i + 1] - 2 * ys[i] + ys[i - 1]) for i in range(1, len(ys) - 1)]
    return max(d2x), statistics.mean(d2x), max(d2y)


def test_interpolation_removes_side_to_side_judder():
    raw_max, raw_mean, _ = _screen_wobble(False)
    smooth_max, smooth_mean, smooth_y = _screen_wobble(True)
    assert raw_max > 8.0, "test premise: without interpolation, uneven frames visibly judder"
    assert smooth_max < 4.0 and smooth_mean < 1.5  # was up to ~27 px
    assert smooth_y < 2.0  # no vertical shimmer either (at most one pixel of rounding)


def test_pose_interpolation_blends_and_takes_the_short_way_around():
    from hillflip.sim.car import CarPose, lerp_pose

    a = CarPose((0.0, 0.0), 3.0, ((1.0, 0.0), (-1.0, 0.0)), (3.0, -3.0))
    b = CarPose((10.0, 4.0), -3.0, ((11.0, 4.0), (9.0, 4.0)), (-3.0, 3.0))
    assert lerp_pose(a, b, 0.0) == a
    mid = lerp_pose(a, b, 0.5)
    assert mid.chassis_pos == pytest.approx((5.0, 2.0))
    # 3.0 -> -3.0 rad is a 0.28 rad hop across +-pi, not a 6 rad spin the long way round
    assert abs(((mid.chassis_angle + 3.14159265) % 6.2831853) - 3.14159265) > 2.8
    end = lerp_pose(a, b, 1.0)
    assert end.chassis_pos == pytest.approx(b.chassis_pos)


def test_render_uses_the_blend_between_steps_not_the_latest_step(app):
    for _ in range(30):  # 90 steps, in frame-sized chunks (the app clamps long frame gaps)
        app.advance(False, False, DT * 3.0)
    app.advance(False, False, DT * 0.5)  # half a step of leftover time, no new step
    assert 0.3 < app.alpha < 0.7
    pose = app.render_pose()
    assert app.prev_pose.chassis_pos[0] < pose.chassis_pos[0] < app.cur_pose.chassis_pos[0]


# ---- live trick feedback (M4) ----------------------------------------------- #
def _result(grade="A", banked=True, tricks=(("frontflip", 100.0),)):
    from hillflip.sim.config import LandingConfig, ScoringConfig
    from hillflip.sim.landing import grade_landing
    from hillflip.sim.scoring import crashed_jump, score_jump
    from hillflip.sim.tricks import Trick

    tr = [Trick(n, p) for n, p in tricks]
    if not banked:
        return crashed_jump(tr, 2.0, ScoringConfig())
    landing = grade_landing(LandingConfig(), 0.05, 0.0, 5.0, 0.4)
    return score_jump(tr, landing, 2.0, ScoringConfig())


def _events():
    from hillflip.sim.events import JumpEnded, JumpStarted
    from hillflip.sim.tricks import TrickCancelled, TrickPerformed

    return JumpStarted, JumpEnded, TrickPerformed, TrickCancelled


def test_popups_list_tricks_as_they_happen_and_clear_when_the_jump_ends(app):
    JumpStarted, JumpEnded, TrickPerformed, _ = _events()
    p = app.popups
    p.feed([JumpStarted(1), TrickPerformed("frontflip", 100.0, "front"),
            TrickPerformed("handsfree", 120.0)])
    assert [n for n, _, _ in p.live] == ["frontflip", "handsfree"]
    assert len(p.toasts) == 2 and "FRONT FLIP" in p.toasts[0].text
    p.feed([JumpEnded(_result())])
    assert p.live == [] and p.landing is not None and p.landing.text == "S"


def test_a_double_flip_replaces_the_single_flip_in_the_live_list(app):
    JumpStarted, _, TrickPerformed, _ = _events()
    p = app.popups
    p.feed([JumpStarted(1), TrickPerformed("frontflip", 100.0, "front"),
            TrickPerformed("double_flip", 350.0, "front x2")])
    assert [n for n, _, _ in p.live] == ["double_flip"]


def test_cancelled_tricks_leave_the_list(app):
    JumpStarted, _, TrickPerformed, TrickCancelled = _events()
    p = app.popups
    p.feed([JumpStarted(1), TrickPerformed("handsfree", 120.0), TrickCancelled("handsfree")])
    assert p.live == []


def test_landing_summary_shows_the_grade_the_maths_and_the_fuel(app):
    _, JumpEnded, _, _ = _events()
    app.popups.feed([JumpEnded(_result())])
    land = app.popups.landing
    assert land.text == "S" and "x2" in land.sub and "FUEL" in land.sub


def test_a_crash_shows_what_was_lost(app):
    from hillflip.sim.config import ScoringConfig
    from hillflip.sim.scoring import hang_points

    _, JumpEnded, _, _ = _events()
    app.popups.feed([JumpEnded(_result(banked=False, tricks=(("frontflip", 100.0),
                                                              ("handsfree", 120.0))))])
    land = app.popups.landing
    lost = 220.0 + hang_points(2.0, ScoringConfig())  # tricks plus the hang time that was lost
    assert land.text == "CRASH" and f"{lost:.0f}" in land.sub


def test_popups_expire_and_toasts_are_capped(app):
    JumpStarted, JumpEnded, TrickPerformed, _ = _events()
    p = app.popups
    p.feed([JumpStarted(1)] + [TrickPerformed("close_call", 90.0)] * 10 + [JumpEnded(_result())])
    p.update(0.01)
    assert len(p.toasts) <= 6
    p.update(p.LANDING_S + 0.1)
    assert p.landing is None and p.toasts == []


def test_popups_draw_without_error_in_every_state(app):
    JumpStarted, JumpEnded, TrickPerformed, _ = _events()
    surf = pygame.Surface((960, 540))
    p = app.popups
    p.draw(surf)  # empty
    p.feed([JumpStarted(1), TrickPerformed("alternate_flip", 150.0)])
    p.update(0.2)
    p.draw(surf)
    p.feed([JumpEnded(_result())])
    p.update(0.1)
    p.draw(surf)
    p.update(1.0)
    p.draw(surf)


def test_game_shows_a_landing_summary_after_a_real_jump(app):
    for b in app.world.car.bodies:
        b.position = (b.position.x, b.position.y + 6.2)
    app.world.fuel = 45.0
    shown = None
    for _ in range(400):
        app.advance(False, False, DT * 1.0001)
        if app.popups.landing is not None:
            shown = app.popups.landing
            break
    assert shown is not None and shown.text in {"S", "A", "B"}
    assert app.world.score.jumps == 1 and app.world.fuel > 45.0
    app.draw(pygame.Surface((960, 540)))


def test_popups_are_actually_drawn_by_the_game(app):
    """Regression: the popup layer once silently stopped being drawn (state existed, no pixels)."""
    from hillflip.viewer.hud import GRADE_COLORS, TRICK_COLORS

    JumpStarted, JumpEnded, TrickPerformed, _ = _events()
    surf = pygame.Surface((960, 540))

    def count(color):
        return sum(1 for x in range(0, 960, 2) for y in range(0, 540, 2)
                   if tuple(surf.get_at((x, y)))[:3] == color)

    app.popups.feed([JumpStarted(1), TrickPerformed("frontflip", 100.0, "front")])
    app.draw(surf)
    assert count(TRICK_COLORS["frontflip"]) > 20, "trick toast / live list missing"
    app.popups.feed([JumpEnded(_result())])
    app.popups.update(0.3)
    app.draw(surf)
    assert count(GRADE_COLORS["S"]) > 20, "landing grade missing"


def test_game_over_replaces_the_live_popups_instead_of_overlapping_them(app, monkeypatch):
    """Regression: the CRASH popup and toasts used to draw on top of the game-over overlay."""
    JumpStarted, JumpEnded, TrickPerformed, _ = _events()
    app.popups.feed([JumpStarted(1), TrickPerformed("close_call", 90.0),
                     JumpEnded(_result(banked=False, tricks=(("close_call", 90.0),)))])
    app.world.end_reason = type(app.world.end_reason)(1)  # DEATH_BODY
    app.world.death_zone = "roof"
    app.world._state = app.world._snapshot()
    monkeypatch.setattr(app.popups, "draw", lambda surf: (_ for _ in ()).throw(AssertionError))
    app.draw(pygame.Surface((960, 540)))  # must not call popups.draw once the run is over
