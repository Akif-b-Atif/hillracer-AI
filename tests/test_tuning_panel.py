"""M4.1 viewer: the live tuning panel, time scale, per-run config and the big-air camera."""

import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
pygame = pytest.importorskip("pygame")

from hillflip.sim.config import SimConfig  # noqa: E402
from hillflip.sim.replay import Replay  # noqa: E402
from hillflip.sim.tuning import BY_PATH, SETTINGS, get_value  # noqa: E402
from hillflip.viewer.app import GameApp  # noqa: E402

DT = 1.0 / 60.0
SIZE = (1280, 720)


@pytest.fixture()
def app(tmp_path):
    pygame.display.init()
    pygame.font.init()
    cfg = SimConfig()
    cfg.view.time_scale = 1.0
    a = GameApp(pygame, seed=0, config=cfg, replay_dir=str(tmp_path))
    yield a
    pygame.font.quit()
    pygame.display.quit()


def key(k, mod=0):
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=mod, unicode="")


def index_of(path):
    return next(i for i, s in enumerate(SETTINGS) if s.path == path)


# ---- time scale ------------------------------------------------------------------- #
def test_time_scale_slows_the_simulation_but_not_the_sim_itself(app):
    app.set_setting("view.time_scale", 0.5)
    app.advance(False, False, DT * 5.02)  # about 2.5 steps of sim time each
    app.advance(False, False, DT * 5.02)
    assert app.world.state.step == 5
    assert app.world.setting_log == []  # presentation only: never logged, never replayed


def test_the_default_time_scale_is_a_little_slow_motion():
    assert 0.6 <= SimConfig().view.time_scale < 1.0


# ---- settings: live vs next run ---------------------------------------------------- #
def test_a_live_setting_reaches_the_running_world_at_once(app):
    app.advance(False, False, DT * 5.01)
    app.set_setting("physics.gravity", 4.0)
    assert app.config.physics.gravity == 4.0 and app.world.config.physics.gravity == 4.0
    assert app.world.setting_log == [(5, "physics.gravity", 4.0)]


def test_a_run_plays_on_its_own_copy_of_the_config(app):
    assert app.world.config is not app.config
    app.set_setting("physics.gravity", 4.0)
    app.retry()
    assert app.world.config.physics.gravity == 4.0 and app.world.setting_log == []
    app.set_setting("physics.gravity", 3.0)
    assert app.world.config.physics.gravity == 3.0  # live again, on the new world only


def test_terrain_settings_wait_for_the_next_run(app):
    before = app.world.config.terrain.ramp_scale
    app.set_setting("terrain.ramp_scale", 1.5)
    assert app.pending_restart
    assert app.world.config.terrain.ramp_scale == before  # the ground under the car is unchanged
    assert app.world.setting_log == []
    app.retry()
    assert app.world.config.terrain.ramp_scale == 1.5 and not app.pending_restart


def test_unplayable_terrain_is_refused_and_the_old_settings_kept(app):
    app.set_setting("terrain.base_amplitude_m", 5.0)
    app.set_setting("terrain.difficulty_ramp_per_km", 0.3)
    app.retry()  # too steep to be climbable: must not crash the viewer
    assert app.notice_bad and "terrain refused" in app.notice_text
    assert get_value(app.config, "terrain.base_amplitude_m") == pytest.approx(
        SimConfig().terrain.base_amplitude_m)
    app.advance(False, False, DT * 5)  # and the game is still playable


def test_a_run_tuned_during_play_saves_a_replay_that_verifies(app):
    for i in range(60 * 120):
        if i == 90:
            app.set_setting("physics.gravity", 4.0)
            app.set_setting("scoring.fuel_per_style", 0.03)
        app.advance(False, True, DT * 1.0001)  # hood-down: a quick crash
        if app.world.state.done:
            break
    assert app.world.state.done and app.last_replay_path is not None
    rep = Replay.load(app.last_replay_path)
    assert [p for _, p, _ in rep.settings] == ["physics.gravity", "scoring.fuel_per_style"]
    assert rep.config_hash == SimConfig().hash()  # the config the run *started* with
    assert rep.verify(SimConfig())


def test_save_tuning_writes_only_the_changes(app, tmp_path):
    path = tmp_path / "tuned.yaml"
    app.set_setting("view.time_scale", SimConfig().view.time_scale)  # the fixture runs at 1.0
    assert app.save_tuning(str(path)) == {} and not path.exists()
    app.set_setting("physics.gravity", 3.0)
    app.set_setting("terrain.feature_density", 2.5)
    app.set_setting("view.time_scale", 0.6)
    changes = app.save_tuning(str(path))
    assert set(changes) == {"physics", "terrain", "view"}
    back = SimConfig.load_yaml(path)
    assert back.physics.gravity == 3.0 and back.terrain.feature_density == 2.5
    assert back.view.time_scale == 0.6 and back.car == SimConfig().car


# ---- the panel --------------------------------------------------------------------- #
def test_panel_keys_select_change_and_reset(app):
    p = app.tuning
    assert not p.visible
    p.handle_event(key(pygame.K_t), SIZE)
    assert p.visible
    here = index_of("fuel.v_max")
    p.sel = here
    base, step = app.config.fuel.v_max, BY_PATH["fuel.v_max"].step
    p.handle_event(key(pygame.K_EQUALS), SIZE)
    assert app.config.fuel.v_max == pytest.approx(base + step)
    p.handle_event(key(pygame.K_MINUS, pygame.KMOD_SHIFT), SIZE)
    assert app.config.fuel.v_max == pytest.approx(base - 4 * step)
    p.handle_event(key(pygame.K_0), SIZE)
    assert app.config.fuel.v_max == base
    p.handle_event(key(pygame.K_RIGHTBRACKET), SIZE)
    assert p.sel == here + 1
    p.handle_event(key(pygame.K_LEFTBRACKET), SIZE)
    p.handle_event(key(pygame.K_LEFTBRACKET), SIZE)
    assert p.sel == here - 1


def test_panel_keys_are_ignored_while_it_is_closed(app):
    assert not app.tuning.handle_event(key(pygame.K_EQUALS), SIZE)
    assert app.config.physics.gravity == SimConfig().physics.gravity


def test_values_stay_inside_their_limits(app):
    p = app.tuning
    i = index_of("physics.gravity")
    for _ in range(200):
        p.adjust(i, -1)
    assert app.config.physics.gravity == BY_PATH["physics.gravity"].lo
    for _ in range(200):
        p.adjust(i, 1)
    assert app.config.physics.gravity == BY_PATH["physics.gravity"].hi


def test_reset_all_restores_the_defaults(app):
    for i in range(len(SETTINGS)):
        app.tuning.adjust(i, 3)
    app.tuning.reset_all()
    assert all(get_value(app.config, s.path) == pytest.approx(get_value(app.defaults, s.path))
               for s in SETTINGS)


def test_clicking_a_slider_sets_the_value(app):
    from hillflip.viewer.tuning_panel import TRACK

    p = app.tuning
    p.visible = True
    p.layout(SIZE)
    row = next(r for r in p._rows if r.index == index_of("fuel.v_max"))
    s = BY_PATH["fuel.v_max"]
    x = p._x0 + TRACK[0] + TRACK[1] * 0.5
    down = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(x, row.y + 8), button=1)
    assert p.handle_event(down, SIZE)
    assert p.sel == row.index
    assert app.config.fuel.v_max == pytest.approx(s.snap((s.lo + s.hi) / 2), abs=s.step)
    up = pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(x, row.y), button=1)
    p.handle_event(up, SIZE)
    assert not p._dragging


def test_the_selected_row_stays_visible_on_a_short_window(app):
    p = app.tuning
    p.visible = True
    for _ in range(len(SETTINGS)):
        p.handle_event(key(pygame.K_RIGHTBRACKET), (640, 360))
        assert any(r.index == p.sel for r in p._rows)
    surf = pygame.Surface((640, 360))
    app.draw(surf)  # a tall panel on a small window must not raise


def test_the_panel_draws_pending_state_and_never_with_the_debug_panel(app):
    app.tuning.visible = True
    app.show_debug = True
    app.set_setting("terrain.ramp_scale", 1.6)
    surf = pygame.Surface(SIZE)
    app.advance(False, False, DT * 10)
    app.update_camera(DT)
    app.draw(surf)
    assert app.pending_restart


def test_the_hang_time_row_appears_in_the_live_jump_list(app):
    surf = pygame.Surface(SIZE)
    app.popups.hang = 0.0
    app.draw(surf)
    empty = pygame.image.tostring(surf, "RGB")
    app.popups.hang = 80.0
    app.popups.draw(surf)
    assert pygame.image.tostring(surf, "RGB") != empty


# ---- camera ------------------------------------------------------------------------ #
def test_the_camera_frames_both_the_car_and_the_ground_during_big_air(app):
    app.draw(pygame.Surface(SIZE))  # tells the camera the window size
    for b in app.world.car.bodies:
        b.position = (b.position.x, b.position.y + 60.0)
    app.advance(False, False, DT * 2.01)
    for _ in range(400):
        app.update_camera(DT)
    pose = app.render_pose()
    x, y = pose.chassis_pos
    ground = float(app.world.terrain.height(x))
    cx, cy = app.snapped_camera()

    def screen_y(world_y):
        return SIZE[1] / 2 - (world_y - cy) * app.cam_scale

    assert 0 < screen_y(y) < SIZE[1] and 0 < screen_y(ground) < SIZE[1]
    assert app.cam_scale < 0.25 * app.config.physics.px_per_m  # zoomed right out
