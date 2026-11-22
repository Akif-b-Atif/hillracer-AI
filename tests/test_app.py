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
    a = GameApp(pygame, seed=0, replay_dir=str(tmp_path))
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


def test_game_over_saves_a_replay_that_verifies_bit_for_bit(app, tmp_path):
    for _ in range(60 * 30):  # an uncontrolled car crashes within a few seconds
        app.advance(False, False, DT * 1.0001)
        if app.world.state.done:
            break
    assert app.world.state.done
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
    for _ in range(60 * 30):
        app.advance(False, False, DT * 1.0001)
        if app.world.state.done:
            break
    app.draw(surf)  # game-over overlay must not raise
    app.toggle_terrain_overlay()
    app.draw(surf)


def test_camera_zooms_out_when_the_car_is_high_above_the_ground(app):
    app.update_camera(DT)
    ground_scale = app.cam_scale
    for b in app.world.car.bodies:
        b.position = (b.position.x, b.position.y + 15.0)
    app.world.step(0)
    for _ in range(120):
        app.update_camera(DT)
    assert app.cam_scale < ground_scale * 0.8


def test_interactive_loop_runs_headless(tmp_path):
    run(seed=2, width=640, height=360, replay_dir=str(tmp_path), max_frames=5)
