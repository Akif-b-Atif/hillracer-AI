import os

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
pygame = pytest.importorskip("pygame")

from hillflip.viewer.terrain_view import (  # noqa: E402
    BASE_COLOR,
    FEATURE_COLORS,
    run,
    save_screenshot,
)


def _colors_in(path):
    img = pygame.image.load(str(path))
    w, h = img.get_size()
    found = set()
    for x in range(0, w, 2):
        for y in range(0, h, 2):
            c = tuple(img.get_at((x, y)))[:3]
            if c in FEATURE_COLORS.values():
                found.add(c)
    return found


def test_screenshot_shows_color_coded_features(tmp_path):
    out = tmp_path / "t.png"
    save_screenshot(str(out), seed=28, x=2000.0, scale=0.9, width=1500, height=560)
    assert out.stat().st_size > 5000
    found = _colors_in(out)
    assert len(found) >= 4, f"expected several feature colors, got {len(found)}"


def test_slope_mode_renders_without_feature_overlays(tmp_path):
    out = tmp_path / "s.png"
    save_screenshot(str(out), seed=28, x=2525.0, scale=4.0, mode="slope")
    assert out.exists()
    assert BASE_COLOR not in _colors_in(out)


def test_interactive_loop_runs_headless_and_handles_events():
    pygame.display.init()
    for key in (pygame.K_n, pygame.K_m, pygame.K_l, pygame.K_c, pygame.K_t, pygame.K_HOME):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
    pygame.display.quit()
    run(seed=1, x=500.0, width=640, height=360, max_frames=5)


def test_render_run_tool_draws_the_car(tmp_path):
    import subprocess
    import sys

    out = tmp_path / "run.png"
    env = {**os.environ, "SDL_VIDEODRIVER": "dummy", "PYGAME_HIDE_SUPPORT_PROMPT": "1"}
    subprocess.run(
        [sys.executable, "-m", "hillflip.tools.render_run", "--seed", "0", "--steps", "100",
         "--screenshot", str(out)],
        check=True, env=env, capture_output=True,
    )
    img = pygame.image.load(str(out))
    w, h = img.get_size()
    roof = (236, 110, 100)
    reds = sum(
        1 for x in range(0, w, 2) for y in range(0, h, 2) if tuple(img.get_at((x, y)))[:3] == roof
    )
    assert reds > 50, "expected the roof zone color to be drawn"
