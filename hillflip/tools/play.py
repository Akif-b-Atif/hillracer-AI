"""Play the game.

Interactive:   python -m hillflip.tools.play --seed 1
Tuned values:  python -m hillflip.tools.play --config tuned.yaml     (T opens the tuning panel)
Screenshot:    python -m hillflip.tools.play --seed 1 --script "down:55,both:20" --debug \\
                   --screenshot out.png

``--script`` runs scripted input first ("action:steps" pairs, action = none|up|down|both),
which is handy for docs and for eyeballing the controls without a window.
"""

from __future__ import annotations

import argparse
import os

ACTIONS = {"none": 0, "up": 1, "down": 2, "both": 3}


def parse_script(text: str) -> list[int]:
    out: list[int] = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        name, _, n = part.partition(":")
        out.extend([ACTIONS[name.strip().lower()]] * int(n))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--no-replays", action="store_true", help="do not save a replay on game over")
    p.add_argument("--debug", action="store_true", help="start with the debug panel open")
    p.add_argument("--tune", action="store_true", help="start with the tuning panel open")
    p.add_argument("--config", metavar="YAML", help="YAML overrides, e.g. the panel's tuned.yaml")
    p.add_argument("--screenshot", metavar="PATH", help="render one frame headlessly and exit")
    p.add_argument("--script", default="", help='scripted input, e.g. "up:30,both:10"')
    p.add_argument("--steps", type=int, default=0, help="no-input steps before the script")
    args = p.parse_args()

    from hillflip.sim.config import SimConfig

    config = SimConfig.load_yaml(args.config) if args.config else None
    replay_dir = None if (args.no_replays or args.screenshot) else "replays"
    if not args.screenshot:
        from hillflip.viewer.app import run

        run(args.seed, args.width, args.height, replay_dir, config=config)
        return

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    from hillflip.viewer.app import GameApp

    pygame.display.init()
    pygame.font.init()
    try:
        app = GameApp(pygame, args.seed, config=config, replay_dir=None)
        app.show_debug = args.debug
        app.tuning.visible = args.tune
        dt = app.config.physics.dt
        for a in [0] * args.steps + parse_script(args.script):
            if app.world.state.done:
                break
            app.advance(bool(a & 1), bool(a & 2), dt)
            app.update_camera(dt)
        surf = pygame.Surface((args.width, args.height))
        app.cam_x, app.cam_y = app.world.state.x, app.world.state.y
        app.draw(surf)
        pygame.image.save(surf, args.screenshot)
        print(f"wrote {args.screenshot}: step {app.world.state.step}, "
              f"{app.world.state.end_reason.name}")
    finally:
        pygame.font.quit()
        pygame.display.quit()


if __name__ == "__main__":
    main()
