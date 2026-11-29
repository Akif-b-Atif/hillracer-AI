"""Render a no-input run to an image (headless): python -m hillflip.tools.render_run --seed 3 \\
--steps 240 --screenshot out.png. Handy for eyeballing car physics and for docs."""

from __future__ import annotations

import argparse
import os


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=240, help="steps to run (stops early at death)")
    p.add_argument("--scale", type=float, default=48.0)
    p.add_argument("--width", type=int, default=1200)
    p.add_argument("--height", type=int, default=520)
    p.add_argument("--screenshot", required=True, metavar="PATH")
    args = p.parse_args()

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    from hillflip.sim.state import EndReason
    from hillflip.sim.world import World
    from hillflip.viewer.render import draw_car
    from hillflip.viewer.terrain_view import TerrainView, ViewOptions

    world = World(seed=args.seed)
    for _ in range(args.steps):
        if world.step(0).done:
            break
    s = world.state

    pygame.display.init()
    pygame.font.init()
    try:
        surf = pygame.Surface((args.width, args.height))
        view = TerrainView(pygame)
        view.render(surf, world.terrain, s.x, s.y - 0.4, args.scale,
                    ViewOptions(legend=False, chunks=False, labels=False, hud=False))
        draw_car(pygame, surf, world.car, world.car.pose(), s.x, s.y - 0.4, args.scale,
                 world.death_zone)
        speed = (s.vx**2 + s.vy**2) ** 0.5
        status = "RUNNING" if s.end_reason == EndReason.RUNNING else (
            f"{s.end_reason.name} ({world.death_zone})" if world.death_zone else s.end_reason.name)
        lines = [f"step {s.step}  speed {speed:5.1f} m/s  fuel {s.fuel:5.1f}  "
                 f"wheels F{int(s.front_contact)} R{int(s.rear_contact)}  {status}"]
        for n, line in enumerate(lines):
            surf.blit(view.font.render(line, True, (225, 230, 240)),
                      (16, 14 + 22 * n))
        pygame.image.save(surf, args.screenshot)
    finally:
        pygame.font.quit()
        pygame.display.quit()
    print(f"wrote {args.screenshot}: {status} at x={s.x:.1f} m")


if __name__ == "__main__":
    main()
