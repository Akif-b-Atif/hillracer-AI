"""Terrain debug viewer CLI.

Interactive:   python -m hillflip.tools.view_terrain --seed 3
Screenshot:    python -m hillflip.tools.view_terrain --seed 3 --x 600 --screenshot out.png
"""

from __future__ import annotations

import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--x", type=float, default=0.0, help="camera x in metres")
    p.add_argument("--scale", type=float, default=7.0, help="pixels per metre")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--mode", choices=["features", "slope"], default="features")
    p.add_argument("--screenshot", metavar="PATH", help="render one frame headlessly and exit")
    args = p.parse_args()

    from hillflip.viewer.terrain_view import run, save_screenshot

    if args.screenshot:
        save_screenshot(args.screenshot, args.seed, args.x, args.scale, args.width,
                        args.height, args.mode)
        print(f"wrote {args.screenshot}")
    else:
        run(args.seed, args.x, args.scale, args.width, args.height)


if __name__ == "__main__":
    main()
