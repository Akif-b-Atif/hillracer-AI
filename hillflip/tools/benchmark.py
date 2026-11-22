"""Headless steps/sec benchmark (SDS 8.4 target: >= 5,000 steps/s per core, by M6)."""

from __future__ import annotations

import argparse
import time

from hillflip.sim.config import SimConfig
from hillflip.sim.determinism import random_actions
from hillflip.sim.world import World


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    actions = random_actions(args.seed, args.steps)
    done = 0
    t0 = time.perf_counter()
    world = World(SimConfig(), args.seed)
    for a in actions:
        world.step(a)
        done += 1
        if world.state.done:
            world = World(SimConfig(), args.seed + done)
    dt = time.perf_counter() - t0
    print(f"{done} steps in {dt:.2f}s -> {done / dt:,.0f} steps/s")


if __name__ == "__main__":
    main()
