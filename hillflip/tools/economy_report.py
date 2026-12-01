"""Measure the fuel <-> speed <-> airtime loop (M4.1 design target).

For each fuel level the tank is held fixed (so speed stays at that level) while a scripted driver
plays several seeds; the report shows how long its jumps are and what the fuel books say:

    burn  = fuel spent per second (the burn model at the car's actual speed)
    gain  = fuel earned from landed jumps per second (before the tank cap)
    net   = gain - burn:  > 0 means that fuel level pays for itself and climbs

The shape the game is built around: net is small or negative at low fuel (survival, so every
jump has to count) and strongly positive at high fuel (the high-speed loop).

    python -m hillflip.tools.economy_report [--seeds 8] [--seconds 60] [--config tuned.yaml]
"""

from __future__ import annotations

import argparse
import statistics as st
from dataclasses import dataclass

from hillflip.sim import fuel as fuel_model
from hillflip.sim.config import SimConfig
from hillflip.sim.events import JumpEnded
from hillflip.sim.world import World

from .bots import AirBot, LevelBot

BOTS = {"level": LevelBot, "air": AirBot}


@dataclass
class Row:
    fuel: float
    bot: str
    jumps: int
    air_med: float
    air_p90: float
    air_max: float
    speed: float
    burn: float
    gain: float
    deaths: int
    seconds: float

    @property
    def net(self) -> float:
        return self.gain - self.burn


def measure(config: SimConfig, fuel: float, bot_name: str, seeds=range(8),
            seconds: float = 60.0) -> Row:
    """Play ``seeds`` with the tank pinned at ``fuel`` and total up the books."""
    dt = config.physics.dt
    airs: list[float] = []
    speeds: list[float] = []
    burn = gain = total_s = 0.0
    deaths = 0
    for seed in seeds:
        world = World(config, seed)
        bot = BOTS[bot_name]()
        for _ in range(int(seconds / dt)):
            world.fuel = fuel
            state = world.step(bot.act(world))
            total_s += dt
            speed = world.car.speed
            speeds.append(speed)
            burn += fuel_model.burn_rate(speed, config.fuel) * dt
            for ev in world.events:
                if isinstance(ev, JumpEnded):
                    if ev.result.airtime >= config.landing.min_grade_air_s:
                        airs.append(ev.result.airtime)
                    if ev.result.banked:
                        gain += ev.result.fuel_gain
            if state.done:
                deaths += 1
                break
    airs.sort()
    pct = lambda p: airs[min(len(airs) - 1, int(p * len(airs)))] if airs else 0.0  # noqa: E731
    return Row(fuel, bot_name, len(airs), pct(0.5), pct(0.9), airs[-1] if airs else 0.0,
               st.mean(speeds), burn / total_s, gain / total_s, deaths, total_s)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--config", help="YAML overrides (for example the tuning panel's output)")
    p.add_argument("--fuel", type=float, nargs="*", default=[10, 25, 50, 75, 100])
    p.add_argument("--bots", nargs="*", default=["level", "air"], choices=sorted(BOTS))
    args = p.parse_args()
    cfg = SimConfig.load_yaml(args.config) if args.config else SimConfig()
    print(f"config {cfg.hash()}  gravity {cfg.physics.gravity}  v_max {cfg.fuel.v_max}")
    print(f"{'bot':6}{'fuel':>5}{'jumps':>6}{'air med':>9}{'p90':>6}{'max':>6}{'km/h':>6}"
          f"{'burn/s':>8}{'gain/s':>8}{'net/s':>7}{'dead':>6}")
    for bot in args.bots:
        for fuel in args.fuel:
            r = measure(cfg, fuel, bot, range(args.seeds), args.seconds)
            print(f"{bot:6}{fuel:5.0f}{r.jumps:6d}{r.air_med:9.1f}{r.air_p90:6.1f}{r.air_max:6.1f}"
                  f"{r.speed * 3.6:6.0f}{r.burn:8.2f}{r.gain:8.2f}{r.net:7.2f}{r.deaths:6d}")


if __name__ == "__main__":
    main()
