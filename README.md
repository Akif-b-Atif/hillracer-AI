# Hill Flip Racer

A 2D physics trick-racing game where fuel is speed, airtime is style, and style is fuel. You steer
with two keys: tilt the hood up, tilt the hood down. Hold both to kill the spin, release both to
spin freely. Chain flips, inverted holds and terrain-specific tricks to keep the tank full and go as
far as you can.

The project has two equal goals: a game that is fun for humans, and a **fast, fully deterministic
simulation** that a reinforcement-learning agent can train on to learn the tricks and maximize
distance. Humans and the agent use the same simulation and the same 4-action input interface.

**Design document:** [docs/SDS.md](docs/SDS.md) (full Software Design Specification).

## Status

| Milestone | State |
|---|---|
| M0 Skeleton, config, CI, determinism harness | done |
| M1 Seeded terrain generator + color-coded debug viewer | done |
| M2 Car physics: suspension, fuel-based speed, death and stall | done |
| M3 Full tilt torque model and a playable game (HUD, debug panel, replays) | done |
| M4 Airtime tracking, tricks, landing grades, scoring | next |
| M5 to M8 (combos and barrels, Gym env, PPO agent, polish) | see SDS section 12 |

## Play

```bash
pip install -e ".[viewer]"
python -m hillflip.tools.play --seed 1
```

The car drives itself and fuel sets the target speed. You only control its rotation:

| Key | Effect |
|---|---|
| Up / W | tilt the hood up (smooth, gentle) |
| Down / S | tilt the hood down (volatile: strong, fast, spikes on every press) |
| both | stop the spin (not instantly, so timing matters) |
| neither | spin freely on your momentum |
| R / Backspace | next seed / retry the same seed |
| Tab | debug panel (tilt ramps, spin, contacts, terrain info) |
| F | show terrain features (ramps, gaps, descents) |
| Space / Esc | pause / quit |

On the ground the keys barely matter. In the air they flip the car, and landing on the hood, roof or
rear ends the run. Tricks, landing grades and style-to-fuel conversion arrive in M4, so for now fuel
only drains. Every run is saved as a replay in `replays/` when it ends.

![Mid-air front flip with the debug panel open](docs/images/gameplay.png)

## Car

A rigid chassis with three separate hull zones (hood, roof, rear) on two sprung wheels. Touching the
ground with a wheel is safe, touching it with any hull zone ends the run (the zone that did it is
highlighted in yellow):

![Car driving on the flat spawn zone](docs/images/car_driving.png)

![Hood-first landing off a long descent ends the run](docs/images/car_death.png)

## Terrain

Procedural, smooth (C1-continuous), reproducible from a seed, and always solvable. The debug viewer
color-codes every generated feature:

![Terrain overview, color-coded](docs/images/terrain_overview.png)

![Terrain close-up with feature labels](docs/images/terrain_closeup.png)

Orange = launch ramp, red = gap/valley, blue = long descent, teal = long climb, green = plateau,
grey = plain hills. Press `M` in the viewer for a slope heat view (green flat, red steep uphill,
blue steep downhill). See [SDS section 3.3](docs/SDS.md) for the model.

## Highlights

- **Deterministic by design.** Fixed timestep, one seeded RNG, no wall-clock time. A run is fully
  reproducible from `(config hash, seed, actions)`, verified bit-for-bit in-process and across
  processes in CI.
- **Headless sim core.** The viewer and the Gymnasium env are thin layers over the same simulation.
- **Random-access terrain.** Terrain is a pure function of `(seed, x)` plus per-chunk counter-based
  streams, so any stretch can be generated in any order with identical results.
- **Solvable by construction.** Base hills carry an analytic slope bound enforced at load time, and
  every feature is validated against slope limits (re-rolled or dropped if it fails).
- **Config-driven.** Every tunable lives in typed dataclasses and YAML. Unknown keys are rejected,
  and the committed default config is checked against the code in CI.
- **Tested physics invariants.** For example, free-spin angular momentum is conserved while airborne,
  which caught a real Pymunk damping pitfall during M0 (see SDS 3.2).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,viewer]"     # the Gymnasium extra ".[env]" arrives with M6
```

## Common commands

```bash
pytest                                                                  # unit tests
ruff check .                                                            # lint
python -m hillflip.tools.check_determinism --seeds 5 --steps 600 --subprocess   # determinism
python -m hillflip.tools.benchmark --steps 20000                        # headless steps/sec
python -m hillflip.tools.dump_config configs/default.yaml               # regenerate default config
python -m hillflip.tools.view_terrain --seed 3                          # interactive terrain viewer
python -m hillflip.tools.view_terrain --seed 3 --x 1500 --screenshot out.png   # headless screenshot
python -m hillflip.tools.render_run --seed 0 --steps 150 --screenshot car.png    # render a no-input run
python -m hillflip.tools.play --seed 8 --steps 740 --script "down:48" --debug --screenshot f.png
```

CI (`.github/workflows/ci.yml`) runs lint, tests, the cross-process determinism check, and verifies
that `configs/default.yaml` matches the code, on Python 3.11 and 3.12.

## Project layout

```
hillflip/sim/      config, state, world, determinism harness, replay (+ stubs for later milestones)
hillflip/env/      Gymnasium environment (M6)
hillflip/viewer/   app (playable game), hud, render (car), terrain_view (debug viewer)
hillflip/tools/    play, check_determinism, benchmark, dump_config, view_terrain, render_run (+ watch/train stubs)
configs/           default.yaml (generated from the dataclasses)
docs/              SDS.md, images/
tests/             config, state, determinism, replay, terrain, car, controls, viewers, game app
```

## Development rules

- Fixed `dt = 1/60`, fixed solver iterations, no wall-clock time anywhere in `sim/`.
- All randomness comes from one seeded `numpy.random.Generator`.
- Do not use Pymunk's `space.damping` for drag: it also damps angular velocity. Drag is applied manually.
- The viewer reads `SimState` and never mutates the simulation.
- The tilt controls must stay deterministic (no random noise): the volatility is mechanical and learnable.
- Never drive a wheel that is off the ground (it spins up and bounces on landing, and breaks free-spin momentum conservation).
- Terrain must never consume the world RNG, and `Segment.set_neighbors` must not be used for
  terrain collision (it let bodies fall through the ground).
- Replays record the Pymunk version. Bit-exact replays are guaranteed only on the same machine and
  Pymunk version, so the dependency is pinned to `>=7.0,<8`.
