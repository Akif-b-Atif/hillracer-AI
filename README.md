# Hill Flip Racer

A 2D physics trick-racing game where fuel is speed, airtime is style, and style is fuel. The car
drives itself over procedurally generated hills; you only control its rotation with two keys. Fly
off ramps, flip, hold it upside down, land clean, and the style you bank refills the tank so you
can go further.

The project has two equal goals: a game that is fun for humans, and a **fast, fully deterministic
simulation** that a reinforcement-learning agent can train on to learn the tricks and maximize
distance. Humans and the agent use the same simulation and the same 4-action input interface.

**Docs:** [Software Design Specification](docs/SDS.md) · [Playtest notes](docs/PLAYTEST_NOTES.md)

## Status

| Milestone | State |
|---|---|
| M0 Skeleton, config, CI, determinism harness | done |
| M1 Seeded terrain generator + color-coded debug viewer | done |
| M2 Car physics: suspension, fuel-based speed, death and stall | done |
| M3 Tilt torque model and a playable game (HUD, debug panel, replays) | done |
| M3.1 Feel pass from playtesting: smooth, sturdy, forgiving, busier terrain | done |
| M4 Airtime, nine tricks, landing grades, style-to-fuel conversion, live popups | done |
| M5 Combos and barrels, economy tuning | next |
| M6 to M8 Gym env, PPO agent, polish | see SDS section 12 |

## Play

```bash
pip install -e ".[viewer]"
python -m hillflip.tools.play --seed 1
```

The car drives itself and fuel sets the target speed. You only control its rotation:

| Key | Effect |
|---|---|
| Up / W | tilt the hood up (smooth, gentle) |
| Down / S | tilt the hood down (stronger and faster, spikes on every press) |
| both | stop the spin (not instantly, so timing matters) |
| neither | spin freely on your momentum (needed for handsfree) |
| R / Backspace | next seed / retry the same seed |
| Tab | debug panel (tilt ramps, spin, contacts, jump state, terrain info) |
| F | show terrain features (ramps, gaps, descents, whoops) |
| Space / Esc | pause / quit |

On the ground the keys barely matter. In the air they flip the car. Tricks are shown live while you
are still in the air, and everything you did that jump is banked when you land:

| Trick | How |
|---|---|
| Front flip / back flip | 330° or more of rotation, hood-down or hood-up (100) |
| Double flip | 690° or more in one direction (350, replaces the single flip) |
| Alternate flip | a flip followed by a flip the other way in one jump (+150) |
| Inverted hold | upside down for 0.6 s or more (80 + 10 per extra 0.1 s) |
| Handsfree | no keys at all for a whole jump of 1 s or more (120) |
| Close call | a hull corner passes within 15 cm of the ground without touching (90) |
| Slope match | land aligned with a steep descent (150) |
| Gap jump | clear a deep, wide valley (200) |

`style = trick points × landing grade multiplier (S 2.0x … F 0.5x) × airtime factor`, and the style
converts to fuel (capped per jump so one jump can never refill the tank). A crash banks nothing and
shows what you lost. Every run is saved as a replay in `replays/` when it ends.

![A front flip in progress: live trick toast, "this jump" list and the debug panel](docs/images/gameplay.png)

![The landing summary: grade, the arithmetic, and the fuel it earned](docs/images/landing.png)

## Smooth by measurement

The first playtest found the car jittery, fragile and hard to flip. Rather than tuning by feel, each
complaint was traced to a measured cause and fixed, with regression tests
(see [docs/PLAYTEST_NOTES.md](docs/PLAYTEST_NOTES.md)):

| Metric | Before | After |
|---|---|---|
| Wheel contact changes, 4.5 s cruising on flat ground | 83 | **0** |
| Vertical jitter | 11.4 mm | **1.3 mm** |
| Car's on-screen side-to-side wobble under uneven frame pacing (peak) | 27 px | **2.3 px** |
| Level-keeping bot on the default terrain: seeds surviving 90 s (of 16) | 2 | **16** |
| Ups and downs of 1 m or more per km | about 10 | **about 23** |

"Before" for the survival row is the M3 car settings reconstructed on the same terrain, so the
difference comes from the car alone.

## Car

A rigid chassis with three separate hull zones (hood, roof, rear) on two sprung wheels. A wheel on
the ground is safe; sustained or hard hull contact ends the run (the zone that did it is
highlighted in yellow), but a brief brush is survivable.

![Car cruising on the flat spawn zone](docs/images/car_driving.png)

![Game over: which part hit, and what it cost](docs/images/car_death.png)

## Terrain

Procedural, smooth (C1-continuous), reproducible from a seed, and always solvable. The debug viewer
color-codes every generated feature:

![Terrain overview, color-coded](docs/images/terrain_overview.png)

![Terrain close-up with feature labels](docs/images/terrain_closeup.png)

Orange = launch ramp, red = gap/valley, blue = long descent, teal = long climb, green = plateau,
purple = whoops (rows of rolling bumps), grey = plain hills. Press `M` in the terrain viewer for a
slope heat view. See [SDS section 3.3](docs/SDS.md) for the model.

## Highlights

- **Deterministic by design.** Fixed timestep, one seeded RNG, no wall-clock time. A run is fully
  reproducible from `(config hash, seed, actions)`, verified bit-for-bit in-process and across
  processes in CI, including every trick and landing.
- **Headless sim core.** The viewer and the Gymnasium env are thin layers over the same simulation.
  The viewer draws a blend of the last two simulation steps so uneven frame pacing never shows as
  jitter.
- **Random-access terrain.** Terrain is a pure function of `(seed, x)` plus per-chunk counter-based
  streams, so any stretch can be generated in any order with identical results.
- **Solvable by construction.** Base hills carry an analytic slope bound enforced at load time, and
  every feature is validated against slope limits (re-rolled or dropped if it fails).
- **Config-driven.** Every tunable lives in typed dataclasses and YAML. Unknown keys are rejected,
  and the committed default config is checked against the code in CI.
- **Tested physics invariants.** Free-spin angular momentum is conserved while airborne, the
  suspension is well damped, contacts do not flicker, and a scripted level-keeping driver survives
  the default terrain, so "the car trips over nothing" cannot silently come back.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,viewer]"     # the Gymnasium extra ".[env]" arrives with M6
```

## Common commands

```bash
pytest                                                                  # unit and integration tests
ruff check .                                                            # lint
python -m hillflip.tools.check_determinism --seeds 5 --steps 600 --subprocess   # determinism
python -m hillflip.tools.benchmark --steps 20000                        # headless steps/sec
python -m hillflip.tools.dump_config configs/default.yaml               # regenerate default config
python -m hillflip.tools.view_terrain --seed 3                          # interactive terrain viewer
python -m hillflip.tools.view_terrain --seed 3 --x 1500 --screenshot out.png   # headless screenshot
python -m hillflip.tools.render_run --seed 0 --steps 150 --screenshot car.png    # render a no-input run
python -m hillflip.tools.play --seed 0 --steps 200 --script "down:400" --screenshot crash.png
```

`hillflip/tools/bots.py` has two scripted drivers used by the tests and for fairness checks:
`LevelBot` (lands level on the slope, never tricks) and `FlipBot` (performs N flips, then lands).

CI (`.github/workflows/ci.yml`) runs lint, tests, the cross-process determinism check, and verifies
that `configs/default.yaml` matches the code, on Python 3.11 and 3.12.

## Project layout

```
hillflip/sim/      config, state, world, car, terrain, controls, fuel, airtime, tricks, landing,
                   scoring, events, determinism harness, replay
hillflip/env/      Gymnasium environment (M6)
hillflip/viewer/   app (playable game), hud (HUD, popups, debug panel), render (car), terrain_view
hillflip/tools/    play, bots, check_determinism, benchmark, dump_config, view_terrain, render_run
                   (+ watch/train stubs)
configs/           default.yaml (generated from the dataclasses)
docs/              SDS.md, PLAYTEST_NOTES.md, images/
tests/             config, state, determinism, replay, terrain, car, controls, feel, tricks,
                   landing and scoring, airtime, jumps in the real sim, viewers, game app
```

## Development rules

- Fixed `dt = 1/60` with 4 physics substeps, no wall-clock time anywhere in `sim/`.
- All randomness comes from the run seed. Terrain must never consume the world RNG.
- Events (`sim/events.py`) are outputs only; they must never feed back into the simulation.
- Do not use Pymunk's `space.damping` for drag: it also damps angular velocity. Drag is applied manually.
- Never drive a wheel that is off the ground (it spins up and bounces on landing, and breaks free-spin
  momentum conservation).
- Measure wheel contact by distance with hysteresis, not by collision arbiters (they flicker).
- Do not use `Segment.set_neighbors` for terrain collision (it let bodies fall through the ground).
- The tilt controls must stay deterministic (no random noise): the volatility is mechanical and learnable.
- Draw the car from interpolated poses, and test what is *drawn*, not only the state behind it.
- Replays record the Pymunk version. Bit-exact replays are guaranteed only on the same machine and
  Pymunk version, so the dependency is pinned to `>=7.0,<8`.
