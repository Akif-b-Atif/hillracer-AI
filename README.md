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
| M1 Terrain generator + debug viewer | next |
| M2 to M8 (car, controls feel, tricks, combos, Gym env, PPO agent, polish) | see SDS section 12 |

`sim/world.py` currently holds a **placeholder** box on a flat floor so the determinism harness,
replay format and CI verify a real Pymunk step. M1 adds terrain and M2 the real car.

## Highlights

- **Deterministic by design.** Fixed timestep, one seeded RNG, no wall-clock time. A run is fully
  reproducible from `(config hash, seed, actions)`, verified bit-for-bit in-process and across
  processes in CI.
- **Headless sim core.** The viewer and the Gymnasium env are thin layers over the same simulation.
- **Config-driven.** Every tunable lives in typed dataclasses and YAML. Unknown keys are rejected,
  and the committed default config is checked against the code in CI.
- **Tested physics invariants.** For example, free-spin angular momentum is conserved while airborne,
  which caught a real Pymunk damping pitfall during M0 (see SDS 3.2).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # later milestones add the ".[viewer]" and ".[env]" extras
```

## Common commands

```bash
pytest                                                                  # unit tests
ruff check .                                                            # lint
python -m hillflip.tools.check_determinism --seeds 5 --steps 600 --subprocess   # determinism
python -m hillflip.tools.benchmark --steps 20000                        # headless steps/sec
python -m hillflip.tools.dump_config configs/default.yaml               # regenerate default config
```

CI (`.github/workflows/ci.yml`) runs lint, tests, the cross-process determinism check, and verifies
that `configs/default.yaml` matches the code, on Python 3.11 and 3.12.

## Project layout

```
hillflip/sim/      config, state, world, determinism harness, replay (+ stubs for later milestones)
hillflip/env/      Gymnasium environment (M6)
hillflip/viewer/   Pygame viewer (M1+)
hillflip/tools/    check_determinism, benchmark, dump_config (+ play/watch/train stubs)
configs/           default.yaml (generated from the dataclasses)
docs/              SDS.md
tests/             config, state, determinism, replay
```

## Development rules

- Fixed `dt = 1/60`, fixed solver iterations, no wall-clock time anywhere in `sim/`.
- All randomness comes from one seeded `numpy.random.Generator`.
- Do not use Pymunk's `space.damping` for drag: it also damps angular velocity. Drag is applied manually.
- The viewer reads `SimState` and never mutates the simulation.
- Replays record the Pymunk version. Bit-exact replays are guaranteed only on the same machine and
  Pymunk version, so the dependency is pinned to `>=7.0,<8`.
