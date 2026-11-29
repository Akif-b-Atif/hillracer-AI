# Playtest notes

Findings from hands-on playtesting, what caused them, what was changed, and the evidence that the
change worked. Each round is verified with measurements (and regression tests) rather than by feel
alone, and the SDS is updated to match.

## Round 1: M3 build (feel pass, "M3.1")

**Player feedback**

1. The car sometimes trips over nothing and dies. It feels fragile.
2. It is jittery even on smooth terrain; it needs to be perfectly smooth.
3. The car jitters up and down and side to side in the camera view just driving normally.
4. A single flip is nearly impossible: the hood touches the ground through the wheels because of the suspension.
5. The terrain should have ups and downs more often.
6. The controls should be a bit more forgiving.
7. Overall the game should feel smooth and fair.

### Root causes and fixes

| # | What was wrong (measured) | Fix | Where |
|---|---|---|---|
| 2 | The wheels were actually hopping: up to 9.6 cm off the flat ground and more than 3 cm for 21% of the time. The suspension spring was under-damped (damping ratio about 0.35) and, integrated explicitly at 60 Hz, it rang. Wheel contact (read from collision arbiters) flickered 83 times in 4.5 s, which toggled the drive torque on and off every few frames and fed the bounce. | 4 physics substeps per 60 Hz step; damping ratio about 0.7; wheel contact measured by distance to the ground with hysteresis instead of arbiters; motor reaction torque reduced to 30%; tilt authority fades in over 0.08 s after takeoff instead of switching. | `sim/world.py`, `sim/car.py`, `config.py` |
| 3 | Two causes. (a) The simulation steps at a fixed 60 Hz but the display does not, so some frames had 0 or 2 steps and the car visibly hitched sideways by up to 27 px. (b) The camera reacted to per-step speed and chassis bobbing, and its zoom followed the chassis height. | The car is drawn from a blend of the last two simulation steps (interpolation). The camera uses frame-rate-independent smoothing, low-passes the speed and height that steer zoom and look-ahead, and snaps to the pixel grid so terrain and car move together. Vsync is requested where available. | `viewer/app.py`, `viewer/render.py`, `sim/car.py` (`CarPose`) |
| 1, 4 | The hull sat only 0.47 m above the ground with 0.5 m overhangs beyond the wheels, the suspension bottomed out on hard landings, hull friction was 0.8 so a scraping hood grabbed the ground, and any single touch of the hull was instantly fatal. A hood-down press while the wheels were still on the ground (torque factor 0.15) also pitched the nose into the front wheel's bump stop. | Longer wheelbase (2.0 m) with short overhangs (0.2 m); larger wheels (r 0.45); hull raised to 0.6 m ground clearance; suspension travel 0.45 m; hull friction 0.3. A forgiving hull rule: hull contact only kills if it lasts 0.10 s or hits with at least 220 N·s in one step, so a brush is survivable. Ground tilt authority cut from 0.15 to 0.05. | `sim/car.py`, `sim/world.py`, `config.py` |
| 5 | Hills had a 260 m wavelength and faded in over 600 m, and features were sparse, so the first kilometre was nearly flat. | Hill wavelength 150 m, fade-in over 400 m, flat start 30 m. A new "whoops" feature (a row of 3 to 6 smooth rolling bumps), more features per chunk, tighter spacing, and a higher weight on bump-type features. The slope-solvability guarantee is kept. | `sim/terrain.py`, `config.py` |
| 6 | Tilt-down peak was 1.6× tilt-up with a 35% press spike; braking took about 0.8 s. | Peak ratio 1.35, spike 20%, slower 0.10 s ramp, 0.88 spin decay per step when both keys are held. The asymmetry (tilt-down still bites harder and spikes on every press) is kept on purpose. | `config.py` |

### Evidence

Measured with scripts that live in the repo (`tools/bots.py`, the regression tests in
`tests/test_feel.py`, `tests/test_app.py`).

| Metric | Before | After |
|---|---|---|
| Wheel contact changes, 4.5 s cruising on flat ground | 83 | **0** |
| Vertical jitter (RMS of motion above a 0.5 s average) | 11.4 mm | **1.3 mm** |
| Pitch jitter | 0.83° | **0.07°** |
| Wheels leaving a flat road | up to 9.6 cm, 21% of the time above 3 cm | never more than 2 cm |
| Car's on-screen side-to-side wobble under uneven frame pacing (peak / average) | 27 px / 9.5 px | **2.3 px / 0.7 px** |
| Level-keeping bot on the default terrain: seeds surviving 90 s (of 16) | 2 | **16** |
| Same bot: median distance | 157 m | **1,477 m** (about 15 jumps per run) |
| Landing survivable when pitched off level | not measured on the old car | survives ±60° in testing (graded C at 35°, F from 45°) |
| Ups and downs of at least 1 m, per km (first 500 m / 500 to 3,000 m) | 9.4 / 11.7 | **22.2 / 23.8** |
| Simulation speed (headless, including terrain) | about 7,100 steps/s with 1 substep (which visibly hops) | about 5,700 steps/s at 4 substeps (target 5,000) |
| Worst single-step time (frame budget is 16.7 ms) | about 14 ms hitch each time a terrain chunk was built | about 6 ms (chunk building is now spread over several steps) |

The "before" survival number uses a faithful reconstruction of the M3 car settings on the same
terrain, so the difference is entirely the car.

### Still to check by hand

- Whether tilt-down now feels forgiving enough, or still too sharp (the numbers are in `TorqueConfig`).
- Whether landings feel fair now that a brush no longer kills (`hull_grace_s`, `hull_death_impulse`).
- Whether the hills and whoops feel "often enough" or are now too busy.
- Real-display smoothness (vsync, high refresh rates). The judder test simulates uneven frames but
  cannot reproduce every GPU and window-manager combination.

### Lessons

- Smoothness bugs in physics games are usually a *combination* (under-damped spring, flickering
  contact, discrete render timing). Measuring each separately made them tractable.
- A fixed-step simulation needs render interpolation. Without it, uneven frame times look like
  jitter however good the physics is.
- A bug slipped in during this pass (the popup layer silently stopped being drawn) because tests
  only checked state, not pixels. There is now a pixel-level regression test for it.
