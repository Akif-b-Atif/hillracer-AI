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

## Round 2: M4 build (big-air pass, "M4.1")

This was a playtest result, not a milestone. M5 (combos, barrels, economy tuning) follows it.

**Player feedback**

1. More airtime: bigger jumps off bumps, bigger bumps, more speed, or any mix. Maybe lower gravity a little.
2. Slow time down a little to make it more playable.
3. Make the settings that shape difficulty and playability adjustable in real time, so good defaults can be found by playing.
4. The terrain is boring: mostly plain ground with the odd bump. It should be a constant challenge.
5. The intended flow: **low fuel = low speed**, where every jump has to earn a little more fuel than it cost (a fight for survival); **high fuel = high speed**, where each ramp throws the car for 10 to 15 s, it lands, meets another ramp soon, and goes again. The same ramp must throw a slow car much less far.

### What the numbers said, and what changed

| # | What was wrong (measured) | Fix | Where |
|---|---|---|---|
| 1 | Hang time is `T = 2·v·sin(φ)/g`. At gravity 12 the best jump at full fuel was 2.3 s (median 0.9 s). A 10 to 15 s flight at a 30° ramp needs `g` of about 2.5 at 40 m/s; "a little less gravity" cannot get there, and it also fixes the touchdown speed (`g·T/2` into flat ground). | Gravity 12 to 2.5, top speed 28 to 42 m/s, ramps 2 to 7 m at 26° to 38° (were 1.8 to 3.6 m at 24° to 35°). Fuel-to-speed exponent 0.6 to 1.0 so a low tank is really slow (a quarter tank was already at 56% of top speed). | `config.py` |
| 1 | At low gravity grip is `mu·m·g`, and 400 N·m with 30% motor reaction put the car at its wheelie limit: the front wheel lifted at 30 m/s and 3 of 10 random-input runs tipped over on a flat road. More torque did not even make the car faster (30 m/s takes about 6 s either way). | Wheel friction 1.5 to 3.0, motor torque 320 to 300 N·m, reaction 30% to 10%. | `config.py`, `tests/test_feel.py` |
| 1 | A 10 s fall always lands at 10 m/s or more vertically, so the vertical-speed landing grade would give F to every big jump, however well it was lined up. | Impact is the speed *into the slope*. Landing on a descent that follows the flight path is about 0; a flat landing keeps the vertical speed; landing on the face of a ramp is worse. Thresholds 14/9 to 20/12 m/s. | `sim/airtime.py`, `sim/landing.py` |
| 4 | About 44% of the course was covered by features and a ramp came every 310 m (3.2 per km). | `feature_density` 2.0 (features per chunk and spacing / density), failed placements no longer eat the feature budget, ramp weight 1.8, whoops 3 to 5 bumps of 1 to 2.6 m. Now 63% covered, 7.5 ramps per km, about 40 ups and downs of 1 m or more per km. | `sim/terrain.py`, `config.py` |
| 5 | Almost all fuel came from tricks: a trickless flight paid nothing. With the new physics and the old K of 0.04, a no-trick bot broke even or better at 10% fuel (+0.08 to +0.60 fuel/s net depending on the hang pay, much of it from slope-match and handsfree bonuses it gets without trying), so there was no low-fuel struggle. Long flights paid with diminishing returns (exponent 0.8, cap 6 s), the opposite of a loop. | Hang time pays 32 points per second on its own; air bonus `1 + 0.25·T^1.2` up to 12 s; K 0.04 to 0.012. The landing multiplier is the big lever (a 10 s flight: +19 fuel with a B landing, the +35 cap with an S). | `sim/scoring.py`, `config.py` |
| 2 | Real time was too fast to read a 60 m jump. | `view.time_scale` 0.8, viewer only: it scales how fast wall-clock time feeds the step accumulator. It is outside the config hash and never reaches the sim, replays or the AI. | `viewer/app.py`, `config.py` |
| 1 | The camera zoomed out only to 50% and would have lost both the car and the ground in a 60 m jump. | Zoom out until car and ground both fit, aim between them when high, floor at 8% of base scale. | `viewer/app.py` |
| 3 | No way to try values. | A tuning panel (**T**): 23 sliders, live ones act on the next step, terrain ones on the next run, **K** saves only the changes to `tuned.yaml`. Live changes are logged per step and stored in replays (format 2) so tuned runs still replay bit for bit. | `sim/tuning.py`, `viewer/tuning_panel.py`, `sim/replay.py` |

Two bugs turned up on the way. `rollout` applied the tuning log to the caller's config object, so
recording a replay silently changed the config it was given (caught by the replay round-trip test; it
now works on a private copy, and the viewer gives each run a deep copy of the tuning config). And the
scripted level bot aimed at the slope half a second ahead, which is wrong for a 10 s flight; it now
aims at the predicted landing point, as a player does.

### Evidence

Measured with `tools/economy_report.py` and the regression tests in `tests/test_big_air.py`. Level-keeping
bot, tank pinned at the stated level, 8 seeds × 60 s, "before" is the M4 build measured on the same
terrain code path.

| Metric | Before (M4) | After (M4.1) |
|---|---|---|
| Hang time at full fuel, median / p90 / longest | 0.9 / 1.8 / 2.3 s | **4.5 / 10.1 / 12.4 s** |
| Hang time at 10% fuel, median / longest | 0.8 / 1.0 s | **2.1 / 4.6 s** |
| Jumps per minute at 10% / 100% fuel | 2.8 / 15.2 | 9.1 / 9.0 |
| Launch ramps per km | 3.2 | **7.5** |
| Course covered by features | 44% | **63%** |
| Ups and downs of 1 m or more, per km | 22 to 24 | **about 40** |
| Net fuel per second, no-trick bot, 10% fuel | +0.08 to +0.60 (new physics, old K 0.04) | **−0.19** |
| Net fuel per second, flipping bot, 10% / 25% / 100% fuel | not measured | **+0.09 / +0.98 / +1.52** |
| Mean speed at 10% / 100% fuel | 36 / 74 km/h | 27 / 67 km/h |
| Random-input runs that tip over on a flat road (of 10, 15 s) | 3 (with 400 N·m, 30%) | **0** |
| Level-keeping bot, seeds surviving 60 s (of 16, default terrain) | not applicable | **16** |
| Simulation speed | about 5,700 steps/s | **about 6,000 steps/s** |

Two things to say plainly. First, **the car's average speed did not go up** (67 against 74 km/h at a
full tank): it now spends most of its time in the air with no motor, and landing on rising ground
costs speed. The loop works through *launch* speed, which is what sets hang time. Second, the bots are
a proxy: a plain driver bleeding fuel at the bottom and a tricking driver just about breaking even is
the intended shape, but human play will differ, and that is what the panel is for.

### Tuning checklist (play with **T** open)

Move one slider at a time and watch fuel and flight length. Press **K** when it feels right and send
me `tuned.yaml`; those values become the new defaults.

- **Floatiness.** `gravity`: lower is longer and slower, higher is snappier with shorter flights. Touchdown speed grows with gravity times hang time.
- **How fast the car is at the top.** `top speed`, then `fuel -> speed curve` (above 1 keeps speed low until the tank is well filled).
- **Is low fuel a fight and high fuel a joy?** `fuel per style` is the master dial for generosity; `hang pay` and `air bonus curve` decide how much a *long* flight is worth against a short one; `burn per m/s` is the brake on the high-speed loop.
- **Do landings feel fair after a 10 s flight?** `hard landing` and `crash impulse`.
- **Terrain.** `terrain busyness`, `ramp size` and `bump size` apply on the next run (Enter restarts now). If a value is refused the panel says why.
- **Readability.** `time scale` (viewer only).

### Still to check by hand

- Whether 2.5 m/s² feels floaty-good or too floaty (see risk 11 in the SDS).
- Whether the flat-landing impact (about 12 m/s into the ground after a 10 s flight) feels fair, or the slope-match skill feels arbitrary.
- Whether the course is now too busy, or the low-fuel struggle too harsh or too gentle, for a human.
- Camera behavior at the top of a 60 m jump on a real display (the car is about 20 px long there).

### Lessons

- Hang time is linear in launch speed and inverse in gravity, so a design target stated in seconds of air fixes gravity and speed together; measure that arithmetic before tuning by feel.
- Changing the gravity constant invalidated tests that had silently baked in 12 m/s². The jump tests now specify a launch by hang time, so they survive any gravity setting.
- Anything that applies a log of changes to a config must own a copy of it.
