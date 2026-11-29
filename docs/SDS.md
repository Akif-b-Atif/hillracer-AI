# Hill Flip Racer: Software Design Specification

**Version:** 1.6 · **Status:** Approved, M4 complete (including the M3.1 feel pass, see `PLAYTEST_NOTES.md`) · **Platform:** Python 3.11+ · **Physics:** Pymunk (Chipmunk2D) · **Viewer:** Pygame

---

## 1. Overview

### 1.1 Concept
A 2D side-view physics driving game on procedurally generated, smooth but wild hills. The player controls only the car's rotation with two keys. Fuel drives speed; speed creates airtime; airtime allows tricks; tricks, once landed, convert into fuel. The objective is to travel as far as possible without dying.

### 1.2 Goals
1. A fun, finicky, skill-based game for humans.
2. A clean, fast, deterministic simulation that an AI can train against to maximize distance.
3. Humans and the AI use the identical simulation and input interface.

### 1.3 Non-goals (v1)
Multiplayer, unlockables or progression, car customization, audio polish, mobile controls.

---

## 2. System Architecture

### 2.1 Layering
The simulation core has no dependency on rendering, wall-clock time or input devices.

```
[Keyboard] ─┐
            ├─► Action (0..3) ─► Simulation Core ─► SimState ─┬─► Pygame Viewer / HUD
[AI Agent] ─┘                                                 ├─► Gym Env (obs, reward)
                                                              └─► Replay Recorder
```

### 2.2 Module layout
```
hillflip/
  sim/
    config.py       # all tunable parameters (dataclasses, loadable from YAML)
    world.py        # Pymunk space, step loop, orchestration
    car.py          # chassis, wheels, suspension, drive, contact queries, render poses
    collision.py    # collision categories shared by car and terrain
    terrain.py      # seeded chunked terrain generator + collision geometry
    controls.py     # tilt torque model (ramps, press overshoot, release)
    fuel.py         # fuel burn, speed target, barrels
    airtime.py      # jump lifecycle: debounce, rotation accumulation, landing window
    tricks.py       # trick detectors (live events + touchdown judgments)
    landing.py      # landing grade evaluation
    scoring.py      # style points, fuel conversion, run totals
    events.py       # events emitted each step (never feed back into the sim)
    state.py        # Action enum, SimState snapshot (immutable per step)
    determinism.py  # rollout + running state digest (determinism harness)
    replay.py       # (config hash, seed, actions) record / load / verify
  env/
    gym_env.py      # Gymnasium environment (HillFlipEnv)
    observation.py  # observation vector builder
    rewards.py      # selectable reward modes
  viewer/
    terrain_view.py # color-coded terrain debug viewer + headless screenshots (M1)
    app.py          # Pygame window, camera, input for the car game
    render.py       # car, particles, shared drawing helpers
    hud.py          # fuel gauge, score, trick popups, landing grade
  tools/
    view_terrain.py      # terrain viewer CLI (interactive or --screenshot)
    play.py              # human play
    watch.py             # watch trained agent or replay
    train.py             # RL training script (later milestone)
    benchmark.py         # steps/sec measurement
    bots.py              # LevelBot / FlipBot: scripted drivers for tests and fairness checks
    render_run.py        # render a no-input run to an image
    check_determinism.py # cross-run and cross-process determinism check (CI)
    dump_config.py       # regenerate configs/default.yaml
tests/
```

### 2.3 Determinism requirements
- Fixed timestep: **dt = 1/60 s**, with a fixed number of solver iterations. No variable time steps in the sim.
- All randomness is derived from the run seed. The `World` owns one seeded `numpy.random.Generator` (spawn jitter, barrels). Terrain does **not** touch it: base hills use a stateless integer hash of `(seed, octave, lattice index)` and features use counter-based per-chunk streams `default_rng([seed, chunk])`, so terrain is random-access and independent of query order. Nothing depends on wall-clock time.
- A run is fully reproducible from `(config, seed, action sequence)`. Replays store exactly this.
- Rendering never mutates sim state. The viewer may run at any frame rate: it draws a blend of the last two simulation steps (`CarPose` interpolation), so uneven frame pacing never shows up as jitter. Events (`sim/events.py`) are outputs only and cannot affect the simulation.

---

## 3. Physics Model

Units are SI (metres, seconds, kilograms). The viewer scales 1 m = 56 px by default and the camera zooms out with speed and height.

### 3.1 Car (rigid body with suspension)

| Part | Description |
| --- | --- |
| Chassis | One body, 2.4 m × 0.7 m, mass 120 kg. Three distinct collision shapes: **hood**, **roof** and **rear** |
| Wheels | 2 circles, r = 0.45 m, mass 15 kg each, friction 1.5, wheelbase 2.0 m (overhangs only 0.2 m) |
| Suspension | Groove joint plus damped spring per wheel: stiffness 8000, damping 1100 (damping ratio about 0.7), 0.45 m travel, rest length 65% of travel. About 0.6 m of hull clearance at rest |
| Drive | Per-wheel motor torque toward a target speed set by fuel, applied only to wheels that are touching the ground (see 4.4) |

**Implementation notes.** The hull is three polygons on one chassis body (mass and moment set explicitly). All car shapes share one collision group, so the car never collides with itself. Terrain collision segments are shifted down by their radius so the collision surface equals `h(x)`.

- **Substeps (M3.1).** Each 60 Hz step runs 4 Pymunk substeps with 10 solver iterations each. This is what makes the springs and contacts smooth (vertical jitter on a flat road fell from 11.4 mm to 1.3 mm); more substeps help less and cost more, fewer visibly hop.
- **Wheel contact is measured by distance, not by collision arbiters.** A tire is "touching" within 0.04 m of the ground and stays touching until 0.08 m (hysteresis). Arbiters flicker for a resting wheel, which used to toggle the motor and the tilt authority every few frames.
- **Forgiving hull rule (M3.1).** Hull contact is fatal only if it lasts 0.10 s or hits with at least 220 N·s of impulse in a single substep. A brush against a crest, or a brief scrape while landing, is survivable. Hull friction is low (0.3) so a scraping hood slides instead of tripping the car. A hard hit or sustained contact (for example, landing on the roof) still ends the run.
- **Geometry rationale.** With 0.2 m overhangs (down from 0.5 m) and 0.6 m of clearance (up from 0.47 m), a nose-down or nose-up landing no longer drives a hull corner into the ground. In testing, drops pitched up to ±60° off level were survived; landings 35° off level grade C and 45° or worse grade F.
- Contacts that matter for scoring come from the same distance query, and hull clearance (used for close calls) is an exact point query per hull corner that bails out early when the car is more than a few metres up.

Collision categories: `WHEEL`, `BODY` and `TERRAIN`. `WHEEL`-terrain contact is safe. `BODY`-terrain contact follows the forgiving rule above (see 7).

### 3.2 Gravity and air
Gravity is about 12 m/s² (slightly arcade-heavy, tunable). There is small linear air drag, and angular drag is **zero** in free-spin so angular momentum is preserved.

**Implementation note (found in M0):** Pymunk's `space.damping` also damps angular velocity, so it must not be used for air drag. `space.damping` is fixed at 1.0 and linear drag is applied manually to body velocity each step. A test asserts that free-spin angular velocity is conserved while airborne (total angular momentum of the car, wheels included).

### 3.3 Terrain
The terrain is a 1D heightfield `h(x)`, simulated as a polyline of static `Segment` shapes at 0.5 m resolution (`TerrainCollider` keeps 1 chunk behind and 2 ahead of the car, and builds new chunks a slice at a time over several steps so there is no frame hitch). `h(x)` is C1-continuous everywhere, which a test verifies at every feature knot, feature edge and chunk boundary.

**Layers.** `h(x) = base hills + level offset + features`.

1. **Base hills.** A sum of 4 octaves of smooth value noise (quintic-interpolated hash lattice). Defaults: 4.5 m amplitude and 150 m wavelength for the first octave, with each further octave at 0.4× amplitude and 0.5× wavelength. The hills fade in after a **flat 30 m spawn zone** (over 400 m) and grow with distance (difficulty ×1.0 rising 0.15 per km, capped at ×2.0). Terrain left of the start is flat.
2. **Level offset.** Long descents and climbs permanently change the ground level. Offsets accumulate chunk by chunk, are biased back toward zero beyond ±25 m, and hard-limited to ±45 m, so the course cannot drift away or reach the kill plane.
3. **Features.** Each 200 m chunk is populated from its own seeded stream with 3 to 5 non-overlapping features (more at high difficulty), spaced 8 to 28 m apart and kept 10 m clear of the chunk edges. Together with the whoops below this gives a rise or fall of at least 1 m about every 45 m (measured: 22 to 24 direction changes per km, up from about 10 before the feel pass).

**Feature types** (color in the debug viewer in brackets). Sizes are drawn from tunable ranges, biased toward the high end as difficulty rises.

| Feature | Shape | Purpose |
| --- | --- | --- |
| **Launch ramp** (orange) | Convex rise of 1.8 to 3.6 m at a 24° to 35° lip angle, then a sharp rounded crest and drop | Airtime, flips |
| **Gap / valley** (red) | Steep entry wall (28° to 42°), flat floor 8 to 20 m wide, 3 to 6 m deep, climbable exit (16° to 24°) | Gap jump. Generated gaps always meet the SDS 5.2 minimums |
| **Long descent** (blue) | Permanent 6 to 20 m drop at 16° to 30° | Slope match (needs a descent steeper than 15°) |
| **Long climb** (teal) | Permanent 6 to 20 m rise at 10° to 20° | Momentum test, and the counterweight that keeps the level bounded |
| **Plateau** (green) | Base hills blended smoothly to a flat shelf over 30 to 60 m | Rest stretch, safe landing |
| **Whoops** (purple) | A row of 3 to 6 smooth sine bumps, 1.0 to 2.4 m high, 22 to 38 m apart, fading in and out | Frequent ups and downs, small jumps, handsfree chances |
| *Plain hills* (grey) | The base layer alone | Terrain between features |

**Solvability.** The base hills have an analytic worst-case slope bound, `d_cap · Σ 3.75·a/w + envelope and difficulty terms`, which is checked against `max_drivable_slope_deg` (40°) at construction, so a config whose hills could produce an unclimbable wall fails to load. Features are then validated in context at 0.25 m resolution against the uphill limit (40°) and a separate downhill limit (60°, since a cliff-like drop is survivable). A failing feature is re-rolled up to 4 times, then dropped. Because the base layer alone is always within limits, a chunk can never end up unwinnable.

**Collision notes.** Segments carry a 0.1 m radius for thickness. `Segment.set_neighbors` is deliberately not used: in testing it let bodies fall through the ground.

---

## 4. Controls, Fuel and Speed

### 4.1 Input / action space
Two keys produce 4 discrete actions, identical for humans and the AI.

| Action | Keys | Effect |
| --- | --- | --- |
| 0 | none | Free rotation. Angular momentum is conserved. This is the only state in which **handsfree** can be earned |
| 1 | tilt-up | Applies torque to raise the hood |
| 2 | tilt-down | Applies torque to lower the hood |
| 3 | both | Active angular damping. It reduces angular velocity but not instantly, so timing matters |

### 4.2 Torque model (the "finicky" feel, but deterministic)
- Torque is applied to the chassis, scaled by an **air factor**: 1.0 airborne, 0.05 on the ground (keys barely matter there). Authority fades in over 0.08 s after leaving the ground, and drops back within 0.03 s on contact, so there is no torque cliff at takeoff.
- **Tilt-down** is deliberately volatile: roughly 1.35× the peak torque of tilt-up, a faster ramp-up (0.10 s vs 0.18 s), and a small overshoot (a 20% torque spike on key press that decays over 0.12 s). A tap nudges, a hold spins hard.
- **Tilt-up** is smoother and gentler, so the two keys feel different.
- The torque ramp state is part of `SimState` (so the AI can observe it) and deterministic. There is **no random noise** anywhere in the controls.
- **Both-keys damping:** angular velocity is multiplied by a decay factor per step (default 0.88 per step at 60 Hz), tunable.

**Implementation.** `TiltController` (`sim/controls.py`) keeps a ramp level per key. Defaults (made more forgiving in the M3.1 feel pass; the original M3 values were 900/1,440 N·m, 0.08 s ramp, +35% spike, 0.90 damping):

| Parameter | Tilt-up (hood up) | Tilt-down (hood down) |
| --- | --- | --- |
| Peak torque | 850 N·m | 1,148 N·m (1.35×) |
| Ramp to peak | 0.18 s | 0.10 s |
| Press overshoot | none | +20%, decaying linearly over 0.12 s, re-fired on every new press |
| Release | falls to zero over 0.08 s | same |

BOTH keys apply no tilt torque and damp the chassis spin by 0.88 per step. The ramp levels are part of `SimState` (`tilt_up`, `tilt_down` including the overshoot), so the AI can observe them. Measured feel (car held high in the air, no other forces): holding tilt-down completes a front flip in about 1.08 s and tilt-up a back flip in about 1.28 s; a 0.1 s tap of tilt-down produces about 3.4× the spin of the same tap of tilt-up; holding both keys stops a flip-speed spin in about 0.75 s. These numbers are first-pass and need your hands-on playtesting (see `PLAYTEST_NOTES.md`).

### 4.3 Fuel

| Parameter | Default |
| --- | --- |
| Tank capacity | 100 units (starts full) |
| Burn rate | `0.8 + 0.02 × speed` units/s (speed in m/s), burning only while moving |
| Target: sloppy play, no tricks | Run ends in about 70 to 100 s |
| Barrels | +25 or +50 (about 60/40 weighted), spawn roughly every 300 to 500 m, reachable on the ground or low in the air |
| Style fuel | Capped per jump at 35 units (see 6.3) |

### 4.4 Fuel → speed
The drive target speed is a smooth, saturating function of fuel:

`v_target = v_min + (v_max − v_min) × (fuel / 100)^0.6`

Defaults: `v_min = 6 m/s`, `v_max = 28 m/s`. At fuel = 0 the motor cuts out and the car coasts. The run ends on **stall**: speed under 0.5 m/s for 2 s (or any death).

**Implementation.** Each grounded wheel (distance-based contact, see 3.1) is torqued by a proportional controller, `τ = clamp(gain × (ω_target − ω), −320, +160) N·m` (gain 8; the +160 side is a braking limit at half of max torque, so the car can exceed `v_target` downhill but is never driven past it). A wheel that is off the ground receives no torque: driving a wheel in the air spins it up and causes a bounce on landing, and it would also break free-spin momentum conservation. 30% of the motor's reaction torque is applied to the chassis (the nose lifts a little under hard acceleration; the original 100% caused wheelies and pitch oscillation). On flat ground the car reaches about 7 m/s after 1 s, 15 m/s after 2 s and 22 m/s after 4 s with no wheel hop and under 0.1° of pitch jitter.

**Snowball mitigation:** speed is capped at `v_max` by the motor, burn rises with speed, and style fuel has diminishing returns and per-jump caps (see 6.3).

---

## 5. Airtime and Trick Detection

### 5.1 Airtime tracking
A jump begins when **both wheels** lose contact for at least 3 consecutive steps (debounce), and ends at first wheel contact. Per jump the system records:

- Airtime `T` in seconds.
- Unwrapped chassis angle accumulator `θ_acc` (continuous rotation, signed). Nose-down rotation is **forward** (negative), nose-up is **backward** (positive).
- Timeline of rotation direction changes.
- Whether any key was pressed during the jump.
- Minimum clearance between each fatal zone and the terrain.
- Takeoff point and eventual landing point.

### 5.2 Trick definitions
All thresholds are tunable in `config.py`. Points are base values before multipliers.

| # | Trick | Detection | Base pts |
| --- | --- | --- | --- |
| 1 | **Frontflip** | Forward rotation of 330° or more completed in one jump (counted per full flip) | 100 |
| 2 | **Backflip** | Backward rotation of 330° or more completed in one jump | 100 |
| 3 | **Alternate flip** | Within **one jump**, a completed flip in one direction followed by a completed flip (330° or more) in the opposite direction. Awards a bonus on top of the two flips | +150 per reversal |
| 4 | **Inverted hold** | Chassis within ±45° of upside-down continuously for 0.6 s or more, plus points per additional 0.1 s | 80 + 10 per 0.1 s |
| 5 | **Handsfree** | No key held (action 0 only) for the **entire** jump, with airtime of 1.0 s or more | 120 |
| 6 | **Close call** | During the jump, a fatal zone (hood, roof or rear) passes within 0.15 m of the terrain without contact, **or** the landing's minimum chassis clearance is under 0.10 m while surviving | 90 |
| 7 | **Double flip** | 690° or more of rotation in one direction in one jump (replaces the single flip count for that rotation) | 350 |
| 8 | **Slope match** | At touchdown, chassis angle is within 10° of the terrain slope, the slope is a descent steeper than 15°, and airtime is 0.5 s or more | 150 |
| 9 | **Gap jump** | Jump clears a gap: terrain below the takeoff-to-landing line is more than 2.5 m deep over a span of 8 m or more | 200 |

Trick points only **bank** if the landing is survived. A crash banks nothing.

### 5.3 Combos (unique advantages)
Combos are checked at landing and grant temporary effects. Each combo has a short cooldown.

| Combo | Requirement | Effect |
| --- | --- | --- |
| **Momentum** | Alternate flip + landing grade A or S | +3 m/s speed impulse, then a 3 s boost to the speed target |
| **Efficiency** | Handsfree + close call in the same jump | 5 s of fuel burn reduced by 30% |
| **Grace** | Slope match + any flip | The next landing's grade is upgraded by one tier |
| **Overdrive** | Double flip + landing grade S | Style fuel cap raised by 50% for the next jump |

### 5.4 Terrain-dependent tricks
Slope match needs descents, gap jump needs valleys, and the double flip is only practical off large ramps or long airtime. This gives terrain-reading real value.

### 5.5 Implementation (M4)

- **Jump lifecycle** (`sim/airtime.py`). A jump starts after 3 consecutive airborne steps and ends at the first wheel contact. A landing then has a **0.25 s settle window**: it only counts if no hull part hits the ground inside it, so landing and then rolling onto the roof banks nothing. If the car bounces back into the air during the window, the landing is finalized and the bounce is a new jump. Hops shorter than 0.4 s with no tricks are not reported.
- **Rotation runs** (`sim/tricks.py`). The accumulated rotation θ is split into *runs*, rotation in one direction. A run ends when the car retreats more than 30° from its extreme, so small wobbles do not split a flip. A run of length L completes `floor((L + 30°) / 360°)` flips, so the first flip counts at 330°. One flip scores 100, two flips in one direction replace it with a double flip (350), and each flip beyond two adds 200. An **alternate flip** (+150) fires when a run in the opposite direction completes a flip after an earlier completed run in the same jump.
- **Inverted hold:** the chassis within ±45° of world-upside-down continuously for at least 0.6 s scores 80 plus 10 per extra 0.1 s; each separate hold scores.
- **Handsfree:** no key of any kind (BOTH counts) for the whole jump, with at least 1.0 s of airtime. It is announced live at 1.0 s and cancelled (and voided) if a key is touched afterwards.
- **Close call:** a hull corner passing within 0.15 m of the ground without contact during the jump, or within 0.10 m during the landing window. Clearance is the exact perpendicular distance from each hull corner to the terrain, once per jump.
- **Slope match** and **gap jump** are judged at touchdown from the terrain under the flight: slope match needs a descent steeper than 15°, the chassis within 10° of the slope, and at least 0.5 s of air; a gap jump needs terrain at least 2.5 m below the takeoff-to-landing line over a contiguous span of at least 8 m.
- **Events.** The sim emits `JumpStarted`, `TrickPerformed`, `TrickCancelled` and `JumpEnded` each step. They are outputs only (the HUD and analysis read them); the simulation state, not the events, is what replays and the AI see.

---

## 6. Landing, Scoring and Fuel Conversion

### 6.1 Landing grade
Evaluated at first wheel contact, using the wheel contact time gap `Δt`, chassis-vs-slope angle error `Δθ`, and vertical impact speed `v_y`.

| Grade | Condition | Multiplier |
| --- | --- | --- |
| **S** | `Δt` ≤ 0.03 s and `Δθ` ≤ 8° and `v_y` ≤ moderate | **2.0×** |
| **A** | `Δt` ≤ 0.08 s and `Δθ` ≤ 15° | 1.5× |
| **B** | `Δθ` ≤ 25° | 1.0× |
| **C** | `Δθ` ≤ 35° | 0.75× |
| **F** | Survived, but `Δθ` over 35°, or a fatal-zone clearance under 0.10 m, or a hard impact | **0.5×** |

The thresholds are tunable. If a fatal zone makes contact, the run ends (see 7).

### 6.2 Style score for a jump
```
style = (Σ trick base points + combo bonuses) × landing_multiplier × air_factor
air_factor = 1 + 0.4 × min(T, 6.0) ^ 0.8        # diminishing returns on airtime
```

### 6.3 Fuel conversion
```
fuel_gain = min(style × K, per_jump_cap)         # K = 0.04 (tunable), cap = 35 units
fuel = min(fuel + fuel_gain, 100)
```
The cap and the diminishing air factor prevent a single jump from refilling the tank and keep the economy balanced.

### 6.4 Tracked totals
Distance (the primary score), total style points, tricks landed, best landing grade, and longest airtime. The **final ranking metric is distance.**

### 6.5 Implementation (M4)

- The grade is computed at the **end of the settle window**, from the touchdown geometry: wheel gap (time between the first and second tire touching), chassis angle versus the terrain slope, vertical impact speed, and the closest hull clearance during the landing. **F** applies when the impact is above 14 m/s or the hull came within 0.10 m of the ground; **S** additionally needs a soft touchdown (at most 9 m/s). A tire that never touches down inside the window costs the A and S grades.
- `style = (base trick points) × landing multiplier × (1 + 0.4 × min(T, 6 s)^0.8)`, and `fuel gain = min(style × 0.04, 35)`, added to the tank (capped at capacity) when the landing is banked. Example from a test: a front flip with a grade A landing after 2.3 s of air is 100 × 1.5 × 1.77 = 266 style, about +10.6 fuel. A clean double flip is worth about +33.
- A crash banks nothing, but the lost base points are shown ("CRASH, lost 220 pts") so the risk is visible. Run totals (`ScoreBook`): style banked, jumps, tricks landed, best grade, longest airtime, per-trick counts.
- **Observation fields (for the AI).** `SimState` carries `air_time`, `rot_acc`, `inverted_s`, `pending_points`, `handsfree`, `total_style`, `jumps`, plus the tilt ramp levels and wheel contacts.

---

## 7. Death and Run End

The run ends when any of the following occur:
1. A `BODY`-class shape (hood, roof or rear) makes a **meaningful** contact with terrain: contact that lasts 0.10 s, or a single hit of at least 220 N·s (the forgiving hull rule, see 3.1). A brief brush is survivable.
2. A stall: speed under 0.5 m/s for 2 s.
3. The car falls below a kill plane (a safety net for terrain bugs).

The end reason is recorded in `SimState` (`DEATH_BODY`, `STALL`, `OUT_OF_BOUNDS`), and the world records which hull zone caused a body death (`death_zone`). The stall timer only starts once the car has moved forward (horizontal speed of at least 0.5 m/s), so the settling drop at spawn cannot trigger it.

---

## 8. AI Interface (Gymnasium)

### 8.1 Environment
`HillFlipEnv(gym.Env)` has `action_space = Discrete(4)` and `observation_space = Box(float32)`. It supports `reset(seed=...)` and a configurable **frame skip** (default 2, so the agent acts at 30 Hz). It runs headless with no Pygame import.

### 8.2 Observation vector (normalized)

| Group | Values |
| --- | --- |
| Velocity | vx, vy, speed |
| Orientation | sin(angle), cos(angle), angular velocity |
| Contact | front wheel grounded, rear wheel grounded, fatal-zone clearances (hood, roof, rear) |
| Suspension | front and rear compression |
| Resources | fuel fraction, air-factor state, current torque ramp (up, down) |
| Jump state | airborne flag, airtime so far, accumulated rotation θ_acc (scaled), current trick flags (flip direction state, inverted timer, handsfree-still-valid) |
| Terrain lookahead | height relative to the car at +5, +10, +20, +30, +45 and +60 m; slope at the car; slope at +10 m and +30 m |
| Barrels | relative x and y of the next barrel and its size (0 if none in range) |

Expected size is about 40 floats. An optional frame-stack wrapper is included.

### 8.3 Rewards
Selectable via config:

1. **`distance`** (default): reward = Δx per step, with a terminal penalty on death. This matches the final objective.
2. **`distance+style`:** adds a small shaping term for banked style fuel, to speed up learning tricks.
3. **`survival`:** a constant per-step reward, for debugging.

The terminal reason is exposed in `info`. Episodes are truncated at a configurable max distance or max steps.

### 8.4 Training notes (later milestone)
Recommended starting point: PPO via Stable-Baselines3 with vectorized environments (`SubprocVecEnv`) and frame stacking. Curriculum option: start with gentle terrain, ramp the difficulty by distance. **Performance target: at least 5,000 sim steps/s per core.**

---

## 9. Viewer and Human Play

### 9.1 Terrain debug viewer (M1)
`python -m hillflip.tools.view_terrain --seed N` opens a scrolling view of any seeded course with every generated feature color-coded (see 3.3), translucent bands and labels behind each feature, chunk boundaries, a distance ruler, and a HUD (seed, x, height, slope, difficulty, current feature). Keys: arrows or A/D scroll, mouse wheel zoom, N/P/R change seed, M toggles slope coloring (green flat, red steep uphill, blue steep downhill), L legend, C chunk lines, T labels. `--screenshot PATH` renders one frame headlessly and exits, and the same render path is covered by tests.

### 9.2 Playable game (M3, smoothed in M3.1, trick feedback in M4)
`python -m hillflip.tools.play --seed N` runs the game: a fixed 60 Hz simulation driven by an accumulator (frame gaps are clamped to 0.1 s), a smooth camera, and a clean terrain look (feature coloring can be toggled on with **F** for practice).

- **Smooth rendering.** The car is drawn from a blend of the last two simulation steps, so uneven frame pacing never shows as jitter (measured side-to-side wobble under uneven frames fell from 27 px to 2.3 px). The camera is frame-rate independent, follows the interpolated car, low-passes the speed and height that drive look-ahead and zoom, zooms out with speed and with height above the ground, and snaps to the pixel grid so terrain and car move together. Vsync is requested where available.
- **Controls:** Up/W hood up, Down/S hood down, both to stop the spin, neither to spin freely. **R** next seed, **Backspace** retry, **Tab** debug panel, **F** terrain feature overlay, **Space** pause, **Esc** quit.
- **HUD:** distance, banked style with a pending counter, fuel gauge (green above 50%, amber above 25%, red below), speed in km/h, airtime counter, and key indicators. A game-over overlay shows the cause, which hull part hit, distance, time, style, jumps, best landing and longest air.
- **Live trick feedback (M4).** Tricks appear as they happen: a toast ("FRONT FLIP +100"), a "THIS JUMP" list with the running base points (a double flip replaces the single flip, a cancelled handsfree disappears), and on landing a large grade letter with the arithmetic and the fuel earned ("A: 100 x1.5 landing x1.77 air = 266 style, +10.6 FUEL"), or "CRASH" with the points lost.
- **Debug panel (Tab):** tilt ramp bars (including overshoot), spin rate, angle, omega, wheel contacts, velocity, ground height and slope, difficulty, step count, air time, rotation this jump, inverted time and handsfree. It shows what the AI will later observe.
- **Replays:** every run records its input and is saved on game over as `replays/seed<N>_<distance>m.json` (config hash, seed, actions, final state digest). A test verifies that a recorded session replays bit-for-bit.
- **Headless frames:** `--screenshot PATH` with `--steps` and `--script "down:22,both:10"` renders a frame after scripted input, for docs and visual checks.

### 9.3 Viewer requirements (original design)

- Pygame window at 60 FPS with a side-scrolling camera that follows the car with look-ahead and zooms out slightly with speed.
- Keys: **Up arrow / W** = tilt-up, **Down arrow / S** = tilt-down, both = damping. **R** restarts with a new seed, **Esc** quits.
- HUD: distance, fuel gauge (colour-coded), current style points, animated trick popups, landing grade letter (S/A/B/C/F) with the multiplier, active combo icons.
- Debug overlays (toggle): wheel contact points, clearance rays, θ_acc, observation vector, terrain lookahead samples.
- **Watch mode:** loads a trained policy or replay file and renders it, with a speed control (1×, 4×, max).
- **Replay:** saved as `(config hash, seed, action list)`. Deterministic playback is checked by the tests.

---

## 10. Configuration and Tunables

All parameters live in `sim/config.py` as dataclasses, loadable from YAML (`configs/default.yaml` is generated from the defaults and kept in sync by CI). Unknown keys are rejected so typos fail loudly. Key groups: car geometry and masses, suspension, torque model (peak, ramp, overshoot, damping), gravity and drag, fuel economy (capacity, burn, `v_min`, `v_max`, barrel sizes and spacing), terrain (octaves, amplitudes, feature weights, difficulty ramp), trick thresholds and points, landing thresholds, scoring (`K`, cap, air-factor coefficients), and combo effects. Every value cited in this document is a **default to be tuned in playtesting**, not a fixed rule.

---

## 11. Testing Strategy

| Area | Test |
| --- | --- |
| Determinism | The same `(seed, actions)` produces a bit-identical state hash after N steps, run twice, and across separate processes with different `PYTHONHASHSEED` values |
| Terrain | Same seed gives identical terrain regardless of query order; C1 slope continuity at every knot, feature edge and chunk boundary; slopes never exceed the uphill and downhill limits across many seeds; the base-slope bound is enforced at construction; level offset stays within limits and above the kill plane; all feature kinds appear, never overlap, and stay clear of chunk edges; generated gaps meet the gap-jump minimums; descents can reach slope-match steepness; the collider streams chunks and matches `h(x)`; terrain never consumes the world RNG |
| Viewer | Headless screenshots contain the feature colors; slope mode omits feature overlays; the interactive loop handles key events |
| Controls | Up ramps smoothly with no overshoot; down is stronger, faster and spikes on every press; release decays quickly; BOTH applies no tilt torque; tap response of down is more than 3× up; the controller is deterministic; ramp levels appear in the state; ground contact scales torque down; front flip is faster than back flip and BOTH stops the spin; handsfree air time leaves rotation untouched |
| Game app | Fixed steps follow wall-clock time and huge gaps are clamped; keys become the recorded action; pause; game over saves a replay once and it verifies bit-for-bit; restart keys; HUD, debug panel and overlays draw; camera zooms out when high; the interactive loop runs headless |
| Tricks | Each detector on synthetic paths: the 330° flip threshold in both directions, double and triple flips replacing singles, alternate flip (and the near-misses that must not count), wobbles under 30° not splitting a run, inverted hold timing and window, handsfree start, cancellation and BOTH-counts-as-a-key, close call as a near miss and not a touch, slope match and gap jump conditions |
| Landing and scoring | Every grade band and multiplier, S needing a soft touchdown, hard impact or hull scrape forcing F, air-factor diminishing returns and cap, style formula, per-jump fuel cap, crash banking nothing, `ScoreBook` totals |
| Jump lifecycle | Debounce, rotation accumulation across ±π, settle window, crash in the air or in the window, bounce finalizing a landing, tiny hops ignored, wheels landing together vs apart, handsfree from debounce steps, live events before landing, clearance requested only when needed, slope-relative angle error |
| Jumps in the real sim | A bot-driven front flip, back flip and double flip are detected, graded, banked and converted to fuel (cap and tank limits respected); handsfree drop and key cancellation; roof landing banks nothing; the state exposes the jump readouts; hull clearance matches geometry; identical inputs give identical events |
| Feel (M3.1) | Zero wheel-contact flicker and sub-3 mm vertical jitter on flat ground and over hills; damping ratio in range; substeps are what smooth it; contact hysteresis; a brief hull brush survives, sustained or hard contact kills; landings up to 35° off level survive; a level-keeping bot survives the default terrain; terrain direction changes per km; whoops are compact, smooth at their ends and truly up-and-down |
| Viewer smoothness | Interpolation cuts side-to-side wobble below 4 px under uneven frames (and the test proves the wobble exists without it); pose blending takes the short way around; popup state and the actual pixels (regression for a silently missing popup layer) |
| Car | Settles on both wheels; accelerates toward the target speed and burns fuel; an empty tank cuts the motor; no wheel torque or motor reaction while airborne; wheel landings are safe; hull contact is fatal for several orientations and the end is sticky; kill plane; stall (and no stall before moving); contact flags in the state |
| Fuel/economy | Target speed is monotonic and bounded; burn is zero at rest and matches the SDS figure at 20 m/s. A no-trick bot dies within the target window (70 to 100 s) once the economy is tuned (M5) |
| Env API | The Gymnasium env passes `check_env`; observation bounds are respected |
| Performance | `benchmark.py` meets the steps/s target |

---

## 12. Development Milestones

| # | Milestone | Deliverable | Status |
| --- | --- | --- | --- |
| M0 | Project skeleton | Repo, config, CI, determinism harness | Done |
| M1 | Terrain | Seeded generator plus a debug viewer | Done |
| M2 | Car physics | Drivable car, suspension, fuel-based speed, death detection | Done |
| M3 | Controls feel | Full torque model; playable build with HUD, debug panel and replays | Done |
| M3.1 | Feel pass | Playtest feedback: smooth driving, sturdy forgiving car, smooth rendering, busier terrain, more forgiving controls | Done |
| M4 | Airtime, tricks, landings | All 9 tricks, grades, scoring, fuel conversion, live HUD popups | Done |
| M5 | Combos and barrels | Combo effects, barrel spawning, economy tuning | Next |
| M6 | Gym env | Observation, rewards, headless benchmark, random-agent baseline | |
| M7 | AI training | PPO baseline, curriculum, watch mode for the trained agent | |
| M8 | Polish and balance | Playtest tuning, replays, final tuning pass | |

---

## 13. Risks and Open Items

1. **Feel tuning is empirical.** The M3.1 pass was verified by measurement, not by hand. The torque, hull-grace and terrain-busyness numbers still need your playtesting (see the checklist in `PLAYTEST_NOTES.md`).
2. **Pymunk determinism** holds on the same machine and version. Cross-platform bit-exactness is not guaranteed, so pin the version and store it with replays.
3. **Reward hacking.** The agent may find unintended strategies (e.g. exploiting the damping brake). We'll monitor it with replays and adjust the config.
4. **Trick exploitability.** Combo and alternate-flip bonuses could dominate the economy. The per-jump caps and diminishing returns are the main safeguards, and they need playtesting.
5. **Sparse learning signal.** Trick-based fuel gain may be hard for RL to discover, so the `distance+style` reward mode and the terrain curriculum are included as mitigations.
6. **Hill wildness vs. guaranteed solvability.** Hill steepness is capped by the analytic slope bound, so wilder terrain comes from larger and longer hills, features and difficulty, not from steeper base noise. Tune amplitude and wavelength together, and expect `Terrain` to refuse configs that break the bound.
7. **Seams between collision segments.** Chunk polylines are made of 0.5 m segments with a small radius. In M2 the car rolls over chunk seams on flat ground and hills without snagging, but keep watching for bumps once speeds and jumps increase.
8. **Performance headroom.** With 4 physics substeps the sim runs at about 5,700 steps/s including terrain generation, only modestly above the 5,000 steps/s target. Per-step Python overhead (contact queries, jump tracking) dominates, not Pymunk. Trick detection is already included in that figure; the observation builder (M6) will add more. Likely mitigations: fewer queries per step, caching terrain lookahead, and running several environments in parallel.
9. **Forgiveness vs. challenge.** The forgiving hull rule and sturdy geometry make the car far harder to kill (a level-keeping bot now survives every tested seed for 90 s). If the game becomes too easy, tighten `hull_grace_s`, raise terrain difficulty, or let fuel pressure do the work (M5 economy tuning), rather than making the car fragile again.
10. **Very hard landings still grade F.** Drops from about 8 m or more bottom out the suspension and bring the hull within 0.10 m of the ground, which grades F and triggers a close call. This is physically consistent but may need a softer rule if players find it unfair.

---

## 14. Revision History

| Version | Change |
| --- | --- |
| 1.0 | Initial specification, approved |
| 1.1 | M0 complete. Added `determinism.py`, `replay.py` and tool modules to the layout (2.2); documented the manual air-drag requirement (3.2); expanded the determinism test (11); added milestone status (12) and the M2 performance risk (13) |
| 1.2 | M1 complete. Documented the implemented terrain model, feature table and solvability rules (3.3); random-access determinism for terrain (2.3); the terrain debug viewer (9.1); expanded terrain and viewer tests (11); new risks (13) |
| 1.3 | M2 complete. Implemented the car (3.1), per-wheel grounded drive and its tuning (4.4), death and stall details (7), car tests (11), and the performance headroom risk (13). Fixed two bugs found while tuning: the terrain collision surface sat one segment-radius above `h(x)`, and collision chunks did not cover x < 0 |
| 1.4 | M3 complete. Full tilt torque model with measured feel numbers (4.2), playable game, HUD, debug panel and replay saving (9.2), tilt levels added to the state, default zoom raised to 56 px/m, expanded control and app tests (11) |
| 1.5 | M3.1 feel pass from playtest feedback (see `PLAYTEST_NOTES.md`): 4 physics substeps, damping ratio 0.7, distance-based wheel contact with hysteresis, longer wheelbase with short overhangs and higher hull, forgiving hull rule, interpolated rendering and a calmer camera, whoops and busier terrain, more forgiving torque numbers, sliced collision-chunk building (3.1, 3.3, 4.2, 4.4, 7, 9.2) |
| 1.6 | M4 complete. Airtime tracker with settle window, nine tricks with live events, landing grades, style-to-fuel conversion, run totals, live HUD popups, scripted bots for testing (5.5, 6.5, 9.2, 11) |
