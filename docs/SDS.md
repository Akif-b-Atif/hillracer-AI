# Hill Flip Racer: Software Design Specification

**Version:** 1.7 · **Status:** Approved, M4 complete (including the M3.1 feel pass and the M4.1 big-air pass, see `PLAYTEST_NOTES.md`) · **Platform:** Python 3.11+ · **Physics:** Pymunk (Chipmunk2D) · **Viewer:** Pygame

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
    scoring.py      # style points (tricks + hang time), fuel conversion, run totals
    tuning.py       # playtest tuning registry: which settings are live, next-run or view-only (M4.1)
    events.py       # events emitted each step (never feed back into the sim)
    state.py        # Action enum, SimState snapshot (immutable per step)
    determinism.py  # rollout + running state digest (determinism harness)
    replay.py       # (config hash, seed, actions, tuning log) record / load / verify
  env/
    gym_env.py      # Gymnasium environment (HillFlipEnv)
    observation.py  # observation vector builder
    rewards.py      # selectable reward modes
  viewer/
    terrain_view.py # color-coded terrain debug viewer + headless screenshots (M1)
    app.py          # Pygame window, camera, input for the car game
    render.py       # car, particles, shared drawing helpers
    hud.py          # fuel gauge, score, trick popups, landing grade
    tuning_panel.py # live tuning panel: sliders for the difficulty and playability settings (M4.1)
  tools/
    view_terrain.py      # terrain viewer CLI (interactive or --screenshot)
    play.py              # human play
    watch.py             # watch trained agent or replay
    train.py             # RL training script (later milestone)
    benchmark.py         # steps/sec measurement
    bots.py              # LevelBot / FlipBot / AirBot: scripted drivers for tests and fairness checks
    economy_report.py    # fuel <-> speed <-> airtime loop report at pinned fuel levels (M4.1)
    render_run.py        # render a no-input run to an image
    check_determinism.py # cross-run and cross-process determinism check (CI)
    dump_config.py       # regenerate configs/default.yaml
tests/
```

### 2.3 Determinism requirements
- Fixed timestep: **dt = 1/60 s**, with a fixed number of solver iterations. No variable time steps in the sim.
- All randomness is derived from the run seed. The `World` owns one seeded `numpy.random.Generator` (spawn jitter, barrels). Terrain does **not** touch it: base hills use a stateless integer hash of `(seed, octave, lattice index)` and features use counter-based per-chunk streams `default_rng([seed, chunk])`, so terrain is random-access and independent of query order. Nothing depends on wall-clock time.
- A run is fully reproducible from `(config, seed, action sequence)`. Replays store exactly this, plus the **tuning log** (M4.1): any live setting changed during the run is recorded as `(step, setting, value)` and re-applied just before that step on replay, so a run tuned while playing still replays bit for bit. The config hash is the config the run *started* with, and `rollout` always works on a private copy of the config.
- Rendering never mutates sim state. The viewer may run at any frame rate: it draws a blend of the last two simulation steps (`CarPose` interpolation), so uneven frame pacing never shows up as jitter. Events (`sim/events.py`) are outputs only and cannot affect the simulation.

---

## 3. Physics Model

Units are SI (metres, seconds, kilograms). The viewer scales 1 m = 56 px by default and the camera zooms out with speed and height.

### 3.1 Car (rigid body with suspension)

| Part | Description |
| --- | --- |
| Chassis | One body, 2.4 m × 0.7 m, mass 120 kg. Three distinct collision shapes: **hood**, **roof** and **rear** |
| Wheels | 2 circles, r = 0.45 m, mass 15 kg each, friction 3.0 (M4.1: grip is `mu·m·g` and `g` is now low), wheelbase 2.0 m (overhangs only 0.2 m) |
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
Gravity is **2.5 m/s²** (M4.1; it was 12). Hang time is `T = 2·v·sin(φ)/g` for launch speed `v` and launch angle `φ`, and the touchdown speed *into* a flat landing is `g·T/2`, so the target of 10 to 15 s of air at high speed needs a low `g`: at 12 m/s² a 10 s flight would need a 60 m/s vertical launch. Because `T` is proportional to `v`, hang time also tracks speed, which is what drives the fuel loop (4.4, 6.3). There is small linear air drag (1% of speed per second; it bleeds speed during long flights), and angular drag is **zero** in free-spin so angular momentum is preserved. Gravity is re-applied every step so it can be changed live (9.4).

**Implementation note (found in M0):** Pymunk's `space.damping` also damps angular velocity, so it must not be used for air drag. `space.damping` is fixed at 1.0 and linear drag is applied manually to body velocity each step. A test asserts that free-spin angular velocity is conserved while airborne (total angular momentum of the car, wheels included).

### 3.3 Terrain
The terrain is a 1D heightfield `h(x)`, simulated as a polyline of static `Segment` shapes at 0.5 m resolution (`TerrainCollider` keeps 1 chunk behind and 2 ahead of the car, and builds new chunks a slice at a time over several steps so there is no frame hitch). `h(x)` is C1-continuous everywhere, which a test verifies at every feature knot, feature edge and chunk boundary.

**Layers.** `h(x) = base hills + level offset + features`.

1. **Base hills.** A sum of 4 octaves of smooth value noise (quintic-interpolated hash lattice). Defaults: 4.5 m amplitude and 150 m wavelength for the first octave, with each further octave at 0.4× amplitude and 0.5× wavelength. The hills fade in after a **flat 30 m spawn zone** (over 400 m) and grow with distance (difficulty ×1.0 rising 0.15 per km, capped at ×2.0). Terrain left of the start is flat.
2. **Level offset.** Long descents and climbs permanently change the ground level. Offsets accumulate chunk by chunk, are biased back toward zero beyond ±25 m, and hard-limited to ±45 m, so the course cannot drift away or reach the kill plane.
3. **Features.** Each 200 m chunk is populated from its own seeded stream with non-overlapping features, packed `feature_density` times as tightly as the base spacing (default 2.0: 4 to 14 m apart) and kept 10 m clear of the chunk edges. Failed placements (too long for the chunk, too steep) only use up a retry budget, so a busy setting is limited by space and not by bad rolls. Together with the whoops below this gives a rise or fall of at least 1 m about every 25 m (measured: about 40 direction changes per km, up from 22 to 24 after the feel pass and 10 before it) and a launch ramp about every 130 m (7.5 per km, up from 3.2).

**Playtest knobs (M4.1).** `feature_density` (features per chunk and spacing), `ramp_scale` (ramp height and length) and `bump_scale` (whoop amplitude) are plain multipliers on the ranges below. They are *next-run* settings: terrain is built once per run, so they apply when the next run starts (9.4).

**Feature types** (color in the debug viewer in brackets). Sizes are drawn from tunable ranges, biased toward the high end as difficulty rises.

| Feature | Shape | Purpose |
| --- | --- | --- |
| **Launch ramp** (orange) | Convex rise of 2 to 7 m at a 26° to 38° lip angle, then a sharp rounded crest and drop (weight 1.8, the most common feature) | Airtime, flips. The lip angle sets `φ` in the hang-time formula (3.2) |
| **Gap / valley** (red) | Steep entry wall (28° to 42°), flat floor 8 to 20 m wide, 3 to 6 m deep, climbable exit (16° to 24°) | Gap jump. Generated gaps always meet the SDS 5.2 minimums |
| **Long descent** (blue) | Permanent 6 to 20 m drop at 16° to 30° | Slope match (needs a descent steeper than 15°) |
| **Long climb** (teal) | Permanent 6 to 20 m rise at 10° to 20° | Momentum test, and the counterweight that keeps the level bounded |
| **Plateau** (green) | Base hills blended smoothly to a flat shelf over 30 to 60 m | Rest stretch, safe landing |
| **Whoops** (purple) | A row of 3 to 5 smooth sine bumps, 1.0 to 2.6 m high, 20 to 32 m apart, fading in and out | Frequent ups and downs, small jumps, handsfree chances. At speed every crest is a launch |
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

`v_target = v_min + (v_max − v_min) × (fuel / 100)^1.0`

Defaults: `v_min = 6 m/s`, `v_max = 42 m/s`, exponent 1.0 (linear; it was 0.6 until M4.1, which kept speed high on a nearly empty tank, the opposite of the intended low-fuel crawl). At fuel = 0 the motor cuts out and the car coasts. The run ends on **stall**: speed under 0.5 m/s for 2 s (or any death).

**Implementation.** Each grounded wheel (distance-based contact, see 3.1) is torqued by a proportional controller, `τ = clamp(gain × (ω_target − ω), −300, +150) N·m` (gain 8; the +150 side is a braking limit at half of max torque, so the car can exceed `v_target` downhill but is never driven past it). A wheel that is off the ground receives no torque: driving a wheel in the air spins it up and causes a bounce on landing, and it would also break free-spin momentum conservation. 10% of the motor's reaction torque is applied to the chassis (the nose lifts a little under hard acceleration; the original 100% caused wheelies and pitch oscillation). **Wheelie limit (M4.1):** roughly, the car can only accelerate at about `g · (CoM distance to the rear axle) / (CoM height)` before the nose lifts, and at 2.5 m/s² that is below what the tires could grip. With 400 N·m and 30% reaction the front wheel lifted at high speed and random keys on the ground tipped the car over, so the defaults are 300 N·m and 10%. More torque does not make the car faster (the 30 m/s mark takes about 6 s either way); it only makes it wheelie. On flat ground the car now reaches about 4 m/s after 1 s, 10 m/s after 2 s, 21 m/s after 4 s and 30 m/s after 6 s.

**Snowball mitigation:** speed is capped at `v_max` by the motor, burn rises with speed (`0.8 + 0.02 × speed`, about 1.6/s at the top), and style fuel is capped per jump (see 6.3). Since M4.1 the air bonus *rewards* long flights on purpose (exponent above 1): that positive feedback at high speed is the intended loop, and the cap, the burn and the landing multiplier are what hold it in check.

**Measured loop (M4.1, `tools/economy_report.py`, fuel pinned, 8 seeds × 60 s).** Speed and flight length both rise with fuel, and so does what a jump pays compared with what it costs:

| Fuel | Mean speed | Hang time median / p90 / max | Net fuel/s, no-trick bot | Net fuel/s, flipping bot |
| --- | --- | --- | --- | --- |
| 10 | 27 km/h | 2.1 / 3.9 / 4.6 s | −0.19 | +0.09 |
| 25 | 37 km/h | 2.6 / 5.8 / 8.2 s | +0.56 | +0.98 |
| 50 | 52 km/h | 4.0 / 8.2 / 10.7 s | +1.02 | +1.52 |
| 75 | 62 km/h | 5.4 / 10.0 / 11.8 s | +1.20 | +1.60 |
| 100 | 67 km/h | 4.5 / 10.1 / 12.4 s | +1.11 | +1.52 |

At the bottom a plain driver bleeds fuel and a tricking driver just about breaks even (survival: every jump must count); from a quarter of a tank up, flights are long enough to pay for themselves and the tank climbs. The car's *average* speed is well under `v_max` because it spends most of its time in the air with no motor and loses speed landing on rising ground; only the launch speed matters for the loop.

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
Evaluated at first wheel contact, using the wheel contact time gap `Δt`, chassis-vs-slope angle error `Δθ`, and the **impact speed**: the component of the car's velocity *into the ground* (along the slope normal, M4.1; it was the vertical speed). After a 10 s fall the vertical speed is always large, but landing on a descent that follows the flight path is soft, so slope matching is what keeps a long flight gradeable.

| Grade | Condition | Multiplier |
| --- | --- | --- |
| **S** | `Δt` ≤ 0.03 s and `Δθ` ≤ 8° and impact ≤ moderate (12 m/s) | **2.0×** |
| **A** | `Δt` ≤ 0.08 s and `Δθ` ≤ 15° | 1.5× |
| **B** | `Δθ` ≤ 25° | 1.0× |
| **C** | `Δθ` ≤ 35° | 0.75× |
| **F** | Survived, but `Δθ` over 35°, or a fatal-zone clearance under 0.10 m, or a hard impact (over 20 m/s) | **0.5×** |

The thresholds are tunable. If a fatal zone makes contact, the run ends (see 7).

### 6.2 Style score for a jump
```
base  = Σ trick base points + combo bonuses + hang_pts_per_s × T      # hang time pays on its own (M4.1)
style = base × landing_multiplier × air_factor
air_factor = 1 + 0.25 × min(T, 12.0) ^ 1.2      # exponent > 1: long flights pay disproportionately
```

### 6.3 Fuel conversion
```
fuel_gain = min(style × K, per_jump_cap)         # K = 0.012 (tunable; was 0.04), cap = 35 units
fuel = min(fuel + fuel_gain, 100)
```
`hang_pts_per_s = 32`, so a clean flight earns fuel even with no tricks, and the air factor grows faster than linearly with `T`. K fell from 0.04 to 0.012 because at the old rate a no-trick bot broke even or better at 10% fuel (+0.08 to +0.60 fuel/s net, measured with the new physics); the cap (35) still stops one jump from refilling the tank, and the landing multiplier is the big lever: a 10 s flight is worth 19 fuel with a B landing and the full 35 with an S.

### 6.4 Tracked totals
Distance (the primary score), total style points, tricks landed, best landing grade, and longest airtime. The **final ranking metric is distance.**

### 6.5 Implementation (M4)

- The grade is computed at the **end of the settle window**, from the touchdown geometry: wheel gap (time between the first and second tire touching), chassis angle versus the terrain slope, vertical impact speed, and the closest hull clearance during the landing. **F** applies when the impact speed (into the slope) is above 20 m/s or the hull came within 0.10 m of the ground; **S** additionally needs a soft touchdown (at most 12 m/s). A tire that never touches down inside the window costs the A and S grades.
- `style = (trick points + 32 × T) × landing multiplier × (1 + 0.25 × min(T, 12 s)^1.2)`, and `fuel gain = min(style × 0.012, 35)`, added to the tank (capped at capacity) when the landing is banked. Examples: a front flip with a grade A landing after 2.3 s of air is (100 + 74) × 1.5 × 1.68 = 437 style, +5.2 fuel. A 5 s flight with no tricks and a B landing is 436 style, +5.2 fuel; a 10 s flight is 1,588 style, +19.1 fuel with a B landing, and 3,176 style, capped at +35, with an S. A 12 s flight that lands F still pays +13.7. `JumpResult.hang_points` reports the hang-time share of the base points, and `SimState.pending_points` includes it while airborne.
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
- **Controls:** Up/W hood up, Down/S hood down, both to stop the spin, neither to spin freely. **R** next seed, **Backspace** retry, **Tab** debug panel, **F** terrain feature overlay, **T** live tuning panel (9.4), **Space** pause, **Esc** quit.
- **Time scale (M4.1).** The simulation advances at `view.time_scale` (default 0.8) times real time, a little slow motion so long flights are easier to read. It only scales how fast wall-clock time feeds the fixed-step accumulator: the simulation, replays and the AI never see it, and the config hash ignores the `view` section. All times in the HUD and in this document are simulation seconds, so a 10 s hang lasts 12.5 s of wall clock at 0.8.
- **Camera for big air (M4.1).** The camera zooms out quickly as the car climbs (and back in slowly) until the car and the ground below it both fit on screen, aims between the two once the car is more than about 8 m up, and goes as far out as `view.min_zoom` (8% of the base scale); a 59 m apex fits at about 9 px/m.
- **HUD:** distance, banked style with a pending counter, fuel gauge (green above 50%, amber above 25%, red below), speed in km/h, airtime counter, the time scale when it is not 1, and key indicators. The "THIS JUMP" list leads with a **hang time** row (points growing each second) once a flight passes 1 s. A game-over overlay shows the cause, which hull part hit, distance, time, style, jumps, best landing and longest air.
- **Live trick feedback (M4).** Tricks appear as they happen: a toast ("FRONT FLIP +100"), a "THIS JUMP" list with the running base points (a double flip replaces the single flip, a cancelled handsfree disappears), and on landing a large grade letter with the arithmetic and the fuel earned ("A: 100 x1.5 landing x1.77 air = 266 style, +10.6 FUEL"), or "CRASH" with the points lost.
- **Debug panel (Tab):** tilt ramp bars (including overshoot), spin rate, angle, omega, wheel contacts, velocity, ground height and slope, difficulty, step count, air time, rotation this jump, inverted time and handsfree. It shows what the AI will later observe.
- **Replays:** every run records its input and is saved on game over as `replays/seed<N>_<distance>m.json` (config hash, seed, actions, tuning log, final state digest; format version 2, version 1 files still load). A test verifies that a recorded session, including one tuned while playing, replays bit-for-bit.
- **Headless frames:** `--screenshot PATH` with `--steps` and `--script "down:22,both:10"` renders a frame after scripted input, for docs and visual checks.

### 9.3 Viewer requirements (original design)

- Pygame window at 60 FPS with a side-scrolling camera that follows the car with look-ahead and zooms out slightly with speed.
- Keys: **Up arrow / W** = tilt-up, **Down arrow / S** = tilt-down, both = damping. **R** restarts with a new seed, **Esc** quits.
- HUD: distance, fuel gauge (colour-coded), current style points, animated trick popups, landing grade letter (S/A/B/C/F) with the multiplier, active combo icons.
- Debug overlays (toggle): wheel contact points, clearance rays, θ_acc, observation vector, terrain lookahead samples.
- **Watch mode:** loads a trained policy or replay file and renders it, with a speed control (1×, 4×, max).
- **Replay:** saved as `(config hash, seed, action list)`. Deterministic playback is checked by the tests.

---

### 9.4 Live tuning (M4.1)
`T` opens a panel of 23 sliders over the settings that shape difficulty and playability (`sim/tuning.py` is the single table behind the panel and the simulation's own guard rails). Rows are colored by *when* they apply:

- **Live** (white): gravity, air drag, top speed, crawl speed, the fuel-to-speed curve, motor torque, base burn, burn per speed, hang pay, air bonus curve and size, fuel per style, per-jump cap, hard-landing speed, crash impulse and grace, tilt strength. They take effect on the next simulation step. `World.apply_setting` clamps the value, applies it to the run's own config and logs `(step, setting, value)`, which is what keeps replays exact.
- **Next run** (purple): terrain busyness, ramp size, bump size, hill height, difficulty ramp. Terrain is built chunk by chunk from the config, so changing it mid-run would rewrite the ground under the car. These show a `*` and wait for the next run (**Enter** restarts the same seed now). Unplayable terrain (hills too steep to climb) is refused with a message and the previous values are kept.
- **View** (cyan): time scale. Never touches the simulation.

Keys: **[ ]** select, **- =** change (Shift: 5 steps), **0** reset the row (Shift+0 all), **Enter** restart with pending terrain, **K** save. The mouse works too: click a row, click or drag its slider, wheel over a row. Each row's slider shows where the default is, and changed values are orange. **K** writes only the settings that differ from the defaults to `tuned.yaml` (and prints them), and `python -m hillflip.tools.play --config tuned.yaml` or `tools/economy_report.py --config tuned.yaml` loads them, so tuned values can be turned into new defaults. The viewer gives every run its own deep copy of the tuning config, so editing sliders never changes a run's starting config.

## 10. Configuration and Tunables

All parameters live in `sim/config.py` as dataclasses, loadable from YAML (`configs/default.yaml` is generated from the defaults and kept in sync by CI). Unknown keys are rejected so typos fail loudly. Key groups: car geometry and masses, suspension, torque model (peak, ramp, overshoot, damping), gravity and drag, fuel economy (capacity, burn, `v_min`, `v_max`, barrel sizes and spacing), terrain (octaves, amplitudes, feature weights, difficulty ramp), trick thresholds and points, landing thresholds, scoring (`K`, cap, hang pay, air-factor coefficients), view (time scale, minimum zoom), and combo effects. The `view` section is presentation only and is excluded from the config hash. Every value cited in this document is a **default to be tuned in playtesting**, not a fixed rule.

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
| Landing and scoring | Every grade band and multiplier, S needing a soft touchdown, hard impact or hull scrape forcing F, air-factor growth and cap (convex above exponent 1, diminishing below it), hang points, style formula with hang time, per-jump fuel cap, crash banking nothing, `ScoreBook` totals |
| Jump lifecycle | Debounce, rotation accumulation across ±π, settle window, crash in the air or in the window, bounce finalizing a landing, tiny hops ignored, wheels landing together vs apart, handsfree from debounce steps, live events before landing, clearance requested only when needed, slope-relative angle error |
| Jumps in the real sim | A bot-driven front flip, back flip and double flip are detected, graded, banked and converted to fuel (cap and tank limits respected); handsfree drop and key cancellation; roof landing banks nothing; the state exposes the jump readouts; hull clearance matches geometry; identical inputs give identical events. Launches are specified as hang time, not vertical speed, so the tests do not depend on the gravity setting |
| Big air and tuning (M4.1) | Every registry setting exists, is in range and on its step grid; snapping and clamping; live settings are logged and applied, terrain and view settings are refused by the world; gravity is live and lower gravity hangs longer; a run tuned mid-play replays bit-for-bit (and diverges without the log), verifying never mutates the caller's config, version 1 replays load; the view section is outside the hash; terrain knobs scale density, ramps and bumps and the default course is dense with ramps; landing impact is the speed into the slope (flat, matched descent, wall); trickless flights earn hang pay and long flights pay disproportionately more; **the loop**: speed and flight length rise with fuel, plain play loses fuel at 10% and gains at 75%, tricks lift the bottom, and flights reach 7 s at p90 and 9 s at the longest; the flipping bot flips only long jumps; the level bot aims at the predicted landing point |
| Tuning panel and camera (M4.1) | Time scale scales stepping and is never logged; live settings reach the world, terrain waits for the next run, refused terrain falls back with a message; a tuned run saves a replay that verifies; `save_tuning` writes only changes and loads back; panel keys, limits, reset, slider clicks, scrolling on a short window, pending-state drawing; the hang row draws; the camera keeps car and ground on screen during a 60 m jump |
| Feel (M3.1) | Zero wheel-contact flicker and sub-3 mm vertical jitter on flat ground and over hills; damping ratio in range; substeps are what smooth it; contact hysteresis; a brief hull brush survives, sustained or hard contact kills; landings up to 35° off level survive; a level-keeping bot survives the default terrain (8 seeds, 45 s); random keys on a flat road never tip the car; terrain direction changes per km (at least 30); whoops are compact, smooth at their ends and truly up-and-down |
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
| M4.1 | Big-air pass | Playtest feedback: 10 to 15 s flights at speed, much bumpier terrain, hang-time pay and the fuel loop, slow motion, live tuning panel | Done |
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
8. **Performance headroom.** With 4 physics substeps the sim runs at about 6,000 steps/s (5,700 before M4.1) including terrain generation, only modestly above the 5,000 steps/s target. Per-step Python overhead (contact queries, jump tracking) dominates, not Pymunk. Trick detection is already included in that figure; the observation builder (M6) will add more. Likely mitigations: fewer queries per step, caching terrain lookahead, and running several environments in parallel.
9. **Forgiveness vs. challenge.** The forgiving hull rule and sturdy geometry make the car far harder to kill (a level-keeping bot now survives every tested seed for 90 s). If the game becomes too easy, tighten `hull_grace_s`, raise terrain difficulty, or let fuel pressure do the work (M5 economy tuning), rather than making the car fragile again.
10. **Very hard landings still grade F.** Drops from about 8 m or more (at the old gravity) bottom out the suspension and bring the hull within 0.10 m of the ground, which grades F and triggers a close call. Since M4.1 the grade uses the speed into the slope, so a landing that follows the flight path is soft, but a flat landing after a 10 s flight (about 12 m/s into the ground) is still marginal. Watch whether players find slope-matching a fair skill or an arbitrary one.
11. **Gravity is far below "a little".** The 10 to 15 s hang target forces gravity to 2.5 m/s² (see 3.2); the car is floaty by design. If the floaty feel is wrong, the levers are speed and ramp angle rather than gravity, at the cost of harder touchdowns. All three are live sliders.
12. **Average speed did not rise.** Hang time at full fuel is 4 to 5 times longer, but the average speed is 67 km/h against 74 before, because the car spends most of its time in the air with no motor and lands on rising ground. The loop works through launch speed, not average speed. If a faster feel is wanted, options are a steeper fuel-to-speed curve, more ground time between ramps, or a light speed assist on landing.
13. **Wheelie limit.** At 2.5 m/s² the car lifts its nose under acceleration well before the tires slip, so motor torque no longer buys speed (4.4). Any change to gravity, the wheelbase or the centre of mass moves this limit; `tests/test_feel.py` guards it (random keys on a flat road for 15 s must never tip the car).
14. **Economy numbers are provisional.** M4.1 sets the shape of the loop (negative for plain play at 10% fuel, strongly positive at speed) with a scripted driver. Human skill and the M5 barrels and combos will move it; use `tools/economy_report.py` after any change.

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
| 1.7 | M4.1 big-air pass from playtest feedback (see `PLAYTEST_NOTES.md` round 2): gravity 2.5, top speed 42, linear fuel-to-speed, grip and motor retuned against the wheelie limit (3.1, 3.2, 4.4); far busier terrain with density, ramp and bump knobs and bigger ramps (3.3); landing impact measured into the slope (6.1, 6.5); hang-time pay, steeper air bonus and K 0.04 to 0.012 for the fuel loop (6.2, 6.3, 6.5); time scale, big-air camera and the live tuning panel with a replay-safe tuning log, replay format 2 (2.3, 9.2, 9.4); tuning registry, economy report, AirBot and landing-aware LevelBot (2.2, 11) |
