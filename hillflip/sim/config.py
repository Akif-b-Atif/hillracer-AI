"""All tunable parameters (SDS section 10).

Every value is a *default to be tuned in playtesting*. Sections marked
with a milestone tag are placeholders until that milestone implements them.

Run ``python -m hillflip.tools.dump_config <path>`` to (re)generate the default YAML.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PhysicsConfig:
    dt: float = 1.0 / 60.0  # fixed timestep (s). Never variable in the sim.
    substeps: int = 4  # physics sub-steps per step: smooth springs and stable contacts
    solver_iterations: int = 10  # fixed Pymunk solver iterations per substep
    collision_slop: float = 0.02  # allowed overlap (m); small keeps resting contact tight
    gravity: float = 2.5  # m/s^2. Hang time is 2*vy/g, so big air needs low gravity (M4.1)
    air_drag: float = 0.01  # small linear drag; it also bleeds speed during long flights
    angular_drag: float = 0.0  # zero => angular momentum preserved in free-spin
    kill_plane_y: float = -120.0  # OUT_OF_BOUNDS below this (m)
    px_per_m: float = 56.0  # viewer scale only


@dataclass
class CarConfig:  # M2, retuned in the M3.1 feel pass
    chassis_length: float = 2.4
    chassis_height: float = 0.7
    chassis_mass: float = 120.0
    wheel_radius: float = 0.45
    wheel_mass: float = 15.0
    wheel_friction: float = 3.0  # grip: traction is mu*m*g, and g is low now (M4.1)
    wheelbase: float = 2.0  # long wheelbase + short overhangs: the car can pitch a long way
    body_friction: float = 0.3  # low, so a scraping hull slides instead of tripping the car
    hull_bottom_y: float = -0.05  # underside of the hull, chassis-local (m)
    groove_offset: float = 0.05  # suspension top sits this far above the hull underside
    # Wheel contact is measured by distance, with hysteresis (no per-step flicker).
    wheel_touch_gap: float = 0.04  # touching when the tire is this close to the ground (m)
    wheel_leave_gap: float = 0.08  # ...and stays touching until it is this far
    # Forgiving hull rule (M3.1): a brush is not a crash. Hull contact kills only if it
    # lasts hull_grace_s, or hits with at least hull_death_impulse (N*s) in a single step.
    hull_grace_s: float = 0.10
    hull_death_impulse: float = 220.0
    # Drive (SDS 4.4): per-wheel torque toward the fuel-derived target speed.
    drive_max_torque: float = 300.0  # N*m per wheel (more only lifts the nose at low gravity)
    drive_gain: float = 8.0  # N*m per rad/s of wheel-speed error
    drive_brake_ratio: float = 0.5  # braking torque limit when over target speed
    drive_reaction: float = 0.1  # share of motor reaction torque applied to the chassis
    start_clearance_m: float = 0.15  # initial gap between wheels and ground


@dataclass
class SuspensionConfig:  # M2, retuned in the M3.1 feel pass
    stiffness: float = 8000.0
    damping: float = 1100.0  # damping ratio about 0.7: settles without bouncing
    travel: float = 0.45  # groove length between full bump and full droop
    rest_fraction: float = 0.65  # spring rest length as a fraction of travel


@dataclass
class TorqueConfig:  # M3, made more forgiving in the M3.1 feel pass
    up_peak: float = 850.0
    down_peak_ratio: float = 1.35  # tilt-down peak = up_peak * ratio
    up_ramp_s: float = 0.18
    down_ramp_s: float = 0.10
    down_overshoot: float = 0.20  # extra fraction on key press, decays
    overshoot_decay_s: float = 0.12
    release_s: float = 0.08  # how fast either torque falls back to zero on key release
    air_factor: float = 1.0  # torque scale when airborne
    ground_factor: float = 0.05  # torque scale on the ground: keys barely matter there
    air_blend_s: float = 0.08  # authority fades in over this time after leaving the ground
    both_damping_per_step: float = 0.88  # omega multiplier per step, both keys


@dataclass
class FuelConfig:  # M2 / M5
    capacity: float = 100.0
    base_burn: float = 0.8  # units/s
    burn_per_speed: float = 0.02  # units/s per m/s
    v_min: float = 6.0
    v_max: float = 42.0  # top speed: launch speed sets hang time, so this sets the big air
    speed_exponent: float = 1.0  # linear: low fuel really is low speed (M4.1)
    stall_speed: float = 0.5
    stall_time_s: float = 2.0
    barrel_small: float = 25.0
    barrel_large: float = 50.0
    barrel_large_prob: float = 0.4
    barrel_spacing_min_m: float = 300.0
    barrel_spacing_max_m: float = 500.0


@dataclass
class TerrainConfig:  # M1
    chunk_length_m: float = 200.0
    lookahead_chunks: int = 2  # chunks of collision geometry kept ahead of the car
    chunks_behind: int = 1  # chunks kept behind the car
    segment_resolution_m: float = 0.5  # collision polyline resolution

    # Base hills: sum of smooth value-noise octaves (SDS 3.3).
    octaves: int = 4
    base_amplitude_m: float = 4.5
    base_wavelength_m: float = 150.0
    octave_amplitude_decay: float = 0.4
    octave_wavelength_decay: float = 0.5

    # Spawn zone and difficulty ramp.
    spawn_flat_m: float = 30.0  # perfectly flat start
    spawn_ramp_in_m: float = 400.0  # hills fade in over this distance
    difficulty_ramp_per_km: float = 0.15
    difficulty_cap: float = 2.0

    # Solvability (SDS 3.3): checked by construction (base) and by rejection (features).
    max_drivable_slope_deg: float = 40.0  # steepest uphill allowed anywhere
    max_descent_slope_deg: float = 60.0  # steepest downhill allowed (cliff-like drops)

    # Long descents/climbs change the base level; it is kept within a band.
    offset_band_m: float = 25.0  # beyond this, steps are biased back toward zero
    offset_limit_m: float = 45.0  # hard limit on cumulative level change

    feature_attempts: int = 4  # re-rolls before a rejected feature is dropped
    feature_spacing_m: list[float] = field(default_factory=lambda: [8.0, 28.0])
    # Playtest knobs (M4.1). All multipliers; 1.0 = the ranges below as written.
    feature_density: float = 2.0  # features per chunk, and spacing / density: higher = busier
    ramp_scale: float = 1.0  # scales ramp height (and so ramp length)
    bump_scale: float = 1.0  # scales whoop amplitude
    feature_weights: dict[str, float] = field(
        default_factory=lambda: {
            "ramp": 1.8,  # launch ramps: the source of big air
            "gap": 0.5,
            "descent": 0.5,
            "climb": 0.35,
            "plateau": 0.1,
            "whoops": 1.6,  # a row of rolling bumps: frequent ups and downs
            "rolling": 0.1,  # "rolling" = leave a stretch of plain hills
        }
    )

    # Gap jump definition (SDS 5.2): generated gaps must always satisfy these minimums.
    gap_min_depth_m: float = 2.5
    gap_min_width_m: float = 8.0

    # Per-feature parameter ranges [min, max]. Difficulty biases picks toward the max.
    ramp_height_m: list[float] = field(default_factory=lambda: [2.0, 7.0])
    ramp_lip_angle_deg: list[float] = field(default_factory=lambda: [26.0, 38.0])
    ramp_drop_angle_deg: list[float] = field(default_factory=lambda: [30.0, 45.0])
    gap_depth_m: list[float] = field(default_factory=lambda: [3.0, 6.0])
    gap_width_m: list[float] = field(default_factory=lambda: [8.0, 20.0])
    gap_entry_angle_deg: list[float] = field(default_factory=lambda: [28.0, 42.0])
    gap_exit_angle_deg: list[float] = field(default_factory=lambda: [16.0, 24.0])
    descent_drop_m: list[float] = field(default_factory=lambda: [6.0, 20.0])
    descent_angle_deg: list[float] = field(default_factory=lambda: [16.0, 30.0])
    climb_rise_m: list[float] = field(default_factory=lambda: [6.0, 20.0])
    climb_angle_deg: list[float] = field(default_factory=lambda: [10.0, 20.0])
    plateau_length_m: list[float] = field(default_factory=lambda: [30.0, 60.0])
    plateau_edge_m: float = 12.0
    whoops_count: list[float] = field(default_factory=lambda: [3.0, 5.0])  # bumps in a row
    whoops_wavelength_m: list[float] = field(default_factory=lambda: [20.0, 32.0])
    whoops_amplitude_m: list[float] = field(default_factory=lambda: [1.0, 2.6])


@dataclass
class TricksConfig:  # M4
    flip_threshold_deg: float = 330.0
    double_flip_threshold_deg: float = 690.0
    inverted_window_deg: float = 45.0
    inverted_min_s: float = 0.6
    handsfree_min_air_s: float = 1.0
    close_call_air_m: float = 0.15
    close_call_landing_m: float = 0.10
    slope_match_tol_deg: float = 10.0
    slope_match_min_descent_deg: float = 15.0
    slope_match_min_air_s: float = 0.5
    airborne_debounce_steps: int = 3
    flip_reversal_deg: float = 30.0  # retreat that ends one rotation run and starts the next
    pts_flip: float = 100.0
    pts_alternate_per_reversal: float = 150.0
    pts_inverted_base: float = 80.0
    pts_inverted_per_0_1s: float = 10.0
    pts_handsfree: float = 120.0
    pts_close_call: float = 90.0
    pts_double_flip: float = 350.0
    pts_extra_flip: float = 200.0  # each flip beyond the second in one direction
    pts_slope_match: float = 150.0
    pts_gap_jump: float = 200.0


@dataclass
class LandingConfig:  # M4
    s_dt_s: float = 0.03
    s_angle_deg: float = 8.0
    a_dt_s: float = 0.08
    a_angle_deg: float = 15.0
    b_angle_deg: float = 25.0
    c_angle_deg: float = 35.0
    mult_s: float = 2.0
    mult_a: float = 1.5
    mult_b: float = 1.0
    mult_c: float = 0.75
    mult_f: float = 0.5
    # Impact is the speed *into the ground* (normal to the slope), so landing on a descent
    # that matches the flight path is soft even after a very long fall (M4.1).
    hard_impact_speed: float = 20.0  # m/s; above => F
    s_max_impact_speed: float = 12.0  # m/s; S-rank needs a soft touchdown
    f_clearance_m: float = 0.10  # hull closer than this to the ground on landing => F
    settle_s: float = 0.25  # a landing only counts if no hull part hits within this time
    min_grade_air_s: float = 0.4  # shorter hops with no tricks are not graded


@dataclass
class ScoringConfig:  # M4, big-air economy in M4.1
    fuel_per_style: float = 0.012  # "K"
    per_jump_fuel_cap: float = 35.0
    hang_pts_per_s: float = 32.0  # base style for every second in the air, tricks or not
    air_coeff: float = 0.25
    air_exponent: float = 1.2  # > 1: long flights pay disproportionately (the high-speed loop)
    air_cap_s: float = 12.0


@dataclass
class ComboConfig:  # M5
    momentum_impulse_mps: float = 3.0
    momentum_boost_s: float = 3.0
    efficiency_burn_scale: float = 0.7
    efficiency_s: float = 5.0
    overdrive_cap_scale: float = 1.5
    cooldown_s: float = 2.0


@dataclass
class ViewConfig:  # M4.1: presentation only. Excluded from the config hash (never affects a run).
    time_scale: float = 0.8  # playback speed of the human viewer; 1.0 = real time
    min_zoom: float = 0.08  # the camera never zooms out below this share of the base scale


@dataclass
class SimConfig:
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    car: CarConfig = field(default_factory=CarConfig)
    suspension: SuspensionConfig = field(default_factory=SuspensionConfig)
    torque: TorqueConfig = field(default_factory=TorqueConfig)
    fuel: FuelConfig = field(default_factory=FuelConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    tricks: TricksConfig = field(default_factory=TricksConfig)
    landing: LandingConfig = field(default_factory=LandingConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    combos: ComboConfig = field(default_factory=ComboConfig)
    view: ViewConfig = field(default_factory=ViewConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SimConfig:
        return _from_dict(cls, data or {})

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=False)

    def save_yaml(self, path: str | Path) -> None:
        Path(path).write_text(self.to_yaml())

    @classmethod
    def load_yaml(cls, path: str | Path) -> SimConfig:
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))

    def hash(self) -> str:
        """Stable short hash of every simulation parameter (stored in replays).

        The ``view`` section is presentation only and is left out on purpose.
        """
        data = self.to_dict()
        data.pop("view", None)
        canon = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode()).hexdigest()[:16]


def _from_dict(cls: type, data: dict[str, Any]) -> Any:
    """Strict recursive dataclass loader: unknown keys raise (catches YAML typos)."""
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown config key(s) for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        hint = hints[name]
        if dataclasses.is_dataclass(hint):
            kwargs[name] = _from_dict(hint, value or {})
        elif _is_float(hint) and isinstance(value, int) and not isinstance(value, bool):
            kwargs[name] = float(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _is_float(hint: Any) -> bool:
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        return float in typing.get_args(hint)
    return hint is float
