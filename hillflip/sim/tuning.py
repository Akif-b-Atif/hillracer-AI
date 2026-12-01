"""Playtest tuning registry (M4.1): the knobs that shape difficulty and playability.

One table drives the viewer's live tuning panel and the simulation's own guard rails, so the
two cannot disagree about what may be changed and by how much.

* **live** settings take effect on the very next simulation step. ``World.apply_setting`` logs
  every change as ``(step, path, value)``, and replays carry that log, so a run you tuned while
  playing still replays bit for bit.
* **next-run** settings (terrain) are baked into the course when a run starts. Changing them in
  the middle of a run would rewrite ground the car is standing on, so the viewer holds them until
  the next run (R or Backspace).
* **view** settings are presentation only: they never reach the simulation or a replay.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

LIVE, NEXT_RUN, VIEW = "live", "next run", "view"


@dataclass(frozen=True)
class Setting:
    path: str  # "section.field" in SimConfig
    label: str
    lo: float
    hi: float
    step: float
    mode: str  # LIVE | NEXT_RUN | VIEW
    group: str
    hint: str = ""

    @property
    def decimals(self) -> int:
        text = f"{self.step:.6f}".rstrip("0")
        return max(0, len(text.split(".")[1])) if "." in text else 0

    def clamp(self, value: float) -> float:
        return min(max(float(value), self.lo), self.hi)

    def snap(self, value: float) -> float:
        """Clamp and round to the setting's step (keeps saved YAML tidy)."""
        steps = round((self.clamp(value) - self.lo) / self.step)
        return round(self.clamp(self.lo + steps * self.step), 6)


SETTINGS: tuple[Setting, ...] = (
    # ---- air and speed ---------------------------------------------------------------- #
    Setting("physics.gravity", "gravity (m/s2)", 0.5, 12.0, 0.25, LIVE, "Air",
            "hang time = 2 * vy / g: lower is floatier and longer"),
    Setting("physics.air_drag", "air drag", 0.0, 0.1, 0.005, LIVE, "Air",
            "share of speed lost per second while flying"),
    Setting("fuel.v_max", "top speed (m/s)", 15.0, 70.0, 1.0, LIVE, "Speed",
            "speed target at a full tank; launch speed sets hang time"),
    Setting("fuel.v_min", "crawl speed (m/s)", 2.0, 20.0, 1.0, LIVE, "Speed",
            "speed target at an almost empty tank"),
    Setting("fuel.speed_exponent", "fuel -> speed curve", 0.4, 2.0, 0.05, LIVE, "Speed",
            "1 = linear; above 1 keeps speed low until the tank is well filled"),
    Setting("car.drive_max_torque", "motor torque", 150.0, 700.0, 25.0, LIVE, "Speed",
            "acceleration; too much and the nose lifts into wheelies"),
    # ---- fuel economy ------------------------------------------------------------------ #
    Setting("fuel.base_burn", "base burn (/s)", 0.0, 3.0, 0.1, LIVE, "Fuel"),
    Setting("fuel.burn_per_speed", "burn per m/s", 0.0, 0.1, 0.005, LIVE, "Fuel",
            "extra burn at speed: the brake on the high-speed loop"),
    Setting("scoring.hang_pts_per_s", "hang pay (pts/s)", 0.0, 100.0, 2.0, LIVE, "Fuel",
            "base style for time in the air, tricks or not"),
    Setting("scoring.air_exponent", "air bonus curve", 0.5, 2.0, 0.05, LIVE, "Fuel",
            "above 1: long flights pay disproportionately"),
    Setting("scoring.air_coeff", "air bonus size", 0.05, 1.0, 0.05, LIVE, "Fuel"),
    Setting("scoring.fuel_per_style", "fuel per style", 0.002, 0.06, 0.002, LIVE, "Fuel",
            "the conversion rate (K): the master dial for how generous jumps are"),
    Setting("scoring.per_jump_fuel_cap", "fuel cap per jump", 5.0, 100.0, 5.0, LIVE, "Fuel"),
    # ---- landing and handling ------------------------------------------------------------ #
    Setting("landing.hard_impact_speed", "hard landing (m/s)", 8.0, 50.0, 1.0, LIVE, "Landing",
            "speed into the ground above which a landing grades F"),
    Setting("car.hull_death_impulse", "crash impulse", 100.0, 2000.0, 20.0, LIVE, "Landing",
            "how hard a hull hit must be to end the run at once"),
    Setting("car.hull_grace_s", "crash grace (s)", 0.05, 0.5, 0.01, LIVE, "Landing",
            "how long hull contact is tolerated"),
    Setting("torque.up_peak", "tilt strength", 300.0, 2000.0, 50.0, LIVE, "Landing",
            "rotation torque; tilt-down scales with it"),
    # ---- terrain (next run) ------------------------------------------------------------- #
    Setting("terrain.feature_density", "terrain busyness", 0.5, 4.0, 0.1, NEXT_RUN, "Terrain",
            "features per chunk and how tightly they are packed"),
    Setting("terrain.ramp_scale", "ramp size", 0.5, 2.5, 0.1, NEXT_RUN, "Terrain",
            "scales ramp height and length"),
    Setting("terrain.bump_scale", "bump size", 0.3, 2.5, 0.1, NEXT_RUN, "Terrain",
            "scales the whoop rows"),
    Setting("terrain.base_amplitude_m", "hill height (m)", 1.0, 5.0, 0.25, NEXT_RUN, "Terrain",
            "rolling hills under everything; too steep is refused"),
    Setting("terrain.difficulty_ramp_per_km", "difficulty ramp (/km)", 0.0, 0.3, 0.05, NEXT_RUN,
            "Terrain", "how fast the hills and features grow with distance"),
    # ---- presentation ------------------------------------------------------------------ #
    Setting("view.time_scale", "time scale", 0.2, 1.5, 0.05, VIEW, "View",
            "playback speed only; the simulation itself is unchanged"),
)

BY_PATH: dict[str, Setting] = {s.path: s for s in SETTINGS}


def get_value(config: Any, path: str) -> float:
    section, name = path.split(".")
    return float(getattr(getattr(config, section), name))


def set_value(config: Any, path: str, value: float) -> None:
    section, name = path.split(".")
    setattr(getattr(config, section), name, float(value))


def overrides(config: Any, defaults: Any) -> dict[str, dict[str, float]]:
    """Registered settings that differ from ``defaults``, as nested YAML-ready dicts."""
    out: dict[str, dict[str, float]] = {}
    for s in SETTINGS:
        now, base = get_value(config, s.path), get_value(defaults, s.path)
        if abs(now - base) > 1e-9:
            section, name = s.path.split(".")
            out.setdefault(section, {})[name] = now
    return out
