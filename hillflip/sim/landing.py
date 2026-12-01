"""Landing grade evaluation (SDS 6.1)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import LandingConfig

GRADES = ("F", "C", "B", "A", "S")  # worst to best


@dataclass(frozen=True)
class Landing:
    grade: str
    multiplier: float
    angle_error_deg: float
    wheel_gap_s: float  # time between the first and second wheel touching (inf if never)
    impact_speed: float  # speed into the ground (normal to the slope) at touchdown, m/s
    min_clearance: float  # closest hull-to-ground distance during the landing, m


def multiplier_for(grade: str, cfg: LandingConfig) -> float:
    return {"S": cfg.mult_s, "A": cfg.mult_a, "B": cfg.mult_b, "C": cfg.mult_c,
            "F": cfg.mult_f}[grade]


def upgrade(grade: str) -> str:
    """One tier better (used by the Grace combo in M5)."""
    return GRADES[min(GRADES.index(grade) + 1, len(GRADES) - 1)]


def grade_landing(cfg: LandingConfig, angle_error_rad: float, wheel_gap_s: float,
                  impact_speed: float, min_clearance: float) -> Landing:
    """S: both wheels together, aligned with the slope, soft. F: barely survived.

    ``impact_speed`` is the velocity component into the ground, so a landing that follows the
    slope is soft however far the car fell."""
    err = math.degrees(abs(angle_error_rad))
    if impact_speed > cfg.hard_impact_speed or min_clearance < cfg.f_clearance_m:
        grade = "F"
    elif (wheel_gap_s <= cfg.s_dt_s and err <= cfg.s_angle_deg
          and impact_speed <= cfg.s_max_impact_speed):
        grade = "S"
    elif wheel_gap_s <= cfg.a_dt_s and err <= cfg.a_angle_deg:
        grade = "A"
    elif err <= cfg.b_angle_deg:
        grade = "B"
    elif err <= cfg.c_angle_deg:
        grade = "C"
    else:
        grade = "F"
    return Landing(grade, multiplier_for(grade, cfg), err, wheel_gap_s, impact_speed, min_clearance)
