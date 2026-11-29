"""Style points and fuel conversion (SDS 6.2, 6.3)."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import ScoringConfig
from .landing import GRADES, Landing
from .tricks import Trick


@dataclass(frozen=True)
class JumpResult:
    tricks: tuple[Trick, ...]
    landing: Landing | None  # None when the jump ended in a crash
    airtime: float
    base_points: float
    air_factor: float
    style: float
    fuel_gain: float
    banked: bool

    @property
    def grade(self) -> str:
        return self.landing.grade if self.landing else "CRASH"


def air_factor(airtime: float, cfg: ScoringConfig) -> float:
    """Diminishing returns on airtime: 1 + coeff * min(T, cap) ^ exponent."""
    return 1.0 + cfg.air_coeff * min(max(airtime, 0.0), cfg.air_cap_s) ** cfg.air_exponent


def style_points(base_points: float, landing_multiplier: float, airtime: float,
                 cfg: ScoringConfig, combo_bonus: float = 0.0) -> float:
    return (base_points + combo_bonus) * landing_multiplier * air_factor(airtime, cfg)


def fuel_gain(style: float, cfg: ScoringConfig, cap_scale: float = 1.0) -> float:
    """Style converts to fuel, capped per jump so no single jump refills the tank."""
    return min(style * cfg.fuel_per_style, cfg.per_jump_fuel_cap * cap_scale)


def score_jump(tricks: list[Trick], landing: Landing, airtime: float,
               cfg: ScoringConfig) -> JumpResult:
    base = sum(t.points for t in tricks)
    style = style_points(base, landing.multiplier, airtime, cfg)
    return JumpResult(tuple(tricks), landing, airtime, base, air_factor(airtime, cfg), style,
                      fuel_gain(style, cfg), True)


def crashed_jump(tricks: list[Trick], airtime: float, cfg: ScoringConfig) -> JumpResult:
    """A jump that ended in a crash banks nothing (SDS 5.2)."""
    base = sum(t.points for t in tricks)
    return JumpResult(tuple(tricks), None, airtime, base, air_factor(airtime, cfg), 0.0, 0.0,
                      False)


@dataclass
class ScoreBook:
    """Run totals (SDS 6.4). Distance is tracked by the world."""

    total_style: float = 0.0
    jumps: int = 0
    tricks_landed: int = 0
    best_grade: str = "F"
    longest_air: float = 0.0
    trick_counts: dict[str, int] = field(default_factory=dict)

    def record(self, result: JumpResult) -> None:
        self.longest_air = max(self.longest_air, result.airtime)
        if not result.banked:
            return
        self.total_style += result.style
        self.jumps += 1
        self.tricks_landed += len(result.tricks)
        for t in result.tricks:
            self.trick_counts[t.name] = self.trick_counts.get(t.name, 0) + 1
        if GRADES.index(result.grade) > GRADES.index(self.best_grade):
            self.best_grade = result.grade
