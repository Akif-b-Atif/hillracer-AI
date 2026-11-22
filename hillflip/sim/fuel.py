"""Fuel economy: burn rate and the fuel -> speed mapping (SDS 4.3, 4.4)."""

from __future__ import annotations

from .config import FuelConfig


def target_speed(fuel: float, cfg: FuelConfig) -> float | None:
    """Drive target speed (m/s). ``None`` when the tank is empty: the motor cuts out."""
    if fuel <= 0.0:
        return None
    frac = min(fuel / cfg.capacity, 1.0)
    return cfg.v_min + (cfg.v_max - cfg.v_min) * frac**cfg.speed_exponent


def burn_rate(speed: float, cfg: FuelConfig) -> float:
    """Fuel units per second. Burns only while moving, and faster when going faster."""
    if speed <= 0.1:
        return 0.0
    return cfg.base_burn + cfg.burn_per_speed * speed
