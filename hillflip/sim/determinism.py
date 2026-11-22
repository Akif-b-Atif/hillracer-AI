"""Determinism harness (SDS 2.3, 11).

``rollout`` runs a World and folds every step's exact state bytes into a running
SHA-256, so any single-bit divergence anywhere in the run changes the digest.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

import numpy as np

from .config import SimConfig
from .state import SimState
from .world import World


def rollout(
    config: SimConfig, seed: int, actions: Iterable[int]
) -> tuple[SimState, str, int]:
    """Returns (final_state, running_digest_hex, steps_executed)."""
    world = World(config, seed)
    h = hashlib.sha256()
    h.update(world.state.to_bytes())
    n = 0
    for a in actions:
        state = world.step(a)
        h.update(state.to_bytes())
        n += 1
        if state.done:
            break
    return world.state, h.hexdigest(), n


def random_actions(seed: int, steps: int) -> list[int]:
    """Deterministic pseudo-random action script for harness runs.

    Uses a stream independent of the world's RNG, with sticky actions (held for
    several steps) so it resembles real input more than white noise.
    """
    rng = np.random.default_rng(seed ^ 0xA5A5A5)
    out: list[int] = []
    while len(out) < steps:
        a = int(rng.integers(0, 4))
        hold = int(rng.integers(3, 30))
        out.extend([a] * hold)
    return out[:steps]
