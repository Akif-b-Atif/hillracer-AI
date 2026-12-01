"""Replay format: (config hash, seed, action list) (SDS 2.3, 9)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pymunk

from .config import SimConfig
from .determinism import rollout
from .state import SimState

FORMAT_VERSION = 2  # 2: adds the live-tuning log (``settings``); version 1 still loads


class ReplayMismatchError(RuntimeError):
    pass


@dataclass
class Replay:
    config_hash: str
    seed: int
    actions: list[int]
    pymunk_version: str = pymunk.version
    final_digest: str | None = None  # filled by `record`, checked by `verify`
    format_version: int = FORMAT_VERSION
    # Live tuning changes made during the run: (step, "section.field", value). The config hash
    # above is the config the run *started* with.
    settings: list[tuple[int, str, float]] = field(default_factory=list)

    @classmethod
    def record(cls, config: SimConfig, seed: int, actions: list[int],
               settings: list[tuple[int, str, float]] | None = None) -> Replay:
        settings = list(settings or [])
        _, digest, n = rollout(config, seed, actions, settings)
        return cls(
            config_hash=config.hash(),
            seed=seed,
            actions=list(actions[:n]),
            final_digest=digest,
            settings=settings,
        )

    def replay(self, config: SimConfig) -> tuple[SimState, str]:
        if config.hash() != self.config_hash:
            raise ReplayMismatchError(
                f"config hash {config.hash()} != replay's {self.config_hash}"
            )
        state, digest, _ = rollout(config, self.seed, self.actions, self.settings)
        return state, digest

    def verify(self, config: SimConfig) -> bool:
        _, digest = self.replay(config)
        return self.final_digest is None or digest == self.final_digest

    # Actions are stored as a digit string ("0012233...") so files stay readable.
    def save(self, path: str | Path) -> None:
        payload = {
            "format_version": self.format_version,
            "config_hash": self.config_hash,
            "seed": self.seed,
            "pymunk_version": self.pymunk_version,
            "final_digest": self.final_digest,
            "settings": [[s, p, v] for s, p, v in self.settings],
            "actions": "".join(str(a) for a in self.actions),
        }
        Path(path).write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> Replay:
        d = json.loads(Path(path).read_text())
        if d.get("format_version") not in (1, FORMAT_VERSION):
            raise ValueError(f"Unsupported replay format {d.get('format_version')}")
        return cls(
            config_hash=d["config_hash"],
            seed=d["seed"],
            actions=[int(c) for c in d["actions"]],
            pymunk_version=d.get("pymunk_version", "unknown"),
            final_digest=d.get("final_digest"),
            format_version=d["format_version"],
            settings=[(int(s), str(p), float(v)) for s, p, v in d.get("settings", [])],
        )
