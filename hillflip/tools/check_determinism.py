"""Determinism check.

For each seed: run the same (seed, actions) twice in-process, and optionally in
fresh subprocesses with different PYTHONHASHSEED values. All digests must match.
Exit code 1 on any mismatch (used by CI).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

from hillflip.sim.config import SimConfig
from hillflip.sim.determinism import random_actions, rollout


def digest_for(seed: int, steps: int) -> str:
    _, digest, _ = rollout(SimConfig(), seed, random_actions(seed, steps))
    return digest


def _child(seed: int, steps: int) -> None:
    print(digest_for(seed, steps))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--subprocess", action="store_true", help="also verify across processes")
    p.add_argument("--child", type=int, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.child is not None:
        _child(args.child, args.steps)
        return 0

    failures = 0
    for seed in range(args.seeds):
        d1 = digest_for(seed, args.steps)
        d2 = digest_for(seed, args.steps)
        ok = d1 == d2
        line = f"seed {seed}: in-process {'OK' if ok else 'MISMATCH'}"
        if args.subprocess:
            for hashseed in ("0", "12345"):
                env = {**os.environ, "PYTHONHASHSEED": hashseed}
                out = subprocess.run(
                    [sys.executable, "-m", "hillflip.tools.check_determinism",
                     "--child", str(seed), "--steps", str(args.steps)],
                    capture_output=True, text=True, env=env, check=True,
                ).stdout.strip()
                if out != d1:
                    ok = False
                    line += f" | subprocess(PYTHONHASHSEED={hashseed}) MISMATCH"
            if ok:
                line += " | cross-process OK"
        print(line, d1[:12])
        failures += 0 if ok else 1

    if failures:
        print(f"FAILED: {failures} seed(s) non-deterministic")
        return 1
    print("All runs bit-identical.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
