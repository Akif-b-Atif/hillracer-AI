"""Write the default SimConfig to YAML: python -m hillflip.tools.dump_config [path]."""

from __future__ import annotations

import sys
from pathlib import Path

from hillflip.sim.config import SimConfig


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "configs/default.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = SimConfig()
    cfg.save_yaml(out)
    print(f"wrote {out} (hash {cfg.hash()})")


if __name__ == "__main__":
    main()
