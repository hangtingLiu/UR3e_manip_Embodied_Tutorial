from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "source"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ur3e_pnp.planners.curobo_v2 import UR3ECuroboPlanner


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test cuRobo V2 planner construction.")
    parser.add_argument("--config", default="configs/curobo_cfg/ur3e_ag95_motiongen.yaml")
    args = parser.parse_args()
    planner = UR3ECuroboPlanner.from_config(args.config)
    q = np.zeros(6, dtype=np.float32)
    spheres = planner.collision_spheres(q)
    print(f"OK: planner ready; collision spheres: {spheres.shape[0]}")


if __name__ == "__main__":
    main()
