from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "source"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ur3e_pnp.visualization.collision_spheres import run_collision_sphere_viewer


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize cuRobo V2 collision spheres in MuJoCo.")
    parser.add_argument("--config", default="configs/infer_cfg/visualize_collision.yaml")
    args = parser.parse_args()
    run_collision_sphere_viewer(args.config)


if __name__ == "__main__":
    main()
