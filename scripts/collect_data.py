from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "source"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ur3e_pnp.collection.registry import CollectorRegistry
from ur3e_pnp.collection.common import TASK_MODES, TASK_OBJECTS
import ur3e_pnp.collection.teleop  # noqa: F401
import ur3e_pnp.collection.curobo_auto  # noqa: F401


DEFAULT_CONFIGS = {
    "teleop": "configs/collect_cfg/teleop.yaml",
    "curobo": "configs/collect_cfg/curobo_auto.yaml",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect UR3e PnP LeRobot datasets.")
    parser.add_argument("--mode", choices=CollectorRegistry.list_modes(), default="teleop")
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--task-mode",
        choices=TASK_MODES,
        default=None,
        help="Dataset task mode: single fixes one target object; binary samples apple/banana per episode.",
    )
    parser.add_argument(
        "--object",
        choices=TASK_OBJECTS,
        default=None,
        help="Target object for --task-mode single. Overrides task.object in the config.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run cuRobo automatic collection without opening a MuJoCo viewer.",
    )
    args = parser.parse_args()
    if args.headless and args.mode != "curobo":
        parser.error("--headless is only supported with --mode curobo.")

    config_path = args.config or DEFAULT_CONFIGS[args.mode]
    collector_kwargs = {
        "config_path": config_path,
        "task_mode": args.task_mode,
        "task_object": args.object,
    }
    if args.mode == "curobo":
        collector_kwargs["headless"] = args.headless
    collector = CollectorRegistry.create(
        args.mode,
        **collector_kwargs,
    )
    dataset_root = collector.run()
    print(f"Dataset saved at: {dataset_root}")


if __name__ == "__main__":
    main()
