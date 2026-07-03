from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "source"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ur3e_pnp.config_io import load_yaml
from ur3e_pnp.data.replay import run_dataset_replay


def _ensure_section(config: dict[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key)
    if not isinstance(value, dict):
        value = {}
        config[key] = value
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay UR3e PnP LeRobot dataset episodes.")
    parser.add_argument("--config", default="configs/replay_cfg/replay_dataset.yaml")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--start-episode", type=int, default=None)
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--post-episode-hold-s", type=float, default=None)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    dataset_cfg = _ensure_section(config, "dataset")
    env_cfg = _ensure_section(config, "env")
    replay_cfg = _ensure_section(config, "replay")

    if args.dataset_root is not None:
        dataset_cfg["root"] = args.dataset_root
    if args.repo_id is not None:
        dataset_cfg["repo_id"] = args.repo_id
    if args.start_episode is not None:
        replay_cfg["start_episode"] = args.start_episode
    if args.num_episodes is not None:
        replay_cfg["num_episodes"] = args.num_episodes
    if args.fps is not None:
        env_cfg["fps"] = args.fps
    if args.post_episode_hold_s is not None:
        replay_cfg["post_episode_hold_s"] = args.post_episode_hold_s
    if args.no_render:
        env_cfg["render"] = False

    result = run_dataset_replay(config)
    print(
        "Replay finished: "
        f"episodes={result.episodes_replayed}, frames={result.frames_replayed}, "
        f"range=[{result.start_episode}, {result.end_episode}), log={result.log_path}"
    )


if __name__ == "__main__":
    main()
