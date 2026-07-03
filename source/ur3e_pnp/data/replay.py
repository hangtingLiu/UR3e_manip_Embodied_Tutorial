from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..envs.mujoco.ur3e_env import UR3ePnPEnv
from ..logging_utils import configure_logging
from ..paths import resolve_repo_path


@dataclass(frozen=True)
class ReplaySettings:
    dataset_root: Path
    repo_id: str
    xml_path: Path
    start_episode: int = 0
    num_episodes: int | None = None
    fps: int = 30
    render: bool = True
    action_key: str = "action"
    action_type: str = "joint_angle"
    state_type: str = "joint_angle"
    seed: int | None = None
    stabilize_steps: int = 100
    post_episode_hold_s: float = 0.0
    log_dir: str | Path = "logs"


@dataclass(frozen=True)
class ReplayResult:
    dataset_root: Path
    start_episode: int
    end_episode: int
    episodes_replayed: int
    frames_replayed: int
    log_path: Path


def _scalar_to_int(value: Any) -> int:
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32).reshape(-1)


def _read_info(dataset_root: Path) -> dict[str, Any]:
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"LeRobot dataset info not found: {info_path}")
    with info_path.open("r", encoding="utf-8") as fin:
        return json.load(fin)


def _resolve_dataset_root(dataset_cfg: dict[str, Any]) -> tuple[Path, str]:
    repo_id = str(dataset_cfg.get("repo_id", "ur3e_pnp_teleop"))
    root = resolve_repo_path(dataset_cfg.get("root", "Datasets/collect_data"))
    if root is None:
        raise ValueError("dataset.root cannot be None.")

    if (root / "meta" / "info.json").exists():
        return root, repo_id

    candidate = root / repo_id
    if (candidate / "meta" / "info.json").exists():
        return candidate, repo_id

    raise FileNotFoundError(
        "Could not find a LeRobot dataset. Set dataset.root to either the exact "
        f"dataset directory or its parent. Tried: {root} and {candidate}"
    )


def settings_from_config(config: dict[str, Any]) -> ReplaySettings:
    dataset_cfg = dict(config.get("dataset", {}) or {})
    env_cfg = dict(config.get("env", {}) or {})
    replay_cfg = dict(config.get("replay", {}) or {})
    log_cfg = dict(config.get("logging", {}) or {})

    dataset_root, repo_id = _resolve_dataset_root(dataset_cfg)
    xml_path = resolve_repo_path(env_cfg.get("xml_path", "Assets/scenes/scene.xml"))
    if xml_path is None:
        raise ValueError("env.xml_path cannot be None.")

    seed = env_cfg.get("seed")
    num_episodes = replay_cfg.get("num_episodes")
    post_episode_hold_s = float(replay_cfg.get("post_episode_hold_s", 0.0))
    if post_episode_hold_s < 0:
        raise ValueError("replay.post_episode_hold_s must be >= 0.")
    return ReplaySettings(
        dataset_root=dataset_root,
        repo_id=repo_id,
        xml_path=xml_path,
        start_episode=int(replay_cfg.get("start_episode", 0)),
        num_episodes=None if num_episodes is None else int(num_episodes),
        fps=int(env_cfg.get("fps", dataset_cfg.get("fps", 30))),
        render=bool(env_cfg.get("render", True)),
        action_key=str(replay_cfg.get("action_key", "action")),
        action_type=str(env_cfg.get("action_type", "joint_angle")),
        state_type=str(env_cfg.get("state_type", "joint_angle")),
        seed=None if seed is None else int(seed),
        stabilize_steps=int(env_cfg.get("stabilize_steps", 100)),
        post_episode_hold_s=post_episode_hold_s,
        log_dir=log_cfg.get("dir", "logs"),
    )


def _episode_rows(hf_dataset: Any, episodes: set[int]) -> dict[int, list[int]]:
    episode_to_rows: dict[int, list[int]] = defaultdict(list)
    for row_idx, episode_value in enumerate(hf_dataset["episode_index"]):
        episode_idx = _scalar_to_int(episode_value)
        if episode_idx in episodes:
            episode_to_rows[episode_idx].append(row_idx)
    return dict(episode_to_rows)


def _task_from_frame(dataset: Any, frame: dict[str, Any]) -> str | None:
    task_idx = frame.get("task_index")
    if task_idx is None:
        return None
    try:
        return str(dataset.meta.tasks.iloc[_scalar_to_int(task_idx)].name)
    except Exception:
        return None


def _restore_object_state_from_frame(env: UR3ePnPEnv, frame: dict[str, Any]) -> bool:
    if "observation.object_position" not in frame:
        return False

    positions = _to_numpy(frame["observation.object_position"])
    if "observation.object_rotation" in frame:
        rotations = _to_numpy(frame["observation.object_rotation"])
    else:
        rotations = np.tile(np.eye(3, dtype=np.float32), (3, 1, 1)).reshape(-1)
    env.set_obj_scene_state(positions, rotations)
    return True


def _wait_for_replay_tick(env: UR3ePnPEnv, fps: int) -> bool:
    if fps <= 0:
        return env.env.is_viewer_alive()
    while env.env.is_viewer_alive():
        env.step_env()
        if env.env.loop_every(HZ=fps):
            return True
    return False


def run_dataset_replay(config: dict[str, Any] | ReplaySettings) -> ReplayResult:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    settings = config if isinstance(config, ReplaySettings) else settings_from_config(config)
    logger, log_path = configure_logging("replay_dataset", log_dir=settings.log_dir)
    info = _read_info(settings.dataset_root)
    total_episodes = int(info.get("total_episodes", 0))
    if total_episodes < 1:
        raise ValueError(f"Dataset has no episodes: {settings.dataset_root}")
    if settings.start_episode < 0:
        raise ValueError("replay.start_episode must be >= 0.")
    if settings.start_episode >= total_episodes:
        raise ValueError(
            f"replay.start_episode={settings.start_episode} is out of range; "
            f"dataset has {total_episodes} episodes."
        )
    if settings.num_episodes is not None and settings.num_episodes < 1:
        raise ValueError("replay.num_episodes must be >= 1 when set.")

    end_episode = (
        total_episodes
        if settings.num_episodes is None
        else min(total_episodes, settings.start_episode + settings.num_episodes)
    )
    episodes = list(range(settings.start_episode, end_episode))
    logger.info(
        "loading dataset=%s episodes=%s fps=%d post_episode_hold_s=%.1f",
        settings.dataset_root,
        episodes,
        settings.fps,
        settings.post_episode_hold_s,
    )
    dataset = LeRobotDataset(
        repo_id=settings.repo_id,
        root=settings.dataset_root,
        episodes=episodes,
    )
    rows_by_episode = _episode_rows(dataset.hf_dataset, set(episodes))
    env = UR3ePnPEnv(
        xml_path=str(settings.xml_path),
        seed=settings.seed,
        action_type=settings.action_type,
        state_type=settings.state_type,
    )

    frames_replayed = 0
    episodes_replayed = 0
    logger.info(
        "replay started root=%s start=%d end=%d action_key=%s action_type=%s log=%s",
        settings.dataset_root,
        settings.start_episode,
        end_episode,
        settings.action_key,
        settings.action_type,
        log_path,
    )
    try:
        for episode_idx in episodes:
            if not env.env.is_viewer_alive():
                break

            episode_seed = None if settings.seed is None else settings.seed + episode_idx
            env.reset(seed=episode_seed)
            for _ in range(settings.stabilize_steps):
                env.step_env()

            row_indices = rows_by_episode.get(episode_idx, [])
            if not row_indices:
                logger.warning("episode %d has no frames; skipped", episode_idx)
                continue

            first_frame = dataset.hf_dataset[row_indices[0]]
            task = _task_from_frame(dataset, first_frame)
            if task:
                try:
                    env.set_instruction(task)
                except ValueError:
                    logger.warning("episode %d has unsupported task text: %s", episode_idx, task)
            if not _restore_object_state_from_frame(env, first_frame):
                logger.warning(
                    "episode %d has no recorded object pose; using reset-sampled object poses",
                    episode_idx,
                )

            for row_idx in row_indices:
                if not _wait_for_replay_tick(env, settings.fps):
                    break
                frame = dataset.hf_dataset[row_idx]
                if settings.action_key not in frame:
                    raise KeyError(
                        f"Action key '{settings.action_key}' not found in dataset frame. "
                        f"Available keys: {sorted(frame.keys())}"
                    )
                action = _to_numpy(frame[settings.action_key])
                if action.shape[0] < 7:
                    raise ValueError(
                        f"Expected action with at least 7 values, got shape {action.shape}."
                    )
                env.step(action[:7])
                env.step_env()
                if settings.render:
                    env.grab_image()
                    env.render(idx=episode_idx)
                frames_replayed += 1

            hold_steps = 0
            if settings.fps > 0 and settings.post_episode_hold_s > 0:
                hold_steps = int(round(settings.post_episode_hold_s * settings.fps))
            for _ in range(hold_steps):
                if not _wait_for_replay_tick(env, settings.fps):
                    break
                env.step_env()
                if settings.render:
                    env.grab_image()
                    env.render(idx=episode_idx)

            episodes_replayed += 1
            logger.info(
                "episode %d replayed frames=%d hold_steps=%d task=%s",
                episode_idx,
                len(row_indices),
                hold_steps,
                task or "<unknown>",
            )
    finally:
        env.env.close_viewer()
        logger.info(
            "replay finished episodes=%d frames=%d",
            episodes_replayed,
            frames_replayed,
        )

    return ReplayResult(
        dataset_root=settings.dataset_root,
        start_episode=settings.start_episode,
        end_episode=end_episode,
        episodes_replayed=episodes_replayed,
        frames_replayed=frames_replayed,
        log_path=log_path,
    )
