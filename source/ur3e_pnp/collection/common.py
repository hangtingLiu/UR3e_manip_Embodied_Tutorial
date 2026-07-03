from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..paths import resolve_repo_path


TASK_OBJECTS = ("apple", "banana")
TASK_MODES = ("single", "binary")
DEFAULT_TASK_TEMPLATE = "Place the {object} on the plate."


@dataclass(frozen=True)
class EnvSettings:
    xml_path: Path
    seed: int | None
    action_type: str
    state_type: str
    episodes: int
    fps: int
    render: bool
    stabilize_steps: int
    verbose: bool
    initial_joint_noise_deg: float
    episode_timeout_s: float | None
    post_success_rollout_s: float


@dataclass(frozen=True)
class TaskSettings:
    mode: str = "single"
    object: str = "banana"
    instruction_template: str = DEFAULT_TASK_TEMPLATE


def env_settings_from_config(config: dict[str, Any]) -> EnvSettings:
    env_cfg = dict(config.get("env", {}) or {})
    dataset_cfg = dict(config.get("dataset", {}) or {})
    xml_path = resolve_repo_path(env_cfg.get("xml_path", "Assets/scenes/scene.xml"))
    if xml_path is None:
        raise ValueError("env.xml_path cannot be None.")
    seed = env_cfg.get("seed")
    episode_timeout_s = env_cfg.get("episode_timeout_s")
    episode_timeout_s = None if episode_timeout_s is None else float(episode_timeout_s)
    if episode_timeout_s is not None and episode_timeout_s <= 0:
        episode_timeout_s = None
    post_success_rollout_s = float(env_cfg.get("post_success_rollout_s", 0.0))
    if post_success_rollout_s < 0:
        raise ValueError("env.post_success_rollout_s must be >= 0.")
    return EnvSettings(
        xml_path=xml_path,
        seed=None if seed is None else int(seed),
        action_type=str(env_cfg.get("action_type", "joint_angle")),
        state_type=str(env_cfg.get("state_type", "joint_angle")),
        episodes=int(env_cfg.get("episodes", dataset_cfg.get("episodes", 50))),
        fps=int(env_cfg.get("fps", dataset_cfg.get("fps", 30))),
        render=bool(env_cfg.get("render", True)),
        stabilize_steps=int(env_cfg.get("stabilize_steps", 200)),
        verbose=bool(env_cfg.get("verbose", False)),
        initial_joint_noise_deg=float(env_cfg.get("initial_joint_noise_deg", 0.0)),
        episode_timeout_s=episode_timeout_s,
        post_success_rollout_s=post_success_rollout_s,
    )


def apply_task_overrides(
    config: dict[str, Any],
    *,
    task_mode: str | None = None,
    task_object: str | None = None,
) -> dict[str, Any]:
    updated = copy.deepcopy(config)
    task_cfg = dict(updated.get("task", {}) or {})
    if task_mode is not None:
        task_cfg["mode"] = task_mode
    if task_object is not None:
        task_cfg["object"] = task_object
    updated["task"] = task_cfg
    return updated


def task_settings_from_config(config: dict[str, Any]) -> TaskSettings:
    task_cfg = dict(config.get("task", {}) or {})
    mode = str(task_cfg.get("mode", "single")).lower()
    if mode not in TASK_MODES:
        raise ValueError(f"task.mode must be one of {TASK_MODES}, got {mode!r}.")

    obj = str(task_cfg.get("object", "banana")).lower()
    if obj not in TASK_OBJECTS:
        raise ValueError(f"task.object must be one of {TASK_OBJECTS}, got {obj!r}.")

    template = str(task_cfg.get("instruction_template", DEFAULT_TASK_TEMPLATE))
    if "{object}" not in template:
        raise ValueError("task.instruction_template must include the '{object}' placeholder.")

    return TaskSettings(mode=mode, object=obj, instruction_template=template)


def task_instruction(object_name: str, template: str = DEFAULT_TASK_TEMPLATE) -> str:
    if object_name not in TASK_OBJECTS:
        raise ValueError(f"object_name must be one of {TASK_OBJECTS}, got {object_name!r}.")
    return template.format(object=object_name)


def select_task_object(settings: TaskSettings, rng: random.Random) -> str:
    if settings.mode == "single":
        return settings.object
    return rng.choice(TASK_OBJECTS)


def apply_task_to_env(env: Any, settings: TaskSettings, rng: random.Random) -> str:
    object_name = select_task_object(settings, rng)
    env.set_instruction(task_instruction(object_name, settings.instruction_template))
    return object_name
