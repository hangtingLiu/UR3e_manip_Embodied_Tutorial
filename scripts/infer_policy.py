from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "source"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ur3e_pnp.config_io import load_yaml
from ur3e_pnp.data.lerobot_schema import resize_image
from ur3e_pnp.envs.mujoco.ur3e_env import UR3ePnPEnv
from ur3e_pnp.logging_utils import configure_logging
from ur3e_pnp.paths import resolve_repo_path
from ur3e_pnp.policies import LeRobotPolicyAdapter


TASK_OBJECTS = ("apple", "banana")
TASK_MODES = ("single", "binary")
DEFAULT_TASK_TEMPLATE = "Place the {object} on the plate."


@dataclass(frozen=True)
class InferenceTaskSettings:
    mode: str
    object: str
    instruction_template: str
    legacy_task: str | None = None


def _print_inference_summary(success_count: int, failure_count: int) -> None:
    completed = success_count + failure_count
    success_rate = 0.0 if completed == 0 else 100.0 * success_count / completed
    print(
        "\n"
        "============================================================\n"
        "INFERENCE SUMMARY\n"
        f"Episodes completed: {completed}\n"
        f"Successes: {success_count}\n"
        f"Failures/timeouts: {failure_count}\n"
        f"Success rate: {success_rate:.1f}%\n"
        "============================================================"
    )


def _build_observation(env: UR3ePnPEnv, image_size: tuple[int, int]) -> dict:
    agent_image, wrist_image, side_image = env.grab_image()
    return {
        "observation.images.agentview": resize_image(agent_image, image_size),
        "observation.images.egocentric": resize_image(wrist_image, image_size),
        "observation.images.sideview": resize_image(side_image, image_size),
        "observation.state": env.get_joint_state().astype(np.float32),
        "task": env.instruction,
    }


def _task_settings_from_config(config: dict, policy_cfg: dict) -> InferenceTaskSettings:
    if "task" not in config:
        legacy_task = policy_cfg.get("task")
        if legacy_task is None:
            return InferenceTaskSettings(
                mode="single",
                object="banana",
                instruction_template=DEFAULT_TASK_TEMPLATE,
            )
        return InferenceTaskSettings(
            mode="single",
            object="banana",
            instruction_template=DEFAULT_TASK_TEMPLATE,
            legacy_task=str(legacy_task),
        )

    task_cfg = dict(config.get("task", {}) or {})
    mode = str(task_cfg.get("mode", "single")).lower()
    if mode not in TASK_MODES:
        raise ValueError(f"task.mode must be one of {TASK_MODES}, got {mode!r}.")

    object_name = "banana"
    if mode == "single":
        object_name = str(task_cfg.get("object", "banana")).lower()
        if object_name not in TASK_OBJECTS:
            raise ValueError(f"task.object must be one of {TASK_OBJECTS}, got {object_name!r}.")

    template = str(task_cfg.get("instruction_template", DEFAULT_TASK_TEMPLATE))
    if "{object}" not in template:
        raise ValueError("task.instruction_template must include the '{object}' placeholder.")

    return InferenceTaskSettings(
        mode=mode,
        object=object_name,
        instruction_template=template,
    )


def _select_task_instruction(settings: InferenceTaskSettings, rng: random.Random) -> str:
    if settings.legacy_task is not None:
        return settings.legacy_task
    object_name = settings.object if settings.mode == "single" else rng.choice(TASK_OBJECTS)
    return settings.instruction_template.format(object=object_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run UR3e PnP policy inference.")
    parser.add_argument("--config", default="configs/infer_cfg/pi05.yaml")
    args = parser.parse_args()

    config = load_yaml(args.config)
    logger, _ = configure_logging(
        "infer_policy",
        log_dir=dict(config.get("logging", {}) or {}).get("dir", "logs"),
    )
    env_cfg = dict(config.get("env", {}) or {})
    policy_cfg = dict(config.get("policy", {}) or {})
    task_settings = _task_settings_from_config(config, policy_cfg)
    task_rng = random.Random(env_cfg.get("seed"))
    image_size = tuple(int(v) for v in config.get("image_size", [640, 480]))

    xml_path = resolve_repo_path(env_cfg.get("xml_path", "Assets/scenes/scene.xml"))
    if xml_path is None:
        raise ValueError("env.xml_path cannot be None.")
    env = UR3ePnPEnv(
        xml_path=str(xml_path),
        seed=env_cfg.get("seed"),
        action_type="joint_angle",
        state_type="joint_angle",
    )
    task = _select_task_instruction(task_settings, task_rng)
    env.set_instruction(task)
    policy = LeRobotPolicyAdapter(
        policy_path=policy_cfg["path"],
        dataset_root=policy_cfg["dataset_root"],
        dataset_repo_id=policy_cfg.get("dataset_repo_id"),
        task=task,
        device=str(policy_cfg.get("device", "cuda")),
    )

    fps = int(config.get("fps", 30))
    max_steps = int(config.get("max_steps", 1000))
    episodes_cfg = config.get("episodes")
    max_episodes = None if episodes_cfg is None else int(episodes_cfg)
    if max_episodes is not None and max_episodes <= 0:
        max_episodes = None
    post_success_rollout_s = float(config.get("post_success_rollout_s", 0.0))
    if post_success_rollout_s < 0:
        raise ValueError("post_success_rollout_s must be >= 0.")
    episode_id = 0
    step = 0
    success_count = 0
    failure_count = 0
    success_rollout_start_time = None
    logger.info(
        "inference started episodes=%s fps=%d max_steps=%d post_success_rollout_s=%.1f",
        "unlimited" if max_episodes is None else max_episodes,
        fps,
        max_steps,
        post_success_rollout_s,
    )
    print(
        "Starting inference: "
        f"episodes={'unlimited' if max_episodes is None else max_episodes}, "
        f"fps={fps}, max_steps={max_steps}, "
        f"post_success_rollout={post_success_rollout_s:.1f} s."
    )
    logger.info("episode %d task=%s", episode_id, env.instruction)
    print(f"Episode {episode_id} task: {env.instruction}")
    try:
        while env.env.is_viewer_alive() and (
            max_episodes is None or episode_id < max_episodes
        ):
            env.step_env()
            if not env.env.loop_every(HZ=fps):
                continue
            sim_time = env.env.data.time
            success_now = env.check_success()
            if success_now:
                if success_rollout_start_time is None:
                    success_rollout_start_time = sim_time
                    logger.info(
                        "episode %d success detected; rolling out %.1fs before reset",
                        episode_id,
                        post_success_rollout_s,
                    )
                    print(
                        "\n"
                        "============================================================\n"
                        f"SUCCESS DETECTED: inference episode {episode_id}\n"
                        f"Waiting for {post_success_rollout_s:.1f} s of stable success "
                        "before counting it.\n"
                        "============================================================"
                    )
            elif success_rollout_start_time is not None:
                success_rollout_start_time = None
                logger.info(
                    "episode %d success lost; continuing inference",
                    episode_id,
                )
            success_rollout_done = (
                success_rollout_start_time is not None
                and sim_time - success_rollout_start_time >= post_success_rollout_s
            )
            if success_rollout_done or step >= max_steps:
                reason = "success" if success_rollout_done else "max_steps"
                episode_succeeded = success_rollout_done
                if success_rollout_done:
                    success_count += 1
                    print(
                        "\n"
                        "============================================================\n"
                        f"EPISODE SUCCESS: episode {episode_id}\n"
                        f"Running success rate: "
                        f"{100.0 * success_count / (success_count + failure_count):.1f}% "
                        f"({success_count}/{success_count + failure_count})\n"
                        "============================================================"
                    )
                else:
                    failure_count += 1
                    print(
                        "\n"
                        "============================================================\n"
                        f"EPISODE FAILED/TIMEOUT: episode {episode_id}\n"
                        f"Reached max_steps={max_steps} without stable success.\n"
                        f"Running success rate: "
                        f"{100.0 * success_count / (success_count + failure_count):.1f}% "
                        f"({success_count}/{success_count + failure_count})\n"
                        "============================================================"
                    )
                logger.info(
                    "episode %d reset step=%d reason=%s success=%s",
                    episode_id,
                    step,
                    reason,
                    episode_succeeded,
                )
                policy.reset()
                episode_id += 1
                step = 0
                success_rollout_start_time = None
                if max_episodes is not None and episode_id >= max_episodes:
                    continue
                env.reset(seed=env_cfg.get("seed"))
                task = _select_task_instruction(task_settings, task_rng)
                env.set_instruction(task)
                logger.info("episode %d task=%s", episode_id, env.instruction)
                print(f"Episode {episode_id} task: {env.instruction}")
                continue
            action = policy.select_action(_build_observation(env, image_size))
            env.step(action[:7])
            env.render(idx=episode_id)
            step += 1
    finally:
        env.env.close_viewer()
        _print_inference_summary(success_count, failure_count)
        logger.info("inference closed")


if __name__ == "__main__":
    main()
