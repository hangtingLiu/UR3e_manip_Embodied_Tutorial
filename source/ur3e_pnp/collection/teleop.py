from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np

from .common import apply_task_overrides, apply_task_to_env, env_settings_from_config, task_settings_from_config
from .registry import register_collector
from ..config_io import load_yaml
from ..data.lerobot_schema import observation_frame_from_env
from ..data.recorder import create_lerobot_dataset, dataset_settings_from_config
from ..envs.mujoco.ur3e_env import UR3ePnPEnv
from ..logging_utils import configure_logging


@register_collector("teleop")
class TeleopCollector:
    def __init__(
        self,
        config_path: str | Path,
        task_mode: str | None = None,
        task_object: str | None = None,
    ) -> None:
        self.config = apply_task_overrides(
            load_yaml(config_path),
            task_mode=task_mode,
            task_object=task_object,
        )
        log_cfg = dict(self.config.get("logging", {}) or {})
        self.logger, self.log_path = configure_logging(
            "collect_teleop",
            log_dir=log_cfg.get("dir", "logs"),
            console=bool(log_cfg.get("console", False)),
        )

    def run(self) -> Path:
        env_settings = env_settings_from_config(self.config)
        task_settings = task_settings_from_config(self.config)
        dataset_settings = dataset_settings_from_config(self.config)
        dataset = create_lerobot_dataset(dataset_settings)
        self.logger.info("dataset root=%s", dataset.root)
        print(
            "Starting teleop collection: "
            f"episodes={env_settings.episodes}, fps={env_settings.fps}, "
            f"task_mode={task_settings.mode}, object={task_settings.object}."
        )
        timeout_text = (
            "disabled"
            if env_settings.episode_timeout_s is None
            else f"{env_settings.episode_timeout_s:.1f} s"
        )
        post_success_text = f"{env_settings.post_success_rollout_s:.1f} s"
        print(
            "Initial joint noise: "
            f"+/-{env_settings.initial_joint_noise_deg:.1f} deg; "
            f"episode timeout: {timeout_text}; "
            f"post-success rollout: {post_success_text}."
        )
        print("")
        print("=== TELEOP CONTROLS ===")
        print("Move XY: W/S/A/D")
        print("Move Z: Up/Down")
        print("Rotate: Left/Right/R/F/Q/E")
        print("Gripper: Space")
        print("Reset episode: Z")
        print("=======================")
        print("Recording starts after the first non-zero action. Close the viewer to finish early.")

        env = UR3ePnPEnv(
            xml_path=str(env_settings.xml_path),
            seed=env_settings.seed,
            action_type=env_settings.action_type,
            state_type=env_settings.state_type,
            verbose=env_settings.verbose,
            initial_joint_noise_deg=env_settings.initial_joint_noise_deg,
        )
        task_rng = random.Random(env_settings.seed)
        apply_task_to_env(env, task_settings, task_rng)
        action = np.zeros(7, dtype=np.float32)
        episode_id = 0
        record_flag = False
        episode_start_time = None
        success_rollout_start_time = None

        self.logger.info(
            "teleop started episodes=%d fps=%d task_mode=%s object=%s log=%s",
            env_settings.episodes,
            env_settings.fps,
            task_settings.mode,
            task_settings.object,
            self.log_path,
        )
        try:
            while env.env.is_viewer_alive() and episode_id < env_settings.episodes:
                env.step_env()
                if not env.env.loop_every(HZ=env_settings.fps):
                    continue

                action, reset = env.teleop_robot()
                if not record_flag and np.any(action != 0):
                    record_flag = True
                    episode_start_time = env.env.data.time
                    success_rollout_start_time = None
                    self.logger.info(
                        "episode %d recording started task=%s",
                        episode_id,
                        env.instruction,
                    )
                if (
                    record_flag
                    and env_settings.episode_timeout_s is not None
                    and episode_start_time is not None
                    and env.env.data.time - episode_start_time >= env_settings.episode_timeout_s
                ):
                    env.reset(seed=env_settings.seed)
                    apply_task_to_env(env, task_settings, task_rng)
                    dataset.clear_episode_buffer()
                    record_flag = False
                    episode_start_time = None
                    success_rollout_start_time = None
                    self.logger.info("episode %d reset by timeout", episode_id)
                    print(f"Episode {episode_id} timed out and was reset without saving.")
                    continue
                if reset:
                    env.reset(seed=env_settings.seed)
                    apply_task_to_env(env, task_settings, task_rng)
                    dataset.clear_episode_buffer()
                    record_flag = False
                    episode_start_time = None
                    success_rollout_start_time = None
                    self.logger.info("episode %d reset by user", episode_id)
                    continue

                joint_q = env.step(action)
                frame_action = env.q[:7].astype(np.float32)
                frame = observation_frame_from_env(
                    env,
                    frame_action,
                    image_size=dataset_settings.image_size,
                )
                frame["observation.state"] = joint_q.astype(np.float32)
                if record_flag:
                    dataset.add_frame(frame)
                    sim_time = env.env.data.time
                    success_now = env.check_success()
                    if success_now:
                        if success_rollout_start_time is None:
                            success_rollout_start_time = sim_time
                            self.logger.info(
                                "episode %d success detected; "
                                "recording %.1fs post-success rollout",
                                episode_id,
                                env_settings.post_success_rollout_s,
                            )
                            print(
                                "\n"
                                "============================================================\n"
                                f"SUCCESS DETECTED: episode {episode_id}\n"
                                f"Recording {env_settings.post_success_rollout_s:.1f} s "
                                "of stable post-success rollout before saving.\n"
                                "============================================================"
                            )
                    elif success_rollout_start_time is not None:
                        success_rollout_start_time = None
                        self.logger.info(
                            "episode %d success lost; continuing collection",
                            episode_id,
                        )
                    if (
                        success_rollout_start_time is not None
                        and sim_time - success_rollout_start_time
                        >= env_settings.post_success_rollout_s
                    ):
                        dataset.save_episode()
                        self.logger.info("episode %d saved by success", episode_id)
                        print(
                            "\n"
                            "============================================================\n"
                            f"EPISODE SAVED: episode {episode_id} succeeded.\n"
                            "============================================================"
                        )
                        env.reset(seed=env_settings.seed)
                        apply_task_to_env(env, task_settings, task_rng)
                        episode_id += 1
                        record_flag = False
                        episode_start_time = None
                        success_rollout_start_time = None
                        continue

                if env_settings.render:
                    env.render(idx=episode_id)
        finally:
            env.env.close_viewer()
            dataset.finalize()
            self.logger.info("dataset finalized at %s", dataset.root)

        return Path(dataset.root)
