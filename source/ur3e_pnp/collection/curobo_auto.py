from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import glfw
import numpy as np
from scipy.spatial.transform import Rotation as R

from .common import apply_task_overrides, apply_task_to_env, env_settings_from_config, task_settings_from_config
from .registry import register_collector
from ..config_io import load_yaml
from ..data.lerobot_schema import observation_frame_from_env
from ..data.recorder import (
    create_lerobot_dataset,
    dataset_settings_from_config,
    prepare_lerobot_dataset_path,
)
from ..envs.mujoco.ur3e_env import UR3ePnPEnv
from ..logging_utils import configure_logging
from ..planners.curobo_v2 import UR3E_JOINT_NAMES, UR3ECuroboPlanner


@register_collector("curobo")
class CuroboAutoCollector:
    def __init__(
        self,
        config_path: str | Path,
        task_mode: str | None = None,
        task_object: str | None = None,
        headless: bool = False,
    ) -> None:
        self.config = apply_task_overrides(
            load_yaml(config_path),
            task_mode=task_mode,
            task_object=task_object,
        )
        self.headless = bool(headless)
        if self.headless:
            env_cfg = dict(self.config.get("env", {}) or {})
            env_cfg["render"] = False
            self.config["env"] = env_cfg
        log_cfg = dict(self.config.get("logging", {}) or {})
        self.logger, self.log_path = configure_logging(
            "collect_curobo",
            log_dir=log_cfg.get("dir", "logs"),
            console=bool(log_cfg.get("console", False)),
        )

    def _wrap_to_pi(self, angle: float) -> float:
        return float((angle + np.pi) % (2 * np.pi) - np.pi)

    def _target_quaternion_from_yaw(self, yaw: float) -> np.ndarray:
        r_base = R.from_euler("x", 180, degrees=True)
        r_yaw = R.from_euler("z", yaw)
        quat_xyzw = (r_yaw * r_base).as_quat()
        return np.asarray(
            [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]],
            dtype=np.float32,
        )

    def _target_quaternion_candidates(
        self,
        obj_rot_mat: np.ndarray,
    ) -> list[tuple[float, np.ndarray]]:
        yaw_obj = R.from_matrix(obj_rot_mat).as_euler("xyz")[2]
        # The two-finger gripper is 180 deg symmetric around tool z. Keep both
        # equivalent yaws and let planning choose the smaller joint motion.
        yaw = self._wrap_to_pi(yaw_obj - np.pi / 2)
        yaws = [yaw, self._wrap_to_pi(yaw + np.pi)]
        return [
            (candidate, self._target_quaternion_from_yaw(candidate))
            for candidate in yaws
        ]

    def _joint_position_limits(self, env: UR3ePnPEnv) -> np.ndarray:
        joint_idxs = [
            env.env.joint_names.index(joint_name)
            for joint_name in UR3E_JOINT_NAMES
        ]
        return np.asarray(env.env.joint_ranges[joint_idxs], dtype=np.float32)

    def _unwrap_revolute_trajectory(
        self,
        traj: np.ndarray,
        q_start: np.ndarray,
        joint_limits: np.ndarray,
    ) -> np.ndarray:
        unwrapped = np.asarray(traj, dtype=np.float32).copy()
        prev = np.asarray(q_start, dtype=np.float32).copy()
        offsets = np.arange(-2, 3, dtype=np.float32) * (2 * np.pi)
        for step_idx in range(len(unwrapped)):
            for joint_idx in range(unwrapped.shape[1]):
                lower, upper = joint_limits[joint_idx]
                candidates = unwrapped[step_idx, joint_idx] + offsets
                valid = candidates[
                    (candidates >= lower - 1e-4) & (candidates <= upper + 1e-4)
                ]
                if len(valid) == 0:
                    valid = candidates
                closest_idx = np.argmin(np.abs(valid - prev[joint_idx]))
                unwrapped[step_idx, joint_idx] = valid[closest_idx]
            prev = unwrapped[step_idx]
        return unwrapped

    def _trajectory_motion_score(self, traj: np.ndarray, q_start: np.ndarray) -> float:
        if traj is None or len(traj) == 0:
            return float("inf")
        path = np.vstack([np.asarray(q_start, dtype=np.float32), traj])
        weights = np.asarray([1.0, 1.0, 1.0, 1.0, 1.0, 2.0], dtype=np.float32)
        motion = np.sum(np.abs(np.diff(path, axis=0)) * weights)
        wrist_limit_bias = 0.1 * np.max(np.abs(traj[:, -1]))
        return float(motion + wrist_limit_bias)

    def _plan_or_none(
        self,
        planner: UR3ECuroboPlanner,
        env: UR3ePnPEnv,
        target_robot: list[float],
        target_quat: np.ndarray,
        label: str,
    ) -> np.ndarray | None:
        q_curr = env.env.get_qpos_joints(joint_names=list(UR3E_JOINT_NAMES))
        t0 = time.time()
        traj = planner.plan_pose(q_curr, target_robot, target_quat)
        if traj is not None:
            traj = self._unwrap_revolute_trajectory(
                traj,
                q_curr,
                self._joint_position_limits(env),
            )
        self.logger.info(
            "%s planning %s in %.3fs",
            label,
            "succeeded" if traj is not None else "failed",
            time.time() - t0,
        )
        return traj

    def _plan_symmetric_pose_or_none(
        self,
        planner: UR3ECuroboPlanner,
        env: UR3ePnPEnv,
        target_robot: list[float],
        target_quat_candidates: list[tuple[float, np.ndarray]],
        label: str,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        q_curr = env.env.get_qpos_joints(joint_names=list(UR3E_JOINT_NAMES))
        best_traj = None
        best_quat = None
        best_score = float("inf")
        best_yaw = None
        for yaw, target_quat in target_quat_candidates:
            candidate_label = f"{label}_yaw_{np.degrees(yaw):.1f}"
            traj = self._plan_or_none(
                planner,
                env,
                target_robot,
                target_quat,
                candidate_label,
            )
            score = self._trajectory_motion_score(traj, q_curr)
            self.logger.info(
                "%s score=%.3f wrist_3_end=%.1fdeg",
                candidate_label,
                score,
                (
                    np.degrees(traj[-1, -1])
                    if traj is not None and len(traj) > 0
                    else float("nan")
                ),
            )
            if traj is not None and score < best_score:
                best_traj = traj
                best_quat = target_quat
                best_score = score
                best_yaw = yaw
        if best_traj is not None:
            self.logger.info(
                "%s selected yaw %.1fdeg score=%.3f",
                label,
                np.degrees(best_yaw),
                best_score,
            )
        return best_traj, best_quat

    def _gripper_is_open(self, env: UR3ePnPEnv, threshold: float) -> bool:
        return env.is_gripper_open(threshold=threshold)

    def run(self) -> Path:
        env_settings = env_settings_from_config(self.config)
        task_settings = task_settings_from_config(self.config)
        dataset_settings = dataset_settings_from_config(self.config)
        auto_cfg = dict(self.config.get("auto", {}) or {})
        planner_cfg = dict(self.config.get("planner", {}) or {})
        planner_config_path = planner_cfg.get(
            "config", "configs/curobo_cfg/ur3e_ag95_motiongen.yaml"
        )
        success_wait_timeout_s = auto_cfg.get("success_wait_timeout_s", 3.0)
        success_wait_timeout_s = (
            None if success_wait_timeout_s is None else float(success_wait_timeout_s)
        )
        if success_wait_timeout_s is not None and success_wait_timeout_s <= 0:
            success_wait_timeout_s = None

        prepare_lerobot_dataset_path(dataset_settings)
        print(
            "Starting cuRobo automatic collection: "
            f"episodes={env_settings.episodes}, fps={env_settings.fps}, "
            f"task_mode={task_settings.mode}, object={task_settings.object}."
        )
        timeout_text = (
            "disabled"
            if env_settings.episode_timeout_s is None
            else f"{env_settings.episode_timeout_s:.1f} s"
        )
        success_wait_timeout_text = (
            "disabled"
            if success_wait_timeout_s is None
            else f"{success_wait_timeout_s:.1f} s"
        )
        print(
            "Initial joint noise: "
            f"+/-{env_settings.initial_joint_noise_deg:.1f} deg; "
            f"episode timeout: {timeout_text}; "
            f"success wait timeout: {success_wait_timeout_text}; "
            f"post-success rollout: {env_settings.post_success_rollout_s:.1f} s."
        )
        if self.headless:
            print("Headless mode enabled: no MuJoCo viewer will be opened.")
        else:
            print("Press Z to reset the current episode. Close the viewer to finish early.")
        # Initialize cuRobo/CUDA before LeRobotDataset/PyAV to avoid a native
        # CUDA + video encoder + MuJoCo/OpenGL render-order segfault.
        print("Building cuRobo planner...")
        planner = UR3ECuroboPlanner.from_config(planner_config_path)
        print("cuRobo planner ready.")
        dataset = create_lerobot_dataset(dataset_settings, prepare=False)
        env = UR3ePnPEnv(
            xml_path=str(env_settings.xml_path),
            seed=env_settings.seed,
            action_type=env_settings.action_type,
            state_type=env_settings.state_type,
            verbose=env_settings.verbose,
            initial_joint_noise_deg=env_settings.initial_joint_noise_deg,
            headless=self.headless,
        )
        task_rng = random.Random(env_settings.seed)

        heights = {
            "approach": float(auto_cfg.get("approach_height", 0.25)),
            "grasp": float(auto_cfg.get("grasp_height", 0.18)),
            "lift": float(auto_cfg.get("lift_height", 0.30)),
            "pre_place": float(
                auto_cfg.get("pre_place_height", auto_cfg.get("lift_height", 0.30))
            ),
            "place": float(auto_cfg.get("place_height", 0.25)),
        }
        gripper_wait_steps = int(auto_cfg.get("gripper_wait_steps", 30))
        gripper_open_threshold = float(auto_cfg.get("gripper_open_threshold", 0.1))
        gripper_open_timeout_s = auto_cfg.get("gripper_open_timeout_s", 1.0)
        gripper_open_timeout_s = (
            None if gripper_open_timeout_s is None else float(gripper_open_timeout_s)
        )
        if gripper_open_timeout_s is not None and gripper_open_timeout_s <= 0:
            gripper_open_timeout_s = None

        episode_id = 0
        state = "INIT"
        traj: np.ndarray | None = None
        traj_step = 0
        gripper_target = 0.0
        wait_steps = 0
        record_flag = False
        last_traj_time = 0.0
        episode_start_time = None
        success_wait_start_time = None
        gripper_open_start_time = None
        success_rollout_start_time = None
        obj_name = "banana"
        obj_pos_before = None
        target_quat = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        obj_robot = np.zeros(3, dtype=np.float32)
        plate_robot = np.zeros(3, dtype=np.float32)

        self.logger.info(
            "curobo collection started episodes=%d fps=%d task_mode=%s object=%s log=%s",
            env_settings.episodes,
            env_settings.fps,
            task_settings.mode,
            task_settings.object,
            self.log_path,
        )
        try:
            while (self.headless or env.env.is_viewer_alive()) and episode_id < env_settings.episodes:
                env.step_env()
                sim_time = env.env.data.time

                if traj is not None and traj_step < len(traj):
                    env.q[:6] = traj[traj_step]
                    env.q[-1] = gripper_target
                    if (sim_time - last_traj_time) > (1.0 / env_settings.fps):
                        traj_step += 1
                        last_traj_time = sim_time
                elif traj is not None and len(traj) > 0:
                    env.q[:6] = traj[-1]
                    env.q[-1] = gripper_target

                if wait_steps > 0:
                    wait_steps -= 1

                if not self.headless and env.env.is_key_pressed_once(key=glfw.KEY_Z):
                    dataset.clear_episode_buffer()
                    record_flag = False
                    episode_start_time = None
                    success_wait_start_time = None
                    gripper_open_start_time = None
                    success_rollout_start_time = None
                    traj = None
                    state = "INIT"
                    self.logger.info("episode %d reset by user", episode_id)

                if not env.env.loop_every(HZ=env_settings.fps):
                    continue

                if record_flag:
                    dataset.add_frame(
                        observation_frame_from_env(
                            env,
                            env.q[:7].astype(np.float32),
                            image_size=dataset_settings.image_size,
                        )
                    )
                    if state == "WAIT_SUCCESS":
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
                                "episode %d success lost; continuing wait",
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
                            episode_id += 1
                            traj = None
                            record_flag = False
                            episode_start_time = None
                            success_wait_start_time = None
                            gripper_open_start_time = None
                            success_rollout_start_time = None
                            state = "INIT"
                            continue

                timeout_reason = None
                if (
                    record_flag
                    and env_settings.episode_timeout_s is not None
                    and episode_start_time is not None
                    and sim_time - episode_start_time >= env_settings.episode_timeout_s
                ):
                    timeout_reason = f"episode timeout ({env_settings.episode_timeout_s:.1f} s)"
                if (
                    record_flag
                    and state == "WAIT_SUCCESS"
                    and success_rollout_start_time is None
                    and success_wait_timeout_s is not None
                    and success_wait_start_time is not None
                    and sim_time - success_wait_start_time >= success_wait_timeout_s
                ):
                    timeout_reason = (
                        f"success wait timeout ({success_wait_timeout_s:.1f} s after post-place lift)"
                    )
                if (
                    record_flag
                    and state == "OPEN_GRIPPER"
                    and success_rollout_start_time is None
                    and gripper_open_timeout_s is not None
                    and gripper_open_start_time is not None
                    and sim_time - gripper_open_start_time >= gripper_open_timeout_s
                ):
                    timeout_reason = (
                        f"gripper open timeout ({gripper_open_timeout_s:.1f} s)"
                    )
                if timeout_reason is not None:
                    dataset.clear_episode_buffer()
                    record_flag = False
                    episode_start_time = None
                    success_wait_start_time = None
                    gripper_open_start_time = None
                    success_rollout_start_time = None
                    traj = None
                    traj_step = 0
                    gripper_target = 0.0
                    wait_steps = 0
                    state = "INIT"
                    self.logger.info("episode %d reset by %s", episode_id, timeout_reason)
                    print(
                        f"Episode {episode_id} hit {timeout_reason} "
                        "and was reset without saving."
                    )
                    continue

                if state == "INIT":
                    record_flag = False
                    success_wait_start_time = None
                    gripper_open_start_time = None
                    success_rollout_start_time = None
                    env.reset(seed=env_settings.seed)
                    obj_name = apply_task_to_env(env, task_settings, task_rng)
                    for _ in range(env_settings.stabilize_steps):
                        env.step_env()
                    sim_time = env.env.data.time
                    p_apple, r_apple = env.env.get_pR_body(body_name="body_apple")
                    p_banana, r_banana = env.env.get_pR_body(body_name="body_banana")
                    obj_pos, obj_rot = (p_apple, r_apple) if obj_name == "apple" else (p_banana, r_banana)
                    obj_pos_before = obj_pos.copy()
                    plate_pos = env.env.get_p_body("body_obj_plate_11")
                    target_quat_candidates = self._target_quaternion_candidates(obj_rot)
                    obj_robot = planner.world_to_robot(obj_pos)
                    plate_robot = planner.world_to_robot(plate_pos)
                    approach = [
                        obj_robot[0],
                        obj_robot[1],
                        obj_robot[2] + heights["approach"],
                    ]
                    traj, selected_quat = self._plan_symmetric_pose_or_none(
                        planner,
                        env,
                        approach,
                        target_quat_candidates,
                        "approach",
                    )
                    if traj is None or selected_quat is None:
                        dataset.clear_episode_buffer()
                        continue
                    target_quat = selected_quat
                    traj_step = 0
                    last_traj_time = sim_time
                    gripper_target = 0.0
                    record_flag = True
                    episode_start_time = sim_time
                    state = "APPROACH"
                    self.logger.info("episode %d task=%s", episode_id, env.instruction)

                elif state == "APPROACH" and traj is not None and traj_step >= len(traj):
                    grasp = [obj_robot[0], obj_robot[1], obj_robot[2] + heights["grasp"]]
                    traj = self._plan_or_none(planner, env, grasp, target_quat, "grasp")
                    if traj is None:
                        dataset.clear_episode_buffer()
                        record_flag = False
                        episode_start_time = None
                        success_wait_start_time = None
                        gripper_open_start_time = None
                        state = "INIT"
                        continue
                    state = "GRASP"
                    traj_step = 0
                    last_traj_time = sim_time

                elif state == "GRASP" and traj is not None and traj_step >= len(traj):
                    gripper_target = 1.0
                    env.q[-1] = 1.0
                    wait_steps = gripper_wait_steps
                    state = "CLOSE_GRIPPER"

                elif state == "CLOSE_GRIPPER" and wait_steps <= 0:
                    lift = [obj_robot[0], obj_robot[1], obj_robot[2] + heights["lift"]]
                    traj = self._plan_or_none(planner, env, lift, target_quat, "lift")
                    if traj is None:
                        dataset.clear_episode_buffer()
                        record_flag = False
                        episode_start_time = None
                        success_wait_start_time = None
                        gripper_open_start_time = None
                        state = "INIT"
                        continue
                    state = "LIFT"
                    traj_step = 0
                    last_traj_time = sim_time

                elif state == "LIFT" and traj is not None and traj_step >= len(traj):
                    p_apple, p_banana, _ = env.get_obj_pose()
                    obj_z_after = p_apple[2] if obj_name == "apple" else p_banana[2]
                    lifted = obj_pos_before is not None and obj_z_after - obj_pos_before[2] >= 0.03
                    if not lifted:
                        self.logger.info("episode %d discarded: object not lifted", episode_id)
                        dataset.clear_episode_buffer()
                        state = "INIT"
                        record_flag = False
                        episode_start_time = None
                        success_wait_start_time = None
                        gripper_open_start_time = None
                        continue
                    pre_place = [
                        plate_robot[0],
                        plate_robot[1],
                        plate_robot[2] + heights["pre_place"],
                    ]
                    traj = self._plan_or_none(
                        planner,
                        env,
                        pre_place,
                        target_quat,
                        "pre_place",
                    )
                    if traj is None:
                        dataset.clear_episode_buffer()
                        record_flag = False
                        episode_start_time = None
                        success_wait_start_time = None
                        gripper_open_start_time = None
                        state = "INIT"
                        continue
                    state = "PRE_PLACE"
                    traj_step = 0
                    last_traj_time = sim_time

                elif state == "PRE_PLACE" and traj is not None and traj_step >= len(traj):
                    place = [
                        plate_robot[0],
                        plate_robot[1],
                        plate_robot[2] + heights["place"],
                    ]
                    traj = self._plan_or_none(planner, env, place, target_quat, "place")
                    if traj is None:
                        dataset.clear_episode_buffer()
                        record_flag = False
                        episode_start_time = None
                        success_wait_start_time = None
                        gripper_open_start_time = None
                        state = "INIT"
                        continue
                    state = "PLACE"
                    traj_step = 0
                    last_traj_time = sim_time

                elif state == "PLACE" and traj is not None and traj_step >= len(traj):
                    gripper_target = 0.0
                    env.q[-1] = 0.0
                    wait_steps = gripper_wait_steps
                    gripper_open_start_time = sim_time
                    state = "OPEN_GRIPPER"

                elif (
                    state == "OPEN_GRIPPER"
                    and wait_steps <= 0
                    and self._gripper_is_open(env, gripper_open_threshold)
                ):
                    post_place_lift = [
                        plate_robot[0],
                        plate_robot[1],
                        plate_robot[2] + heights["pre_place"],
                    ]
                    traj = self._plan_or_none(
                        planner,
                        env,
                        post_place_lift,
                        target_quat,
                        "post_place_lift",
                    )
                    if traj is None:
                        dataset.clear_episode_buffer()
                        record_flag = False
                        episode_start_time = None
                        success_wait_start_time = None
                        gripper_open_start_time = None
                        state = "INIT"
                        continue
                    gripper_open_start_time = None
                    state = "POST_PLACE_LIFT"
                    traj_step = 0
                    last_traj_time = sim_time

                elif (
                    state == "POST_PLACE_LIFT"
                    and traj is not None
                    and traj_step >= len(traj)
                ):
                    success_wait_start_time = sim_time
                    state = "WAIT_SUCCESS"

                if env_settings.render:
                    env.render(idx=episode_id)
        finally:
            env.env.close_viewer()
            dataset.finalize()
            self.logger.info("dataset finalized at %s", dataset.root)

        return Path(dataset.root)
