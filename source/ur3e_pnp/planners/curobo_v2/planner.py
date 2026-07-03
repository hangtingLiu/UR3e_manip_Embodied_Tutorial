from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import (
    UR3ECuroboConfig,
    load_planning_config,
    load_robot_config,
    load_trajopt_config,
)
from ...config_io import load_yaml


UR3E_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


def _trajectory_positions(trajectory: object) -> torch.Tensor:
    position = trajectory.position if hasattr(trajectory, "position") else trajectory
    if position.ndim == 4:
        position = position[0, 0]
    elif position.ndim == 3:
        position = position[0]
    if position.ndim != 2:
        raise ValueError(f"Expected trajectory positions [T, D], got {tuple(position.shape)}")
    return position


class UR3ECuroboPlanner:
    """Small UR3e wrapper around cuRobo V2 MotionPlanner."""

    def __init__(self, config: UR3ECuroboConfig, planner: Any) -> None:
        self.config = config
        self.planner = planner
        self.device = torch.device(config.planner.device)
        self.robot_base_pos = np.asarray(config.robot_base_pos, dtype=np.float32)

    @classmethod
    def from_config(cls, config_path: str | Path | None = None) -> "UR3ECuroboPlanner":
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import DeviceCfg

        config = load_planning_config(config_path)
        planner_settings = config.planner
        scene_model = load_yaml(config.paths.scene_yml) if config.paths.scene_yml else None
        planner_cfg = MotionPlannerCfg.create(
            robot=load_robot_config(config),
            scene_model=scene_model,
            device_cfg=DeviceCfg(device=planner_settings.device, dtype=torch.float32),
            num_ik_seeds=planner_settings.num_ik_seeds,
            num_trajopt_seeds=planner_settings.num_trajopt_seeds,
            use_cuda_graph=planner_settings.use_cuda_graph,
            self_collision_check=planner_settings.self_collision_check,
            position_tolerance=planner_settings.position_tolerance,
            orientation_tolerance=planner_settings.orientation_tolerance,
            optimizer_collision_activation_distance=(
                planner_settings.optimizer_collision_activation_distance
            ),
            trajopt_optimizer_configs=[load_trajopt_config(config)],
            max_goalset=planner_settings.max_goalset,
        )
        if not planner_settings.use_graph_planner:
            planner_cfg.graph_planner_config = None
        planner = MotionPlanner(planner_cfg)
        if planner_settings.warmup_iterations > 0:
            planner.warmup(
                enable_graph=planner_settings.use_cuda_graph,
                num_warmup_iterations=planner_settings.warmup_iterations,
            )
        return cls(config, planner)

    def world_to_robot(self, pos_world: np.ndarray | list[float]) -> np.ndarray:
        return np.asarray(pos_world, dtype=np.float32) - self.robot_base_pos

    def make_joint_state(self, q: np.ndarray | torch.Tensor):
        from curobo.types import JointState

        if not isinstance(q, torch.Tensor):
            q = torch.as_tensor(q, device=self.device, dtype=torch.float32)
        q = q.to(device=self.device, dtype=torch.float32)
        if q.ndim == 1:
            q = q.unsqueeze(0)
        return JointState.from_position(q, joint_names=list(UR3E_JOINT_NAMES))

    def plan_pose(
        self,
        q_current: np.ndarray | torch.Tensor,
        target_position_robot: np.ndarray | list[float],
        target_quaternion_wxyz: np.ndarray | torch.Tensor | list[float],
        *,
        tool_frame: str = "tool0",
        max_attempts: int | None = None,
    ) -> np.ndarray | None:
        from curobo.types import GoalToolPose, Pose

        target_position = torch.as_tensor(
            target_position_robot,
            device=self.device,
            dtype=torch.float32,
        ).reshape(1, 3)
        target_quaternion = torch.as_tensor(
            target_quaternion_wxyz,
            device=self.device,
            dtype=torch.float32,
        ).reshape(1, 4)
        goal_pose = GoalToolPose.from_poses(
            {
                tool_frame: Pose(
                    position=target_position,
                    quaternion=target_quaternion,
                    normalize_rotation=True,
                    name=tool_frame,
                )
            },
            ordered_tool_frames=[tool_frame],
            num_goalset=1,
        )
        result = self.planner.plan_pose(
            goal_pose,
            self.make_joint_state(q_current),
            use_implicit_goal=True,
            max_attempts=max_attempts or self.config.planner.max_attempts,
        )
        if result is None or result.success is None or not bool(result.success.any().item()):
            return None
        trajectory = result.get_interpolated_plan()
        return _trajectory_positions(trajectory).detach().cpu().numpy()

    def plan_cspace(
        self,
        q_current: np.ndarray | torch.Tensor,
        q_goal: np.ndarray | torch.Tensor,
        *,
        max_attempts: int | None = None,
    ) -> np.ndarray | None:
        result = self.planner.plan_cspace(
            self.make_joint_state(q_goal),
            self.make_joint_state(q_current),
            max_attempts=max_attempts or self.config.planner.max_attempts,
        )
        if result is None or result.success is None or not bool(result.success.any().item()):
            return None
        trajectory = result.get_interpolated_plan()
        return _trajectory_positions(trajectory).detach().cpu().numpy()

    def collision_spheres(self, q: np.ndarray | torch.Tensor) -> np.ndarray:
        state = self.planner.compute_kinematics(self.make_joint_state(q))
        spheres = state.get_link_spheres()
        if spheres is None:
            return np.zeros((0, 4), dtype=np.float32)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        spheres = spheres.detach().cpu().numpy().copy()
        while spheres.ndim > 2:
            spheres = spheres[0]
        return spheres.astype(np.float32)
