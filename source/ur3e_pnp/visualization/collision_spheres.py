from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

warnings.filterwarnings(
    "ignore",
    message=r"A NumPy version .* is required for this version of SciPy.*",
    category=UserWarning,
)

from ..config_io import load_yaml
from ..envs.mujoco.mujoco_parser import MuJoCoParserClass
from ..envs.mujoco.transforms import quat2r
from ..planners.curobo_v2 import UR3E_JOINT_NAMES, UR3ECuroboPlanner
from ..paths import resolve_repo_path


DEFAULT_TRAJECTORY = np.asarray(
    [
        [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
        [0.45, -1.35, 1.25, -1.70, -1.25, 0.35],
        [0.85, -1.10, 0.95, -1.95, -1.05, 0.75],
        [0.35, -1.75, 1.85, -1.35, -1.80, -0.35],
    ],
    dtype=np.float32,
)


def _load_trajectory(vis_cfg: dict[str, Any]) -> tuple[np.ndarray, float]:
    traj_cfg = dict(vis_cfg.get("trajectory", {}) or {})
    waypoints = np.asarray(traj_cfg.get("waypoints", DEFAULT_TRAJECTORY), dtype=np.float32)
    if waypoints.ndim != 2 or waypoints.shape[1] != len(UR3E_JOINT_NAMES):
        raise ValueError("visualization.trajectory.waypoints must have shape [N, 6].")
    if waypoints.shape[0] < 1:
        raise ValueError("visualization.trajectory.waypoints must contain at least one waypoint.")
    period_s = float(traj_cfg.get("period_s", 8.0))
    if period_s <= 0:
        raise ValueError("visualization.trajectory.period_s must be positive.")
    return waypoints, period_s


def _sample_trajectory(waypoints: np.ndarray, period_s: float, elapsed_s: float) -> np.ndarray:
    if waypoints.shape[0] == 1:
        return waypoints[0]
    segment = (elapsed_s % period_s) / period_s * waypoints.shape[0]
    idx = int(np.floor(segment)) % waypoints.shape[0]
    alpha = segment - np.floor(segment)
    alpha = 0.5 - 0.5 * np.cos(np.pi * alpha)
    return (1.0 - alpha) * waypoints[idx] + alpha * waypoints[(idx + 1) % waypoints.shape[0]]


def _load_scene_cuboids(planner: UR3ECuroboPlanner) -> list[dict[str, np.ndarray | str]]:
    scene_path = planner.config.paths.scene_yml
    if scene_path is None:
        return []
    scene = load_yaml(scene_path)
    cuboids: list[dict[str, np.ndarray | str]] = []
    for name, cuboid_cfg in dict(scene.get("cuboid", {}) or {}).items():
        pose = np.asarray(cuboid_cfg["pose"], dtype=np.float64)
        dims = np.asarray(cuboid_cfg["dims"], dtype=np.float64)
        if pose.shape != (7,) or dims.shape != (3,):
            raise ValueError(f"Invalid cuRobo cuboid '{name}': pose must be [7], dims must be [3].")
        cuboids.append(
            {
                "name": str(name),
                "position_world": pose[:3] + planner.robot_base_pos.astype(np.float64),
                "rotation": quat2r(pose[3:7]),
                "dims": dims,
            }
        )
    return cuboids


def _draw_scene_cuboids(
    env: MuJoCoParserClass,
    cuboids: list[dict[str, np.ndarray | str]],
    rgba: list[float],
) -> None:
    for cuboid in cuboids:
        dims = np.asarray(cuboid["dims"], dtype=np.float64)
        env.plot_box(
            p=np.asarray(cuboid["position_world"], dtype=np.float64),
            R=np.asarray(cuboid["rotation"], dtype=np.float64),
            xlen=float(dims[0]),
            ylen=float(dims[1]),
            zlen=float(dims[2]),
            rgba=rgba,
        )


def _draw_robot_collision_spheres(
    env: MuJoCoParserClass,
    planner: UR3ECuroboPlanner,
    q: np.ndarray,
    rgba: list[float],
) -> int:
    spheres = planner.collision_spheres(q)
    for sphere in spheres:
        radius = float(sphere[3])
        center_world = np.asarray(sphere[:3], dtype=np.float64) + planner.robot_base_pos
        if radius <= 0 or not np.isfinite(radius) or not np.all(np.isfinite(center_world)):
            continue
        env.plot_sphere(
            p=center_world.tolist(),
            r=radius,
            rgba=rgba,
        )
    return int(spheres.shape[0])


def run_collision_sphere_viewer(config_path: str | Path) -> None:
    config = load_yaml(config_path)
    env_cfg = dict(config.get("env", {}) or {})
    vis_cfg = dict(config.get("visualization", {}) or {})
    planner_cfg = dict(config.get("planner", {}) or {})

    xml_path = resolve_repo_path(env_cfg.get("xml_path", "Assets/scenes/curobo_collision_view.xml"))
    if xml_path is None:
        raise ValueError("env.xml_path cannot be None.")

    env = MuJoCoParserClass(
        name="cuRobo Collision Viewer",
        rel_xml_path=str(xml_path),
        verbose=False,
    )
    env.init_viewer(
        title="cuRobo Collision Viewer",
        distance=float(vis_cfg.get("camera_distance", 1.35)),
        azimuth=float(vis_cfg.get("camera_azimuth", 180.0)),
        elevation=float(vis_cfg.get("camera_elevation", -30.0)),
        lookat=vis_cfg.get("camera_lookat", [1.25, 0.6, 0.95]),
        transparent=False,
        black_sky=False,
        use_rgb_overlay=False,
    )

    planner = UR3ECuroboPlanner.from_config(
        planner_cfg.get("config", "configs/curobo_cfg/ur3e_ag95_motiongen.yaml")
    )
    scene_cuboids = _load_scene_cuboids(planner)

    fps = int(vis_cfg.get("fps", 30))
    if fps <= 0:
        raise ValueError("visualization.fps must be positive.")
    robot_rgba = [float(value) for value in vis_cfg.get("robot_rgba", [0.1, 0.45, 1.0, 0.35])]
    environment_rgba = [
        float(value) for value in vis_cfg.get("environment_rgba", [1.0, 0.05, 0.02, 0.25])
    ]
    waypoints, period_s = _load_trajectory(vis_cfg)

    q = waypoints[0]
    env.forward(q=q, joint_names=list(UR3E_JOINT_NAMES), increase_tick=False)
    sphere_count = _draw_robot_collision_spheres(env, planner, q, robot_rgba)
    print(
        "OK: collision viewer started; "
        f"robot spheres={sphere_count}, environment cuboids={len(scene_cuboids)}, fps={fps}."
    )
    print("Blue = robot collision spheres; red = cuRobo environment collision bodies. Press Esc or close the window to exit.")

    start_time = time.monotonic()
    frame_period = 1.0 / fps
    next_frame_time = 0.0
    try:
        while env.is_viewer_alive():
            now = time.monotonic()
            if now < next_frame_time:
                time.sleep(min(frame_period, next_frame_time - now))
                continue

            q = _sample_trajectory(waypoints, period_s, now - start_time)
            env.forward(q=q, joint_names=list(UR3E_JOINT_NAMES), increase_tick=False)
            _draw_scene_cuboids(env, scene_cuboids, environment_rgba)
            _draw_robot_collision_spheres(env, planner, q, robot_rgba)
            env.render()
            next_frame_time = now + frame_period
    finally:
        if env.is_viewer_alive():
            env.close_viewer()
        print("OK: collision viewer closed.")
