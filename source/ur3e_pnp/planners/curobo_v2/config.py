from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...config_io import load_yaml
from ...paths import REPO_ROOT, resolve_repo_path


DEFAULT_PLANNING_CONFIG = REPO_ROOT / "configs/curobo_cfg/ur3e_ag95_motiongen.yaml"


@dataclass(frozen=True)
class CuroboPaths:
    robot_yml: Path
    robot_urdf: Path
    robot_asset_root: Path
    scene_yml: Path | None
    trajopt_yml: Path


@dataclass(frozen=True)
class PlannerSettings:
    device: str = "cuda:0"
    self_collision_check: bool = True
    position_tolerance: float = 0.01
    orientation_tolerance: float = 0.05
    optimizer_collision_activation_distance: float = 0.03
    max_goalset: int = 1
    num_ik_seeds: int = 64
    num_trajopt_seeds: int = 16
    max_attempts: int = 5
    use_cuda_graph: bool = True
    use_graph_planner: bool = True
    warmup_iterations: int = 5


@dataclass(frozen=True)
class UR3ECuroboConfig:
    paths: CuroboPaths
    planner: PlannerSettings
    robot_base_pos: tuple[float, float, float]


def _required_path(data: dict[str, Any], key: str) -> Path:
    if key not in data:
        raise ValueError(f"curobo paths missing required key: {key}")
    resolved = resolve_repo_path(data[key])
    if resolved is None:
        raise ValueError(f"curobo path cannot be None: {key}")
    return resolved


def _optional_path(data: dict[str, Any], key: str) -> Path | None:
    value = data.get(key)
    if value is None:
        return None
    return resolve_repo_path(value)


def load_planning_config(path: str | Path | None = None) -> UR3ECuroboConfig:
    raw = load_yaml(path or DEFAULT_PLANNING_CONFIG)
    paths = dict(raw.get("paths", {}) or {})
    planner = dict(raw.get("planner", {}) or {})
    robot_base_pos = tuple(float(v) for v in raw.get("robot_base_pos", [1.0, 0.6, 0.745]))
    if len(robot_base_pos) != 3:
        raise ValueError("robot_base_pos must contain 3 values.")

    return UR3ECuroboConfig(
        paths=CuroboPaths(
            robot_yml=_required_path(paths, "robot_yml"),
            robot_urdf=_required_path(paths, "robot_urdf"),
            robot_asset_root=_required_path(paths, "robot_asset_root"),
            scene_yml=_optional_path(paths, "scene_yml"),
            trajopt_yml=_required_path(paths, "trajopt_yml"),
        ),
        planner=PlannerSettings(
            device=str(planner.get("device", "cuda:0")),
            self_collision_check=bool(planner.get("self_collision_check", True)),
            position_tolerance=float(planner.get("position_tolerance", 0.01)),
            orientation_tolerance=float(planner.get("orientation_tolerance", 0.05)),
            optimizer_collision_activation_distance=float(
                planner.get("optimizer_collision_activation_distance", 0.03)
            ),
            max_goalset=int(planner.get("max_goalset", 1)),
            num_ik_seeds=int(planner.get("num_ik_seeds", 64)),
            num_trajopt_seeds=int(planner.get("num_trajopt_seeds", 16)),
            max_attempts=int(planner.get("max_attempts", 5)),
            use_cuda_graph=bool(planner.get("use_cuda_graph", True)),
            use_graph_planner=bool(planner.get("use_graph_planner", True)),
            warmup_iterations=int(planner.get("warmup_iterations", 5)),
        ),
        robot_base_pos=robot_base_pos,
    )


def load_robot_config(config: UR3ECuroboConfig) -> dict[str, Any]:
    robot_config = load_yaml(config.paths.robot_yml)
    robot_cfg = robot_config["robot_cfg"] if "robot_cfg" in robot_config else robot_config
    kinematics = robot_cfg["kinematics"] if "kinematics" in robot_cfg else robot_cfg
    kinematics["urdf_path"] = str(config.paths.robot_urdf.resolve())
    kinematics["asset_root_path"] = str(config.paths.robot_asset_root.resolve())
    return robot_config


def load_trajopt_config(config: UR3ECuroboConfig) -> dict[str, Any]:
    return load_yaml(config.paths.trajopt_yml)
