from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .lerobot_schema import create_lerobot_features
from ..paths import resolve_repo_path


@dataclass(frozen=True)
class DatasetSettings:
    repo_id: str
    root: Path
    fps: int = 30
    image_size: tuple[int, int] = (640, 480)
    robot_type: str = "ur3e_sim"
    overwrite: bool = False


def dataset_settings_from_config(config: dict[str, Any]) -> DatasetSettings:
    data_cfg = dict(config.get("dataset", {}) or {})
    root = resolve_repo_path(data_cfg.get("root", "Datasets/collect_data"))
    if root is None:
        raise ValueError("dataset.root cannot be None.")
    image_size = tuple(data_cfg.get("image_size", [640, 480]))
    return DatasetSettings(
        repo_id=str(data_cfg.get("repo_id", "ur3e_pnp")),
        root=root,
        fps=int(data_cfg.get("fps", 30)),
        image_size=(int(image_size[0]), int(image_size[1])),
        robot_type=str(data_cfg.get("robot_type", "ur3e_sim")),
        overwrite=bool(data_cfg.get("overwrite", False)),
    )


def _confirm_delete_existing_dataset(dataset_path: Path) -> bool:
    print(f"Dataset already exists: {dataset_path}")
    while True:
        try:
            answer = input("Delete the existing dataset and collect a new one? [y/N]: ")
        except EOFError:
            print()
            return False
        answer = answer.strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("", "n", "no"):
            return False
        print("Please answer 'y' or 'n'.")


def prepare_lerobot_dataset_path(settings: DatasetSettings) -> Path:
    dataset_path = settings.root / settings.repo_id
    if dataset_path.exists() and settings.overwrite:
        print(f"Overwriting existing dataset: {dataset_path}")
        shutil.rmtree(dataset_path)
    elif dataset_path.exists():
        if _confirm_delete_existing_dataset(dataset_path):
            shutil.rmtree(dataset_path)
            print("Existing dataset deleted. Starting a new collection.")
        else:
            print("Collection canceled. Existing dataset was left unchanged.")
            raise SystemExit(0)
    return dataset_path


def create_lerobot_dataset(settings: DatasetSettings, *, prepare: bool = True):
    dataset_path = (
        prepare_lerobot_dataset_path(settings)
        if prepare
        else settings.root / settings.repo_id
    )

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset.create(
        repo_id=settings.repo_id,
        fps=settings.fps,
        root=dataset_path,
        features=create_lerobot_features(settings.image_size),
        use_videos=True,
        robot_type=settings.robot_type,
    )
