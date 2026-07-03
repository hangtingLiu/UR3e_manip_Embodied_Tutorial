from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


UR3E_ACTION_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
    "gripper",
]

IMAGE_KEYS = (
    "observation.images.agentview",
    "observation.images.egocentric",
    "observation.images.sideview",
)
OBJECT_POSITION_NAMES = [
    "apple_x",
    "apple_y",
    "apple_z",
    "banana_x",
    "banana_y",
    "banana_z",
    "plate_x",
    "plate_y",
    "plate_z",
]
OBJECT_ROTATION_NAMES = [
    f"{object_name}_r{row}{col}"
    for object_name in ("apple", "banana", "plate")
    for row in range(3)
    for col in range(3)
]


def resize_image(img_array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(img_array)
    image = image.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(image)


def create_lerobot_features(
    image_size: tuple[int, int] = (640, 480),
    *,
    action_dim: int = 7,
    action_names: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    width, height = image_size
    names = action_names or UR3E_ACTION_NAMES[:action_dim]
    if len(names) != action_dim:
        names = [f"action_{idx}" for idx in range(action_dim)]

    features: dict[str, dict[str, Any]] = {
        "observation.state": {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": names,
        },
        "action": {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": names,
        },
        "observation.object_position": {
            "dtype": "float32",
            "shape": (9,),
            "names": OBJECT_POSITION_NAMES,
        },
        "observation.object_rotation": {
            "dtype": "float32",
            "shape": (27,),
            "names": OBJECT_ROTATION_NAMES,
        },
    }
    for key in IMAGE_KEYS:
        features[key] = {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channel"],
        }
    return features


def observation_frame_from_env(
    env: Any,
    action: np.ndarray,
    *,
    image_size: tuple[int, int] = (640, 480),
) -> dict[str, Any]:
    agent_image, wrist_image, side_image = env.grab_image()
    object_position, object_rotation = env.get_obj_scene_state()
    return {
        "observation.images.agentview": resize_image(agent_image, image_size),
        "observation.images.egocentric": resize_image(wrist_image, image_size),
        "observation.images.sideview": resize_image(side_image, image_size),
        "observation.state": env.get_joint_state().astype(np.float32),
        "observation.object_position": object_position.astype(np.float32),
        "observation.object_rotation": object_rotation.astype(np.float32),
        "action": np.asarray(action, dtype=np.float32),
        "task": env.instruction,
    }
