from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..paths import resolve_repo_path


LANGUAGE_CONDITIONED_POLICY_TYPES = {"smolvla", "pi0", "pi05"}
LOCAL_POLICY_PATH_PREFIXES = ("./", "../", "outputs/", "Weights/")


def _resolve_dataset_metadata_path(
    dataset_root: str | Path,
    dataset_repo_id: str | None,
) -> tuple[Path, str]:
    root = resolve_repo_path(dataset_root)
    if root is None:
        raise ValueError("dataset_root cannot be None.")

    if (root / "meta" / "info.json").exists():
        return root, dataset_repo_id or root.name

    if dataset_repo_id:
        candidate = root / dataset_repo_id
        if (candidate / "meta" / "info.json").exists():
            return candidate, dataset_repo_id

    hint = (
        " Set policy.dataset_repo_id when policy.dataset_root points to the parent "
        "directory that contains the dataset."
        if dataset_repo_id is None
        else ""
    )
    raise FileNotFoundError(f"LeRobot dataset metadata not found under {root}.{hint}")


def _resolve_policy_path(policy_path: str | Path) -> str:
    raw_path = str(policy_path)
    path = Path(raw_path)
    if path.is_absolute():
        if not path.exists():
            raise FileNotFoundError(f"Policy checkpoint not found: {path}")
        return str(path)

    repo_path = resolve_repo_path(path)
    if repo_path is not None and repo_path.exists():
        return str(repo_path)

    if raw_path.startswith(LOCAL_POLICY_PATH_PREFIXES):
        raise FileNotFoundError(f"Policy checkpoint not found: {repo_path}")

    return raw_path


class LeRobotPolicyAdapter:
    """Inference adapter for LeRobot 0.4.x policies."""

    def __init__(
        self,
        *,
        policy_path: str | Path,
        dataset_root: str | Path,
        task: str,
        device: str = "cuda",
        dataset_repo_id: str | None = None,
    ) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        from lerobot.policies.factory import make_policy, make_pre_post_processors

        self.device = torch.device(device)
        self.task = task
        self.policy_path = _resolve_policy_path(policy_path)
        dataset_root_path, repo_id = _resolve_dataset_metadata_path(dataset_root, dataset_repo_id)
        self.dataset_root = str(dataset_root_path)
        self.dataset_repo_id = repo_id

        self.metadata = LeRobotDatasetMetadata(repo_id=self.dataset_repo_id, root=self.dataset_root)
        self.policy_cfg = PreTrainedConfig.from_pretrained(self.policy_path, cli_overrides={})
        self.policy_cfg.pretrained_path = Path(self.policy_path)
        self.policy_type = str(getattr(self.policy_cfg, "type", "")).lower()
        self.uses_language = self.policy_type in LANGUAGE_CONDITIONED_POLICY_TYPES
        self.input_features = (
            set(self.policy_cfg.input_features.keys())
            if getattr(self.policy_cfg, "input_features", None)
            else None
        )
        self._filter_metadata()

        self.policy = make_policy(self.policy_cfg, ds_meta=self.metadata)
        self.policy.eval()
        self.policy.to(self.device)
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.policy_cfg,
            pretrained_path=self.policy_path,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        self.action_dim = self._infer_action_dim()

    def _filter_metadata(self) -> None:
        if not self.input_features:
            return
        system_features = {
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
            "next.done",
        }
        extra_features = set(self.metadata.features) - self.input_features - system_features
        for key in list(extra_features):
            if key.startswith("observation."):
                del self.metadata.features[key]

    def _infer_action_dim(self) -> int:
        action = self.metadata.features.get("action")
        if action is not None and action.get("shape"):
            return int(action["shape"][0])
        state = self.metadata.features.get("observation.state")
        if state is not None and state.get("shape"):
            return int(state["shape"][0])
        return 7

    def reset(self) -> None:
        self.policy.reset()

    def select_action(self, observation: dict[str, Any]) -> np.ndarray:
        if self.input_features:
            observation = {
                key: value
                for key, value in observation.items()
                if not key.startswith("observation.") or key in self.input_features
            }
        batch = self._process_observation(observation)
        with torch.inference_mode():
            action = self.policy.select_action(batch)
        if self.postprocessor is not None:
            action = self.postprocessor(action)
        return action.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def _process_observation(self, observation: dict[str, Any]) -> dict[str, torch.Tensor]:
        if self.preprocessor is None:
            return self._manual_batch(observation)

        from lerobot.processor.core import TransitionKey

        current_task = str(observation.get("task", self.task))
        obs_for_preproc = {}
        for key, value in observation.items():
            if not key.startswith("observation."):
                continue
            obs_for_preproc[key] = self._to_batched_tensor(value)
        transition = {
            TransitionKey.OBSERVATION: obs_for_preproc,
            TransitionKey.ACTION: torch.zeros(
                1,
                self.action_dim,
                dtype=torch.float32,
                device=self.device,
            ),
            TransitionKey.COMPLEMENTARY_DATA: {"task": current_task} if self.uses_language else {},
        }
        transformed = self.preprocessor._forward(transition)
        return self.preprocessor.to_output(transformed)

    def _manual_batch(self, observation: dict[str, Any]) -> dict[str, torch.Tensor]:
        batch = {}
        for key, value in observation.items():
            if key == "task" and self.uses_language:
                batch[key] = [str(value)]
            elif key.startswith("observation."):
                batch[key] = self._to_batched_tensor(value)
        return batch

    def _to_batched_tensor(self, value: Any) -> torch.Tensor:
        tensor = torch.as_tensor(value, dtype=torch.float32, device=self.device)
        if tensor.ndim == 3 and tensor.shape[-1] == 3:
            tensor = tensor.permute(2, 0, 1) / 255.0
        return tensor.unsqueeze(0)
