"""LeRobot dataset wrappers used for training and evaluation.

This module defines `VlaDataset`, which merges multiple LeRobot sub-datasets and
creates a matching evaluation dataset with optional per-sample transforms.
"""

from __future__ import annotations

import dataclasses
import importlib
import logging
import math
import os
from bisect import bisect_right
from types import ModuleType
from typing import Any, Callable

import numpy as np
from torch.utils.data import ConcatDataset, Dataset

from src.datasets.delta_timestamps_transforms import get_delta_timestamps_trans


module_logger = logging.getLogger(__name__)

LEROBOT_DATASET_MODULES = {
    "v16": "lerobot.common.datasets.lerobot_dataset_v16",
    "v20": "lerobot.common.datasets.lerobot_dataset",
}


def _resolve_lerobot_dataset(version: str) -> ModuleType:
    """Resolve and import the LeRobot dataset module for a given version."""
    module = LEROBOT_DATASET_MODULES.get(version)
    if module is None:
        raise ValueError(f"Invalid dataset version: {version}")
    return importlib.import_module(module)


def _parse_repo_id_list(repo_id_list: list) -> tuple[list[str], list[float]]:
    """
    Parse repo_id_list to extract repo IDs and train ratios.

    Supports two formats:
    - Simple string: "repo_id" -> train_ratio defaults to 1.0
    - Nested list: ["repo_id", 0.9] -> train_ratio is 0.9
    """
    repo_ids = []
    train_ratios = []
    for item in repo_id_list:
        if isinstance(item, list):
            repo_ids.append(item[0])
            train_ratios.append(item[1])
        else:
            repo_ids.append(item)
            train_ratios.append(1.0)
    return repo_ids, train_ratios


def _build_delta_timestamps(
    delta_timestamps_config: dict[str, dict | list],
    fps: float,
) -> dict[str, list[float]]:
    """
    Convert delta_timestamps config to actual timestamp lists.

    Supports two formats:
    - Dict format: {"stride": s, "length": n} -> [0, s/fps, 2*s/fps, ..., (n-1)*s/fps]
    - List format: [i1, i2, ...] -> [i1/fps, i2/fps, ...]
    """
    delta_timestamps = {}
    for key, config in delta_timestamps_config.items():
        if isinstance(config, dict):
            stride = config.get("stride")
            length = config.get("length")
            if stride is None or length is None:
                raise ValueError(
                    f"Dict format for delta_timestamps key '{key}' must contain 'stride' and 'length' keys"
                )
            delta_timestamps[key] = [t * stride / fps for t in range(length)]
        elif isinstance(config, list):
            delta_timestamps[key] = [idx / fps for idx in config]
        else:
            raise ValueError(
                f"Unsupported delta_timestamps format for key '{key}': {type(config)}. Expected dict or list."
            )
    return delta_timestamps


def _build_delta_timestamps_trans(
    config: dict[str, list[str]],
) -> list[tuple[Callable, list[str]]] | None:
    """
    Build delta_timestamps_trans from config.

    Returns a list of (transform_func, keys) tuples where each tuple maps
    a transform function to the keys that share the same transform.
    """
    if not config:
        return None
    return [
        (get_delta_timestamps_trans(func_name), keys)
        for func_name, keys in config.items()
    ]


@dataclasses.dataclass(frozen=True)
class DataConfig:
    dataset_name: str = dataclasses.field(default="astribot")
    lerobot_version: str = dataclasses.field(default="v20")
    # List of dataset subfolders to be loaded and merged
    repo_id_list: list[str] = dataclasses.field(default_factory=list)
    # custom dataset_root like /share_space/data
    dataset_root: str = dataclasses.field(default_factory=str)
    # If true, disable remote syncing and only use local files
    local_files_only: bool = True
    # Delta_timestamps configuration, Supports two formats:
    # 1. Dict {"stride": s, "length": n}: e.g., {"stride": 2, "length": 10} -> [0, 2, 4, ..., 18]
    # 2. List [i1, i2, ...]: e.g., [0, 1, 3, 7, 15, 31] -> directly use these indices
    delta_timestamps: dict[str, dict | list] = dataclasses.field(default_factory=dict)
    # Map from transform function name to list of keys that share the same transform
    # Keys in the same group share the same function call result (e.g., same random state)
    # e.g., {"random_power_scale": ["images_dict.head.rgb", "reward"]}
    delta_timestamps_trans: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    # Optional skip frames to reduce redundancy
    skip_frames: int = dataclasses.field(default=0)
    # Whether to use coarse task representation
    use_coarse_task: bool = dataclasses.field(default=False)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class EvalDatasetWrapper(Dataset):
    """
    Wrapper for eval dataset that applies per-sample transforms and adds dataset_name,
    similar to VlaDataset's __getitem__ for training data.
    """

    def __init__(
        self,
        dataset: Dataset,
        dataset_name: str,
        per_sample_transform: Callable | None = None,
    ):
        self.dataset = dataset
        self.dataset_name = dataset_name
        self.per_sample_transform = per_sample_transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        data_dict = self.dataset[index]
        data_dict["dataset_name"] = self.dataset_name
        if self.per_sample_transform is not None:
            data_dict = self.per_sample_transform(data_dict)
        return data_dict


class VlaDataset(Dataset):
    """Default Dataset for cross-embodied datasets."""

    def __init__(
        self,
        robot_datasets: list[dict[str, Any]] | None = None,
        load_images: bool = True,
        seed: int | None = None,
        per_sample_transform: Callable | None = None,
        per_sample_transform_eval: Callable | None = None,
        camera_keys_filter: list[str] | None = None,
        video_resolution: list[int] | None = None,
    ):
        self.load_images = load_images
        self.seed = seed
        self.per_sample_transform = per_sample_transform
        self.per_sample_transform_eval = per_sample_transform_eval
        self.camera_keys_filter = camera_keys_filter
        self.video_resolution = video_resolution

        if robot_datasets is None:
            self._dataset_cumulative_lengths = []
            self.num_frames = 0
            self.num_episodes = 0
            return

        self.data_config = [DataConfig(**robot_dataset) for robot_dataset in robot_datasets]
        self.train_datasets, self.eval_datasets, self.dataset_names, self.dataset_skip_frames = (
            self._load_lerobot_datasets()
        )
        self._build_sample_index()
        self.num_frames = self._dataset_cumulative_lengths[-1] if self._dataset_cumulative_lengths else 0
        self.num_episodes = sum(ds.num_episodes for ds in self.train_datasets)

    def _get_rng(self) -> np.random.RandomState:
        """Get random state for train/eval split."""
        if self.seed is not None:
            module_logger.info("Using seed %s for dataset train/eval split", self.seed)
            return np.random.RandomState(self.seed)
        module_logger.warning("No seed provided for dataset split - results will not be reproducible")
        return np.random

    def _split_episodes(
        self,
        lerobot_dataset: ModuleType,
        data_config: DataConfig,
        repo_ids: list[str],
        train_ratios: list[float],
        rng: np.random.RandomState,
    ) -> tuple[dict[str, list[int]], list[str], dict[str, list[int]], float]:
        """
        Split episodes into train and eval sets for each repo.

        Returns train_episodes_dict, eval_repo_ids, eval_episodes_dict, and fps.
        """
        train_episodes_dict = {}
        eval_repo_ids = []
        eval_episodes_dict = {}
        fps = None

        for idx, folder in enumerate(repo_ids):
            sub_dataset_root = os.path.join(data_config.dataset_root, folder)
            module_logger.info("[dataset %s]: root path %s", idx, sub_dataset_root)

            dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(
                "lerobot_dataset",
                root=sub_dataset_root,
                local_files_only=data_config.local_files_only,
            )
            fps = dataset_meta.fps

            total_episodes = dataset_meta.total_episodes
            module_logger.info("[dataset %s]: total episode num: %s", idx, total_episodes)

            # Train/eval split
            train_count = int(total_episodes * train_ratios[idx])
            all_episodes = np.arange(total_episodes)
            train_episodes = np.sort(rng.choice(total_episodes, train_count, replace=False)).tolist()
            eval_episodes = np.setdiff1d(all_episodes, train_episodes).tolist()

            train_episodes_dict[folder] = train_episodes
            if eval_episodes:
                eval_repo_ids.append(folder)
                eval_episodes_dict[folder] = eval_episodes
                module_logger.info(
                    "[dataset %s]: train episodes: %s, eval episodes: %s",
                    idx,
                    len(train_episodes),
                    len(eval_episodes),
                )
                module_logger.info("[dataset %s]: eval episode ids: %s", idx, eval_episodes)

        return train_episodes_dict, eval_repo_ids, eval_episodes_dict, fps

    def _create_multi_lerobot_dataset(
        self,
        lerobot_dataset: ModuleType,
        repo_ids: list[str],
        data_config: DataConfig,
        episodes_dict: dict[str, list[int]],
        delta_timestamps: dict[str, list[float]],
        delta_timestamps_trans: list[tuple[Callable, list[str]]] | None,
    ):
        """Create a MultiLeRobotDataset with the given configuration."""
        return lerobot_dataset.MultiLeRobotDataset(
            repo_ids,
            delta_timestamps=delta_timestamps,
            delta_timestamps_trans=delta_timestamps_trans,
            local_files_only=data_config.local_files_only,
            root=data_config.dataset_root,
            episodes=episodes_dict,
            tolerances_s={repo_id: 1000.0 for repo_id in repo_ids},
            use_coarse_task=data_config.use_coarse_task,
            load_images=self.load_images,
            camera_keys_filter=self.camera_keys_filter,
            video_resolution=self.video_resolution,
        )

    def _load_lerobot_datasets(self) -> tuple[list, Dataset | None, list[str], list[int]]:
        """Load all LeRobot datasets from config and split into train/eval sets."""
        train_datasets = []
        eval_datasets = []
        dataset_names = []
        dataset_skip_frames = []
        rng = self._get_rng()

        for data_config in self.data_config:
            assert data_config.repo_id_list, "Repo ID is not set. Cannot create dataset."

            dataset_names.append(data_config.dataset_name)
            lerobot_dataset = _resolve_lerobot_dataset(data_config.lerobot_version)
            repo_ids, train_ratios = _parse_repo_id_list(data_config.repo_id_list)

            # Split episodes
            train_episodes_dict, eval_repo_ids, eval_episodes_dict, fps = self._split_episodes(
                lerobot_dataset, data_config, repo_ids, train_ratios, rng
            )

            # Build timestamps config
            delta_timestamps = _build_delta_timestamps(data_config.delta_timestamps, fps)
            delta_timestamps_trans = _build_delta_timestamps_trans(data_config.delta_timestamps_trans)

            # Create train dataset
            module_logger.info(
                "Creating MultiLeRobotDataset for %s with %s sub-datasets...",
                data_config.dataset_name,
                len(repo_ids),
            )
            train_dataset = self._create_multi_lerobot_dataset(
                lerobot_dataset, repo_ids, data_config, train_episodes_dict, delta_timestamps, delta_timestamps_trans
            )
            module_logger.info("Finished creating MultiLeRobotDataset for %s", data_config.dataset_name)
            module_logger.info(
                "%s lerobot dataset total frames num: %s",
                data_config.dataset_name,
                train_dataset.num_frames,
            )
            train_datasets.append(train_dataset)

            # Create eval dataset if there are eval episodes
            if eval_repo_ids:
                eval_dataset = self._create_multi_lerobot_dataset(
                    lerobot_dataset, eval_repo_ids, data_config, eval_episodes_dict, delta_timestamps, delta_timestamps_trans
                )
                eval_transform = self.per_sample_transform_eval or self.per_sample_transform
                wrapped_eval = EvalDatasetWrapper(eval_dataset, data_config.dataset_name, eval_transform)
                eval_datasets.append(wrapped_eval)

            dataset_skip_frames.append(data_config.skip_frames + 1)

        combined_eval = ConcatDataset(eval_datasets) if eval_datasets else None
        return train_datasets, combined_eval, dataset_names, dataset_skip_frames

    def _build_sample_index(self) -> None:
        """Build cumulative length index for efficient sample lookup."""
        cumulative_lengths = []
        total_length = 0
        for idx, dataset in enumerate(self.train_datasets):
            skip = self.dataset_skip_frames[idx]
            dataset_length = len(dataset)
            total_length += math.ceil(dataset_length / skip) if dataset_length > 0 else 0
            cumulative_lengths.append(total_length)
        self._dataset_cumulative_lengths = cumulative_lengths

    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, index: int) -> dict:
        dataset_idx = bisect_right(self._dataset_cumulative_lengths, index)
        if dataset_idx >= len(self.train_datasets):
            raise IndexError("Index out of range")

        prev_cum_length = self._dataset_cumulative_lengths[dataset_idx - 1] if dataset_idx > 0 else 0
        local_index = index - prev_cum_length
        data_dict = self.train_datasets[dataset_idx][local_index * self.dataset_skip_frames[dataset_idx]]
        data_dict["dataset_name"] = self.dataset_names[dataset_idx]

        if self.per_sample_transform is not None:
            data_dict = self.per_sample_transform(data_dict)
        return data_dict