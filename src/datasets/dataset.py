"""LeRobot dataset wrappers used for training and evaluation.

This module defines `VlaDataset`, which merges multiple LeRobot sub-datasets and
creates a matching evaluation dataset with optional per-sample transforms.
"""

from __future__ import annotations

from bisect import bisect_right
import dataclasses
import importlib
import logging
import math
import os
from typing import Any, Callable

import numpy as np
from torch.utils.data import ConcatDataset, Dataset

from src.datasets.delta_timestamps_transforms import get_delta_timestamps_trans


module_logger = logging.getLogger(__name__)

LEROBOT_DATASET_MODULES = {
    "v16": "lerobot.common.datasets.lerobot_dataset_v16",
    "v20": "lerobot.common.datasets.lerobot_dataset",
}


def _resolve_lerobot_dataset(version: str):
    module = LEROBOT_DATASET_MODULES.get(version)
    if module is None:
        raise ValueError(f"Invalid dataset version: {version}")
    return importlib.import_module(module)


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
    # Map from delta_timestamps key to transform function name
    # e.g., {"actions": "random_perturbation", "state": "identity"}
    delta_timestamps_trans: dict[str, str] = dataclasses.field(default_factory=dict)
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
    def __init__(self, dataset, dataset_name: str, per_sample_transform: Callable | None = None):
        self.dataset = dataset
        self.dataset_name = dataset_name
        self.per_sample_transform = per_sample_transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        data_dict = self.dataset[index]
        data_dict["dataset_name"] = self.dataset_name

        # Apply per_sample_transform if provided
        if self.per_sample_transform is not None:
            data_dict = self.per_sample_transform(data_dict)

        return data_dict


class VlaDataset(Dataset):
    """
    Default Dataset for cross-embodied datasets.
    """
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
        if robot_datasets is not None:
            self.data_config = [DataConfig(**robot_dataset) for robot_dataset in robot_datasets]
            self.train_datasets, self.eval_datasets, self.dataset_names, self.dataset_skip_frames = self.load_lerobot_dataset()
            self._build_sample_index()
            self.num_frames = self._dataset_cumulative_lengths[-1] if self._dataset_cumulative_lengths else 0
            self.num_episodes = self._get_num_episodes()
        else:
            self._dataset_cumulative_lengths = []
            self.num_frames = 0
            self.num_episodes = 0

    def load_lerobot_dataset(self):
        train_datasets = []
        dataset_names = []
        eval_datasets = []
        dataset_skip_frames = []

        # Set random seed for reproducible train/eval splits
        if self.seed is not None:
            rng = np.random.RandomState(self.seed)
            module_logger.info("Using seed %s for dataset train/eval split", self.seed)
        else:
            rng = np.random
            module_logger.warning("No seed provided for dataset split - results will not be reproducible")

        for data_config in self.data_config:
            assert len(data_config.repo_id_list) > 0, "Repo ID is not set. Cannot create dataset."
            train_episodes_dict = {}
            eval_repo_id_list = []
            eval_episodes_dict = {}

            dataset_names.append(data_config.dataset_name)
            # 0. check dataset version
            lerobot_dataset = _resolve_lerobot_dataset(data_config.lerobot_version)

            # Extract repo_id_list and train_ratios from nested format
            repo_id_list = []
            train_ratios = []
            for item in data_config.repo_id_list:
                if isinstance(item, list):
                    repo_id_list.append(item[0])
                    train_ratios.append(item[1])
                else:
                    repo_id_list.append(item)
                    train_ratios.append(1.0)

            # 1. load dataset metadata to split train and eval episodes
            for idx, folder in enumerate(repo_id_list):
                sub_dataset_root = os.path.join(data_config.dataset_root, folder)
                module_logger.info("[data set %s]: root path %s", idx, sub_dataset_root)

                dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(
                    "lerobot_dataset",
                    root=sub_dataset_root,
                    local_files_only=data_config.local_files_only
                )

                epi_num = dataset_meta.total_episodes
                module_logger.info("[data set %s]: total episode num: %s", idx, epi_num)

                # train val split
                train_count = int(epi_num * train_ratios[idx])
                train_choice = np.sort(rng.choice(epi_num, train_count, replace=False)).tolist()
                eval_choice = np.setdiff1d(np.arange(epi_num), train_choice).tolist()
                train_episodes_dict[folder] = train_choice
                if len(eval_choice) > 0:
                    eval_repo_id_list.append(folder)
                    eval_episodes_dict[folder] = eval_choice
                    module_logger.info(
                        "[data set %s]: train episodes: %s, eval episodes: %s",
                        idx,
                        len(train_choice),
                        len(eval_choice),
                    )
                    module_logger.info("[data set %s]: eval episode ids: %s", idx, eval_choice)

            # 2. create multi lerobot dataset
            delta_timestamps = {}
            for key, config in data_config.delta_timestamps.items():
                if isinstance(config, dict):
                    # Format 1: {"stride": s, "length": n} -> [0, s, 2*s, ..., (n-1)*s]
                    stride = config.get("stride")
                    length = config.get("length")
                    if stride is None or length is None:
                        raise ValueError(f"Dict format for delta_timestamps key '{key}' must contain 'stride' and 'length' keys")
                    delta_timestamps[key] = [t * stride / dataset_meta.fps for t in range(length)]
                elif isinstance(config, list):
                    # Format 2: direct list of indices [i1, i2, ...] -> use as-is scaled by fps
                    delta_timestamps[key] = [idx / dataset_meta.fps for idx in config]
                else:
                    raise ValueError(f"Unsupported delta_timestamps format for key '{key}': {type(config)}. Expected dict or list.")

            # Build delta_timestamps_trans from config
            delta_timestamps_trans = None
            if data_config.delta_timestamps_trans:
                delta_timestamps_trans = {
                    key: get_delta_timestamps_trans(func_name)
                    for key, func_name in data_config.delta_timestamps_trans.items()
                }

            module_logger.info(
                "Creating MultiLeRobotDataset for %s with %s sub-datasets...",
                data_config.dataset_name,
                len(repo_id_list),
            )
            dataset = lerobot_dataset.MultiLeRobotDataset(
                repo_id_list,
                delta_timestamps=delta_timestamps,
                delta_timestamps_trans=delta_timestamps_trans,
                local_files_only=data_config.local_files_only,
                root=data_config.dataset_root,
                episodes=train_episodes_dict,
                tolerances_s={repo_id: 200.0 for repo_id in repo_id_list},
                use_coarse_task=data_config.use_coarse_task,
                load_images=self.load_images,
                camera_keys_filter=self.camera_keys_filter,
                video_resolution=self.video_resolution,
            )
            module_logger.info("Finished creating MultiLeRobotDataset for %s", data_config.dataset_name)

            module_logger.info(
                "%s lerobot dataset total frames num: %s",
                data_config.dataset_name,
                dataset.num_frames,
            )
            train_datasets.append(dataset)

            if len(eval_repo_id_list) > 0:
                eval_dataset = lerobot_dataset.MultiLeRobotDataset(
                    eval_repo_id_list,
                    delta_timestamps=delta_timestamps,
                    delta_timestamps_trans=delta_timestamps_trans,
                    local_files_only=data_config.local_files_only,
                    root=data_config.dataset_root,
                    episodes=eval_episodes_dict,
                    tolerances_s={repo_id: 200.0 for repo_id in eval_repo_id_list},
                    use_coarse_task=data_config.use_coarse_task,
                    load_images=self.load_images,
                    camera_keys_filter=self.camera_keys_filter,
                    video_resolution=self.video_resolution,
                )
                # Wrap eval dataset to apply same processing as training data
                eval_transform = self.per_sample_transform_eval or self.per_sample_transform
                wrapped_eval = EvalDatasetWrapper(eval_dataset, data_config.dataset_name, eval_transform)
                eval_datasets.append(wrapped_eval)

            dataset_skip_frames.append(data_config.skip_frames + 1)

        eval_datasets = ConcatDataset(eval_datasets) if len(eval_datasets) > 0 else None
        return train_datasets, eval_datasets, dataset_names, dataset_skip_frames

    def _build_sample_index(self) -> None:
        cumulative_lengths: list[int] = []
        total_length = 0
        for idx, dataset in enumerate(self.train_datasets):
            skip = self.dataset_skip_frames[idx]
            dataset_length = len(dataset)
            total_length += math.ceil(dataset_length / skip) if dataset_length > 0 else 0
            cumulative_lengths.append(total_length)
        self._dataset_cumulative_lengths = cumulative_lengths

    def _get_num_episodes(self):
        return sum(dataset.num_episodes for dataset in self.train_datasets)

    def __len__(self):
        return self.num_frames

    def __getitem__(self, index):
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
