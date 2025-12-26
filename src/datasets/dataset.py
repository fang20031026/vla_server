import os
import math
import logging
import importlib
import numpy as np
import dataclasses
from typing import Any, List, Dict, Callable
from torch.utils.data import Dataset, ConcatDataset
import lerobot.common.datasets.lerobot_dataset_v16
LEROBOT_DATASET_MODULES = {
    "v16": "lerobot.common.datasets.lerobot_dataset_v16",
    "v20": "lerobot.common.datasets.lerobot_dataset",
}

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

        # Add dataset_name (keep ordering consistent with VlaDataset.__getitem__)
        data_dict = {**data_dict, "dataset_name": self.dataset_name}

        # Apply per_sample_transform if provided
        if self.per_sample_transform is not None:
            data_dict = self.per_sample_transform(data_dict)

        return data_dict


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
    # custom dataset_root like /share_space/data/right_arm_pick_place_lerobot_so3_30hz_250118/lerobot_so3_data_30hz/
    dataset_root: str = dataclasses.field(default_factory=str)
    # If true, disable remote syncing and only use local files
    local_files_only: bool = True
    # Delta_timestamps configuration
    # Supports two formats:
    # 1. Dict {"stride": s, "length": n}: e.g., {"stride": 2, "length": 10} -> [0, 2, 4, ..., 18]
    # 2. List [i1, i2, ...]: e.g., [0, 1, 3, 7, 15, 31] -> directly use these indices
    delta_timestamps: dict[str, dict | list] = dataclasses.field(default_factory=dict)
    # Optional skip frames to reduce redundancy
    skip_frames: int = dataclasses.field(default=0)
    # Whether to use coarse task representation
    use_coarse_task: bool = dataclasses.field(default=False)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

class VlaDataset(Dataset):
    """
    Default Dataset for cross-embodied datasets.
    """
    def __init__(
        self,
        robot_datasets: List[Dict[str, Any]] = None,
        load_images: bool = True,
        seed: int = None,
        per_sample_transform: Callable | None = None,
        per_sample_transform_eval: Callable | None = None,
        camera_keys_filter: List[str] | None = None,
        video_resolution: List[int] | None = None,
    ):
        self.load_images = load_images
        self.seed = seed
        self.per_sample_transform = per_sample_transform
        self.per_sample_transform_eval = per_sample_transform_eval
        self.camera_keys_filter = camera_keys_filter
        self.video_resolution = video_resolution
        if robot_datasets is not None:
            self.data_config = []
            for robot_dataset in robot_datasets:
                self.data_config.append(DataConfig(**robot_dataset))
            self.action_dataset, self.dataset_names, self.eval_dataset, self.dataset_skip_frames = self.load_lerobot_dataset()
        self.num_frames = self.get_num_frames()
        self.num_episodes = self.get_num_episodes()

    def load_lerobot_dataset(self):
        datasets = []
        dataset_names = []
        eval_datasets = []
        dataset_skip_frames = []

        # Set random seed for reproducible train/eval splits
        if self.seed is not None:
            rng = np.random.RandomState(self.seed)
            logging.info(f"Using seed {self.seed} for dataset train/eval split")
        else:
            rng = np.random
            logging.warning("No seed provided for dataset split - results will not be reproducible")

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
                logging.info(f"[data set {idx}]: root path {sub_dataset_root}")

                dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(
                    "lerobot_dataset",
                    root=sub_dataset_root,
                    local_files_only=data_config.local_files_only
                )

                epi_num = dataset_meta.total_episodes
                logging.info(f"[data set {idx}]: total episode num: {epi_num}")

                # train val split
                total_result = np.arange(epi_num)
                train_choice_idx = rng.choice(epi_num, int(epi_num * train_ratios[idx]), replace=False)
                eval_choice_idx = np.setdiff1d(np.arange(len(total_result)), train_choice_idx)
                train_choice = np.sort(total_result[train_choice_idx]).tolist()
                eval_choice = np.sort(total_result[eval_choice_idx]).tolist()
                train_episodes_dict[folder] = train_choice
                if len(eval_choice) > 0:
                    eval_repo_id_list.append(folder)
                    eval_episodes_dict[folder] = eval_choice
                    logging.info(f"[data set {idx}]: train episodes: {len(train_choice)}, eval episodes: {len(eval_choice)}")
                    logging.info(f"[data set {idx}]: eval episode ids: {eval_choice}")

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

            logging.info(f"Creating MultiLeRobotDataset for {data_config.dataset_name} with {len(repo_id_list)} sub-datasets...")
            dataset = lerobot_dataset.MultiLeRobotDataset(
                repo_id_list,
                delta_timestamps=delta_timestamps,
                local_files_only=data_config.local_files_only,
                root=data_config.dataset_root,
                episodes=train_episodes_dict,
                tolerances_s={repo_id: 200.0 for repo_id in repo_id_list},
                use_coarse_task=data_config.use_coarse_task if hasattr(data_config, 'use_coarse_task') else False,
                load_images=self.load_images,
                camera_keys_filter=self.camera_keys_filter,
                video_resolution=self.video_resolution,
            )
            logging.info(f"✓ Finished creating MultiLeRobotDataset for {data_config.dataset_name}")

            logging.info(f"{data_config.dataset_name} lerobot dataset total frames num: {dataset.num_frames}")
            datasets.append(dataset)

            if len(eval_repo_id_list) > 0:
                eval_dataset = lerobot_dataset.MultiLeRobotDataset(
                    eval_repo_id_list,
                    delta_timestamps=delta_timestamps,
                    local_files_only=data_config.local_files_only,
                    root=data_config.dataset_root,
                    episodes=eval_episodes_dict,
                    tolerances_s={repo_id: 200.0 for repo_id in eval_repo_id_list},
                    use_coarse_task=data_config.use_coarse_task if hasattr(data_config, 'use_coarse_task') else False,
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
        return datasets, dataset_names, eval_datasets, dataset_skip_frames

    def get_num_frames(self):
        num_frames = 0
        for idx, dataset in enumerate(self.action_dataset):
            # up round
            used_frames = math.ceil(dataset.num_frames / self.dataset_skip_frames[idx])
            num_frames += used_frames
        return num_frames
    
    def get_num_episodes(self):
        num_episodes = 0
        for dataset in self.action_dataset:
            num_episodes += dataset.num_episodes
        return num_episodes
    
    def __len__(self):
        return self.num_frames
    
    def __getitem__(self, index):
        for idx, dataset in enumerate(self.action_dataset):
            dataset_length = math.ceil(len(dataset) / self.dataset_skip_frames[idx])
            if index < dataset_length:
                data_dict = dataset[index * self.dataset_skip_frames[idx]]
                data_dict = {**data_dict, "dataset_name": self.dataset_names[idx]}
                # Apply per_sample_transform if provided
                if self.per_sample_transform is not None:
                    data_dict = self.per_sample_transform(data_dict)

                return data_dict
            index -= dataset_length
        raise IndexError("Index out of range")
