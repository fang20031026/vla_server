import os
import logging
import math
import pathlib
import numpy as np
import importlib
from torch.utils.data import Dataset, ConcatDataset
from typing import Sequence, SupportsIndex, Any, List, Dict

from transformers import PretrainedConfig
import vla.datasets.lerobot_dataset.transforms as _transforms
from vla.utils import normalize as _normalize

LEROBOT_DATASET_MODULES = {
    "v16": "lerobot.common.datasets.lerobot_dataset_v16",
    "v20": "lerobot.common.datasets.lerobot_dataset",
}

def _resolve_lerobot_dataset(version: str):
    module = LEROBOT_DATASET_MODULES.get(version)
    if module is None:
        raise ValueError(f"Invalid dataset version: {version}")
    return importlib.import_module(module)

def _get_lerobot_dataset_config(
    robot_datasets: List[Dict[str, Any]],
    assets_base_dir: str,
    model_config: PretrainedConfig,
):
    """
    Get the lerobot dataset config.
    """
    data_config = []
    for robot_dataset in robot_datasets:
        dataset_name = robot_dataset["dataset_name"]
        norm_stats_path = pathlib.Path(assets_base_dir) / dataset_name / "norm_stats.json"
        if dataset_name == "astribot":
            from vla.datasets.lerobot_dataset.config import LerobotAstribotDataconfig
            data_config.append(LerobotAstribotDataconfig(**robot_dataset).create(norm_stats_path=norm_stats_path, model=model_config))
        else:
            raise ValueError(f"Invalid dataset type: {dataset_name}")
    return data_config

class TransformedDataset(Dataset):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> Any:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)
        
    def __getattr__(self, name):
        # check if the attribute is pickle related special attributes
        if name.startswith('__') and name.endswith('__'):
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")
        return getattr(self._dataset, name)

class VlaDataset(Dataset):
    """
    Default Dataset for cross-embodied datasets.
    """
    def __init__(
        self,
        model_config: PretrainedConfig,
        assets_base_dir: str = None,
        robot_datasets: List[Dict[str, Any]] = None,
        skip_norm: bool = False,
    ):
        self.model_config = model_config
        self.assets_base_dir = assets_base_dir
        self.skip_norm = skip_norm
        if robot_datasets is not None:
            self.robot_datasets = robot_datasets
            self.data_config = _get_lerobot_dataset_config(self.robot_datasets, self.assets_base_dir, self.model_config)
            self.action_dataset, self.dataset_names, self.eval_dataset, self.dataset_skip_frames = self.load_lerobot_dataset()
        self.num_frames = self.get_num_frames()
        self.num_episodes = self.get_num_episodes()

    def load_lerobot_dataset(self):
        datasets = []
        dataset_names = []
        eval_datasets = []
        dataset_skip_frames = []
        for data_config in self.data_config:
            assert len(data_config.repo_id_list) > 0, "Repo ID is not set. Cannot create dataset."
            tasks_list = []
            info_dict = {}
            train_episodes_dict = {}
            eval_repo_id_list = []
            eval_episodes_dict = {}

            dataset_names.append(data_config.dataset_name)
            # 0. check dataset version
            lerobot_dataset = _resolve_lerobot_dataset(data_config.lerobot_version)
            
            # 1. load dataset metadata to read prompts and info
            for idx, folder in enumerate(data_config.repo_id_list):
                sub_dataset_root = os.path.join(data_config.dataset_root, folder)
                logging.info(f"[data set {idx}]: root path {sub_dataset_root}")
                
                dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(
                    "lerobot_dataset",
                    root=sub_dataset_root,
                    local_files_only=data_config.local_files_only
                )
                tasks_list.append(dataset_meta.tasks)
                info_dict["/".join(folder.split("/")[-2:])] = dataset_meta.info

                epi_num = dataset_meta.total_episodes
                logging.info(f"[data set {idx}]: total episode num: {epi_num}")

                # train val split
                total_result = np.arange(epi_num)
                train_ratio = data_config.train_ratios[idx]
                train_choice_idx = np.random.choice(epi_num, int(epi_num * train_ratio), replace=False)
                eval_choice_idx = np.setdiff1d(np.arange(len(total_result)), train_choice_idx)
                train_choice = np.sort(total_result[train_choice_idx]).tolist()
                eval_choice = np.sort(total_result[eval_choice_idx]).tolist()
                train_episodes_dict["/".join(folder.split("/")[-2:])] = train_choice
                if len(eval_choice) > 0:
                    eval_repo_id_list.append("/".join(folder.split("/")[-2:]))
                    eval_episodes_dict["/".join(folder.split("/")[-2:])] = eval_choice

            # 2. chocie action type (joint or so3)
            if "so3" in data_config.action_type:
                if "cartesian_so3_dict.cartesian_pose_command" in dataset_meta.names:
                    action_key = "cartesian_so3_dict.cartesian_pose_command"
                else:
                    raise ValueError("Could not find the action key: cartesian_so3_dict.cartesian_pose_command  in the dataset.")
            else:
                if "joints_dict.joints_position_command" in dataset_meta.names:
                    action_key = "joints_dict.joints_position_command"
                else:
                    raise ValueError("Could not find the action key: joints_dict.joints_position_command  in the dataset.")

            # 3. create multi lerobot dataset
            if self.model_config.model_type == "dual_system":
                delta_timestamps = {
                    "slow": {action_key: [t / dataset_meta.fps for t in range(self.model_config.chunk_size)]},
                    "fast": {action_key: [t / dataset_meta.fps for t in range(self.model_config.chunk_size_fast)]},
                }
                delta_step = self.model_config.delta_step
            else:
                delta_timestamps = {action_key: [t / dataset_meta.fps for t in range(self.model_config.chunk_size)]}


            dataset = lerobot_dataset.MultiLeRobotDataset(
                data_config.repo_id_list,
                delta_timestamps=delta_timestamps,
                # delta_step=delta_step,   #TODO only use in dual system, remove in other models
                local_files_only=data_config.local_files_only,
                root=data_config.dataset_root,
                episodes=train_episodes_dict,
                tolerances_s={repo_id: 10.0 for repo_id in data_config.repo_id_list},
                # use_coarse_task=model_config.use_coarse_task,
                # replace_state_with_action=model_config.replace_state_with_action
            )

            logging.info(f"{data_config.dataset_name} lerobot dataset total frames num: {dataset.num_frames}")

            # 4. use the LeRobot dataset task to define the prompt.
            dataset = TransformedDataset(dataset, [_transforms.PromptFromMutiLeRobotTask(tasks_list)])

            # 5. if using cross-embodied, pad the action with info
            # if model_config.using_cross_embodied:
            #     dataset = TransformedDataset(dataset, [_transforms.ActionIsPad(info_dict, action_key)])
            
            # 6. prepare dataset for model input
            transforms_list = [
                *data_config.repack_transforms.inputs,
                *data_config.data_transforms.inputs,
            ]
            if not self.skip_norm:
                norm_stats = {}
                if data_config.norm_stats is None:
                    raise ValueError("Normalization stats not found. Make sure to run `tools/compute_norm_stats.py --config-path=<your-config-path>`.")
                norm_stats = data_config.norm_stats
                logging.info(f"{data_config.dataset_name} normalization stats: {_normalize.serialize_json(norm_stats)}")
                logging.info(f"use_quantiles: {data_config.use_quantile_norm}")
                transforms_list.append(_transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm))

            dataset = TransformedDataset(dataset, transforms_list)
            datasets.append(dataset)

            if len(eval_repo_id_list) > 0:
                eval_dataset = lerobot_dataset.MultiLeRobotDataset(
                    eval_repo_id_list,
                    delta_timestamps=delta_timestamps,
                    # delta_step=delta_step,  #TODO only use in dual system, remove in other models
                    local_files_only=data_config.local_files_only,
                    root=data_config.dataset_root,
                    episodes=eval_episodes_dict,
                    tolerances_s={repo_id: 10.0 for repo_id in data_config.repo_id_list},
                    # use_coarse_task=model_config.use_coarse_task,
                    # replace_state_with_action=model_config.replace_state_with_action
                )
                eval_dataset = TransformedDataset(eval_dataset, [_transforms.PromptFromMutiLeRobotTask(tasks_list)])
                eval_dataset = TransformedDataset(eval_dataset, transforms_list)
                eval_datasets.append(eval_dataset)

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
                return {**data_dict, "dataset_name": self.dataset_names[idx]}
            index -= dataset_length
        raise IndexError("Index out of range")