import os
import math
import yaml
import tqdm
import torch
import argparse
import importlib
import numpy as np
import multiprocessing as mp
from pathlib import Path
from torch.utils.data import Dataset
from transformers import HfArgumentParser

import vla.utils.normalize as normalize
from vla.datasets.lerobot_dataset.config import LerobotNormDataconfig
from vla.trainer.config import DataArguments, ModelArguments, CustomTrainingArguments
from vla.datasets.dataset import TransformedDataset, LEROBOT_DATASET_MODULES


def _resolve_lerobot_dataset(version: str):
    module = LEROBOT_DATASET_MODULES.get(version)
    if module is None:
        raise ValueError(f"Invalid dataset version: {version}")
    return importlib.import_module(module)


class SkipFramesDataset(Dataset):
    def __init__(self, dataset, skip_frames):
        self.dataset = dataset
        self.skip_frames = skip_frames + 1

    def get_num_frames(self):
        return math.ceil(len(self.dataset) / self.skip_frames)

    def get_num_episodes(self):
        return self.dataset.num_episodes
    
    def __len__(self):
        return self.get_num_frames()

    def __getitem__(self, index):
        return self.dataset[index * self.skip_frames]
    

def parse_args():
    parser = argparse.ArgumentParser(description="VLA Training Script")
    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to the training configuration YAML file"
    )
    parser.add_argument(
        "--skip_frames",
        type=int,
        default=None,
        help="Number of frames to skip"
    )
    args = parser.parse_args()
    if args.skip_frames is not None and args.skip_frames < 0:
        parser.error("--skip_frames must be a non-negative integer")
    return args

def load_lerobot_dataset(data_config, chunk_size, skip_frames = None):
    lerobot_dataset = _resolve_lerobot_dataset(data_config.lerobot_version)
    # 1. load dataset metadata to read prompts and info
    for idx, folder in enumerate(data_config.repo_id_list):
        sub_dataset_root = os.path.join(data_config.dataset_root, folder)
        print(f"[data set {idx}]: root path {sub_dataset_root}")
        dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(
            "lerobot_dataset",
            root=sub_dataset_root,
            local_files_only=data_config.local_files_only
        )
        break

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
    # use chunk size 1 for norm stats computation
    delta_timestamps = {action_key: [t / dataset_meta.fps for t in range(chunk_size)]}

    dataset = lerobot_dataset.MultiLeRobotDataset(
        data_config.repo_id_list,
        delta_timestamps=delta_timestamps,
        local_files_only=data_config.local_files_only,
        root=data_config.dataset_root,
        tolerances_s={repo_id: 10.0 for repo_id in data_config.repo_id_list},
        load_images=False,
        completion=data_config.completion
        )

    print(f"{data_config.type} lerobot dataset total frames num: {dataset.num_frames}")
    transforms_list = [
        *data_config.repack_transforms.inputs,
        *data_config.data_transforms.inputs,
    ]

    dataset = TransformedDataset(dataset, transforms_list)
    effective_skip_frames = skip_frames if skip_frames is not None else data_config.skip_frames + 1
    dataset = SkipFramesDataset(dataset, effective_skip_frames)
    return dataset
    

def main(args):
    config_path = args.config_path
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    
    task_name = config_file.stem
    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)

    parser = HfArgumentParser((DataArguments, ModelArguments, CustomTrainingArguments))
    data_args, model_args, training_args = parser.parse_dict(cfgs)

    batch_size = training_args.per_device_train_batch_size
    if batch_size is None or batch_size < 1:
        raise ValueError("per_device_train_batch_size must be a positive integer in the training config")

    chunk_size = model_args.model_kwargs["chunk_size"]
    for robot_dataset in data_args.robot_datasets:
        ds_type = robot_dataset["type"]
        norm_stats_path = Path(data_args.assets_base_dir) / task_name / ds_type
        data_config = LerobotNormDataconfig(**robot_dataset).create(norm_stats_path=norm_stats_path, model_config=model_args.model_kwargs)
        dataset = load_lerobot_dataset(data_config, chunk_size, args.skip_frames)

        if len(dataset) == 0:
            raise ValueError(f"Dataset {ds_type} has no samples, cannot compute statistics")

        num_batches = math.ceil(len(dataset) / batch_size)

        dataloader = torch.utils.data.DataLoader(
            dataset,
            num_workers=min(mp.cpu_count()-1, 80),
            batch_size=batch_size,
            shuffle=False,
        )

        keys = ["state", "actions"]
        stats = {key: normalize.RunningStats() for key in keys}

        for batch in tqdm.tqdm(dataloader, total=num_batches, desc="Computing stats"):
            for key in keys:
                stats[key].update(np.asarray(batch[key], dtype=np.float64))

        norm_stats = {key: stats.get_statistics() for key, stats in stats.items()}

        print(f"Writing stats to: {norm_stats_path}")
        normalize.save(norm_stats_path, norm_stats)

if __name__ == "__main__":
    args = parse_args()
    main(args)


