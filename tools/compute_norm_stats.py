import os
import yaml
import tqdm
import torch
import argparse
import numpy as np
import multiprocessing as mp
from pathlib import Path
from transformers import HfArgumentParser, TrainingArguments
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset

import vla.utils.normalize as normalize
from vla.datasets.lerobot_dataset.config import LerobotNormDataconfig
from vla.trainer.config import DataArguments, ModelArguments
from vla.datasets.dataset import TransformedDataset

def parse_args():
    parser = argparse.ArgumentParser(description="VLA Training Script")
    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to the training configuration YAML file"
    )

    args = parser.parse_args()
    return args

def load_lerobot_dataset(data_config):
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
    delta_timestamps = {action_key: [t / dataset_meta.fps for t in range(1)]}

    dataset = lerobot_dataset.MultiLeRobotDataset(
        data_config.repo_id_list,
        delta_timestamps=delta_timestamps,
        local_files_only=data_config.local_files_only,
        root=data_config.dataset_root,
        tolerances_s={repo_id: 10.0 for repo_id in data_config.repo_id_list},
        load_images=False,
        )
    print(f"{data_config.type} lerobot dataset total frames num: {dataset.num_frames}")
    transforms_list = [
        *data_config.repack_transforms.inputs,
        *data_config.data_transforms.inputs,
    ]
    dataset = TransformedDataset(dataset, transforms_list)

    return dataset
    

def main(args):
    config_path = args.config_path
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    
    task_name = config_file.stem
    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)

    parser = HfArgumentParser((DataArguments, ModelArguments, TrainingArguments))
    data_args, model_args, _ = parser.parse_dict(cfgs)

    for robot_dataset in data_args.robot_datasets:
        ds_type = robot_dataset["type"]
        norm_stats_path = Path(data_args.assets_base_dir) / task_name / ds_type
        data_config = LerobotNormDataconfig(**robot_dataset).create(norm_stats_path=norm_stats_path, model_config=model_args.model_kwargs)
        dataset = load_lerobot_dataset(data_config)

        num_frames = len(dataset)
        shuffle = False

        dataloader = torch.utils.data.DataLoader(
            dataset,
            num_workers=min(mp.cpu_count()-1, 80),
            batch_size=1,
            shuffle=shuffle,
        )

        keys = ["state", "actions"]
        stats = {key: normalize.RunningStats() for key in keys}

        for batch in tqdm.tqdm(dataloader, total=num_frames, desc="Computing stats"):
            for key in keys:   
                values = np.asarray(batch[key][0])
                stats[key].update(values.reshape(-1, values.shape[-1]))

        norm_stats = {key: stats.get_statistics() for key, stats in stats.items()}

        print(f"Writing stats to: {norm_stats_path}")
        normalize.save(norm_stats_path, norm_stats)

if __name__ == "__main__":
    args = parse_args()
    main(args)


