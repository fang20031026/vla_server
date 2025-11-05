#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# Copyright (c) 2024, Astribot, Inc.
# All rights reserved.
# License: BSD 3-Clause License
# -----------------------------------------------------------------------------
# Author: Astribot Team
# -----------------------------------------------------------------------------

import cv2
import dataclasses
import numpy as np
from collections import deque
from scipy.spatial.transform import Rotation as R
import os
import torch
from tqdm import tqdm
import lerobot.common.datasets.lerobot_dataset_v16 as lerobot_dataset
from serving import websocket_policy as _websocket_client_policy
import vla.datasets.lerobot_dataset.transforms as _transforms
from vla.datasets.dataset import TransformedDataset

PERCEPTION_ROBOT = False
PERCEPTION_ROBOT_NEW = False


def load_policy(host="localhost", port=8001):
    print('try load policy')
    policy = _websocket_client_policy.WebsocketClientPolicy(
        host = host,
        port = port,
    )
    print('loaded')
    return policy


@dataclasses.dataclass
class Args:
    # policy address
    host: str = 'localhost'
    port: int = 8004
    
    # inference step
    num_steps: int = 24
    down_rate: int = 2    # down sample step

    # ctrl
    init_duration: float  = 4    # 10
    duration: float = 0.3


def process_fake_data(prompt):
    step = {}
    head = np.zeros((3, 720, 1280)) / 255
    left = np.zeros((3, 360, 640)) / 255
    right = np.zeros((3, 360, 640)) / 255

    head = cv2.resize(np.transpose(head, (1, 2, 0)), (320, 180))
    head = np.transpose(head, (2, 0, 1)).astype(np.float32)

    left = cv2.resize(np.transpose(left, (1, 2, 0)), (320, 180))
    left = np.transpose(left, (2, 0, 1)).astype(np.float32)

    right = cv2.resize(np.transpose(right, (1, 2, 0)), (320, 180))
    right = np.transpose(right, (2, 0, 1)).astype(np.float32)


    step['state'] = np.zeros(24).astype(np.float32)
    step['images'] = {
        'cam_high': head,         
        'cam_left_wrist': left,   
        'cam_right_wrist': right,
    } 

    step['prompt'] = prompt
    
    return step

def create_openloop_datasets(dataset_root: str, chunk_size: int):
    """Create datasets for open-loop inference.
    
    Args:
        data_path: Path to the dataset directory
        model_config: Model configuration for determining chunk size and other parameters
    
    Returns:
        Dataset for open-loop inference
    """
    # 设置数据集配置
    repo_id="lerobot_so3_data_30hz"
    repo_id_list=["Close_Beverage_cabinet_right_door_101612_001/lerobot_so3_data_30hz"]
    train_ratios=[0.5]
    use_so3=True
    
    episodes_dict = {}
    tasks_list = []
    for idx, folder in enumerate(repo_id_list):
        sub_dataset_root = os.path.join(dataset_root, folder)
        print(f"[data set {idx}]: {sub_dataset_root}")
        
        dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(
            repo_id,
            root=sub_dataset_root,
            local_files_only=True
        )
        tasks_list.append(dataset_meta.tasks)

        epi_num = dataset_meta.total_episodes
        print(f"[data set {idx}]: total data num: {epi_num}")

        # train val split
        total_result = np.arange(epi_num)
        train_ratio = train_ratios[idx]
        train_choice_idx = np.random.choice(epi_num, int(epi_num * train_ratio), replace=False)
        val_choice_idx = np.setdiff1d(np.arange(len(total_result)), train_choice_idx)
        train_choice = np.sort(total_result[train_choice_idx]).tolist()
        val_choice = np.sort(total_result[val_choice_idx]).tolist()

        episodes_dict[folder] = val_choice
    
    if "action" in dataset_meta.names:
        action_key = "action"
    else:
        if use_so3:
            if "cartesian_so3_dict.cartesian_pose_command" in dataset_meta.names:
                action_key = "cartesian_so3_dict.cartesian_pose_command"
            else:
                raise ValueError("Could not find the action key: cartesian_so3_dict.cartesian_pose_command  in the dataset.")
        else:
            if "joints_dict.joints_position_command" in dataset_meta.names:
                action_key = "joints_dict.joints_position_command"
            else:
                raise ValueError("Could not find the action key: joints_dict.joints_position_command  in the dataset.")
    
    # 创建数据集
    dataset = lerobot_dataset.MultiLeRobotDataset(
        repo_id_list,
        delta_timestamps={action_key: [t / dataset_meta.fps for t in range(chunk_size)]},
        local_files_only=True,
        root=dataset_root,
        episodes=episodes_dict,
        tolerances_s={repo_id: 10.0 for repo_id in repo_id_list}
    )
    
    print(f"Total frames: {dataset.num_frames}")
    
    dataset = TransformedDataset(dataset, [_transforms.PromptFromMutiLeRobotTask([dataset_meta.tasks])])
    
    return dataset

def process_batch(data):
    batch = {}
    # rgb
    batch['images'] = {
        'cam_high': data["images_dict.head.rgb"].numpy(),         
        'cam_left_wrist': data["images_dict.left.rgb"].numpy(),   
        'cam_right_wrist': data["images_dict.right.rgb"].numpy(),
    }

    batch['state'] = data["cartesian_so3_dict.cartesian_pose_state"].numpy()
    # batch['state'] = data["joints_dict.joints_position_state"].numpy()

    batch['prompt'] = data["prompt"]

    actions = data["cartesian_so3_dict.cartesian_pose_command"]
    # actions = data["joints_dict.joints_position_command"]
    return batch, actions


def _to_numpy(array_like):
    """Convert torch.Tensor or array-like to numpy.ndarray."""
    if isinstance(array_like, torch.Tensor):
        return array_like.detach().cpu().numpy()
    return np.asarray(array_like)


if __name__ == '__main__':
    np.set_printoptions(precision=3)

    args = Args()
    model = load_policy(args.host, args.port)
    
    # Open-loop Inference
    print("Starting open-loop inference")
    data_path = "/kpfs-regular/share_space/data/lerobot_data_iros"
    
    # 创建开环推理数据集
    dataset = create_openloop_datasets(data_path, chunk_size=32)
    
    # 执行开环推理
    total_time = 0
    # num_samples = dataset.num_frames
    num_samples = 100

    # metrics accumulators
    sum_abs_error = np.zeros(31, dtype=np.float64)
    total_steps = 0

    for i in tqdm(range(num_samples)):
        batch = dataset[i]
        print('batch keys', batch.keys())
        obs, gt = process_batch(batch)
        gt = gt[:, 0:31]
        # print('gt', gt)
        pred = infer = model.infer(obs)['actions'][:, 0:31]
        print('pred action', pred)
        
        # accumulate MAE across timesteps for 31 dims
        gt_np = _to_numpy(gt)
        pred_np = _to_numpy(pred)
        min_len = min(gt_np.shape[0], pred_np.shape[0])
        if min_len == 0:
            continue
        step_err = np.abs(pred_np[:min_len] - gt_np[:min_len])
        sum_abs_error += step_err.sum(axis=0)
        total_steps += min_len

    # report metrics
    if total_steps > 0:
        per_dim_mae = sum_abs_error / total_steps
        overall_mae = float(per_dim_mae.mean())
        print('Per-dim MAE (31):', np.round(per_dim_mae, 6))
        print('Overall MAE:', round(overall_mae, 6))
    else:
        print('No steps to evaluate.')
