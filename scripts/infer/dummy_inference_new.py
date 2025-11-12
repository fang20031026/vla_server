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
from torch.utils.data import DataLoader
import lerobot.common.datasets.lerobot_dataset_v16 as lerobot_dataset
from serving.policy import create_trained_policy


PERCEPTION_ROBOT = False
PERCEPTION_ROBOT_NEW = False


def load_policy(
    checkpoint_dir: str,
    *,
    attn_implementation: str = "flash_attention_2",
    torch_dtype: str = "bfloat16",
):
    print("try load policy")
    dtype = getattr(torch, torch_dtype)
    policy = create_trained_policy(
        checkpoint_dir=checkpoint_dir,
        attn_implementation=attn_implementation,
        torch_dtype=dtype,
    )
    print("loaded")
    return policy


@dataclasses.dataclass
class Args:
    checkpoint_dir: str = "/kpfs-regular/xavier/code/checkpoints/pi05_iros_popcorn_cosine/checkpoint-30000"
    attn_implementation: str = "flash_attention_2"
    torch_dtype: str = "bfloat16"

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
    
    return dataset

def process_batch(data):
    batch = {}
    # rgb
    batch['cam_high'] = data["images_dict.head.rgb"].numpy()
    batch['cam_left_wrist'] = data["images_dict.left.rgb"].numpy()
    batch['cam_right_wrist'] = data["images_dict.right.rgb"].numpy()

    batch['state'] = data["cartesian_so3_dict.cartesian_pose_state"].numpy()
    # batch['state'] = data["joints_dict.joints_position_state"].numpy()

    batch['prompt'] = data["prompt"]

    actions = data["cartesian_so3_dict.cartesian_pose_command"]
    # actions = data["joints_dict.joints_position_command"]
    return batch, actions


def _single_item_collate(batch):
    if not batch:
        raise ValueError("Empty batch encountered in DataLoader.")
    return batch[0]


def _to_numpy(array_like):
    """Convert torch.Tensor or array-like to numpy.ndarray."""
    if isinstance(array_like, torch.Tensor):
        return array_like.detach().cpu().numpy()
    return np.asarray(array_like)


if __name__ == '__main__':
    np.set_printoptions(precision=3)

    args = Args()
    model = load_policy(
        checkpoint_dir=args.checkpoint_dir,
        attn_implementation=args.attn_implementation,
        torch_dtype=args.torch_dtype,
    )
    
    # Open-loop Inference
    print("Starting open-loop inference")
    data_path = "/kpfs-regular/share_space/data/lerobot_data_iros"
    
    # 创建开环推理数据集
    dataset = create_openloop_datasets(data_path, chunk_size=32)

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=_single_item_collate,
    )
    
    # 执行开环推理
    total_time = 0
    requested_samples = 100
    num_samples = min(requested_samples, len(dataloader))
    total_iters = num_samples

    # metrics accumulators
    sum_abs_error = np.zeros(31, dtype=np.float64)
    total_steps = 0

    for step, sample in enumerate(tqdm(dataloader, total=total_iters if total_iters > 0 else None)):
        if step >= num_samples:
            break
        obs, gt = process_batch(sample)
        gt = gt[:, 0:31]
        # print('gt', gt)
        pred = model.infer(obs)['actions']
        pred = pred[..., :31]
        print('pred action', pred)
        
        # accumulate MAE across timesteps for 31 dims
        gt_np = _to_numpy(gt)
        pred_np = _to_numpy(pred)
        if pred_np.ndim > 2:
            pred_np = np.reshape(pred_np, (-1, pred_np.shape[-1]))
        if gt_np.ndim > 2:
            gt_np = np.reshape(gt_np, (-1, gt_np.shape[-1]))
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
