#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# Copyright (c) 2024, Astribot, Inc.
# All rights reserved.
# License: BSD 3-Clause License
# -----------------------------------------------------------------------------
# Author: Astribot Team
# -----------------------------------------------------------------------------

import argparse
import torch
import yaml
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from vla.datasets import VlaDataset
from serving.policy import create_trained_policy

def load_policy(
    checkpoint_dir: str,
    *,
    attn_implementation: str = "eager",
    torch_dtype: str = "bfloat16",
):
    print("try load policy...")
    try:
        dtype = getattr(torch, torch_dtype)
    except AttributeError as exc:
        raise ValueError(f"Unsupported torch dtype: {torch_dtype}") from exc
    policy = create_trained_policy(
        checkpoint_dir=checkpoint_dir,
        attn_implementation=attn_implementation,
        torch_dtype=dtype,
    )
    print("loaded")
    return policy


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run dummy open-loop inference using a training config to load datasets."
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default="configs/train/wallx_iros_popcorn_debug.yaml",
        help="Path to the training YAML config that defines robot_datasets.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="/kpfs-regular/xavier/code/checkpoints/pi05_iros_popcorn_cosine/checkpoint-30000",
        help="Directory containing the trained policy checkpoint.",
    )
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default="eager",
        help="Attention implementation to use when loading the policy.",
    )
    parser.add_argument(
        "--torch-dtype",
        type=str,
        default="bfloat16",
        help="Torch dtype string used when loading the policy (e.g. 'bfloat16', 'float16').",
    )
    parser.add_argument(
        "--requested-samples",
        type=int,
        default=100,
        help="Maximum number of samples to run during inference.",
    )
    parser.add_argument(
        "--dataloader-batch-size",
        type=int,
        default=1,
        help="Batch size for the inference dataloader.",
    )
    parser.add_argument(
        "--dataloader-num-workers",
        type=int,
        default=0,
        help="Number of workers for the inference dataloader.",
    )
    return parser.parse_args()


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

def main():
    np.set_printoptions(precision=3)

    args = parse_args()
    
    # Load the training config
    print(f"Loading training config from {args.config_path}")
    with open(args.config_path, "r") as f:
        cfgs = yaml.safe_load(f)
    if cfgs is None:
        raise ValueError(f"Training config '{args.config_path}' is empty.")
        
    # Build the dataset
    robot_datasets_cfg = cfgs.get("robot_datasets", [])
    if not robot_datasets_cfg:
        raise ValueError("No 'robot_datasets' entry found in the training config.")
    dataset = VlaDataset(
        robot_datasets=robot_datasets_cfg,
        load_images=True,
    )
    dataset_length = len(dataset)
    print(f"Loaded VlaDataset with {dataset_length} samples")

    dataloader = DataLoader(
        dataset,
        batch_size=args.dataloader_batch_size,
        shuffle=False,
        num_workers=args.dataloader_num_workers,
        collate_fn=_single_item_collate if args.dataloader_batch_size == 1 else None,
    )

    # Load the policy
    model = load_policy(
        checkpoint_dir=args.checkpoint_dir,
        attn_implementation=args.attn_implementation,
        torch_dtype=args.torch_dtype,
    )

    # 执行开环推理
    num_batches = len(dataloader)
    num_iterations = min(args.requested_samples, num_batches)
    print(f"Starting open-loop inference over {num_iterations} / {num_batches} batches")

    # metrics accumulators
    sum_abs_error = np.zeros(31, dtype=np.float64)
    total_steps = 0

    for step, sample in enumerate(
        tqdm(dataloader, total=num_iterations if num_iterations > 0 else None)
    ):
        if step >= num_iterations:
            break
        obs, gt = process_batch(sample)
        gt = gt[:, 0:31]
        pred = model.infer(obs)["actions"]
        pred = pred[..., :31]
        print("pred action", pred)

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
        print("Per-dim MAE (31):", np.round(per_dim_mae, 6))
        print("Overall MAE:", round(overall_mae, 6))
    else:
        print("No steps to evaluate.")


if __name__ == "__main__":
    main()
