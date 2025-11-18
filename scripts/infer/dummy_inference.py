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
import json
import torch
import yaml
import numpy as np
from pathlib import Path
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


def load_config_from_checkpoint(checkpoint_dir: str):
    """Load robot_datasets configuration from checkpoint's extra_args/config.json."""
    config_path = Path(checkpoint_dir) / "extra_args" / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration not found at {config_path}. "
            f"Make sure the checkpoint was saved with extra_args."
        )

    with open(config_path, "r") as f:
        config = json.load(f)

    # Extract robot_datasets from data_args
    data_args = config.get("data_args")
    if not data_args:
        raise ValueError(
            f"No 'data_args' entry found in checkpoint config at {config_path}"
        )

    robot_datasets = data_args.get("robot_datasets")
    if not robot_datasets:
        raise ValueError(
            f"No 'robot_datasets' entry found in data_args at {config_path}"
        )

    return robot_datasets


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run dummy open-loop inference using a checkpoint."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        required=True,
        help="Directory containing the trained policy checkpoint (will load config from extra_args/config.json).",
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default=None,
        help="(Optional) Path to override training YAML config for robot_datasets. If not provided, uses checkpoint config.",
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

    # Load robot_datasets config
    if args.config_path:
        # Load from explicit config path (override)
        print(f"Loading training config from {args.config_path} (override)")
        with open(args.config_path, "r") as f:
            cfgs = yaml.safe_load(f)
        if cfgs is None:
            raise ValueError(f"Training config '{args.config_path}' is empty.")
        robot_datasets_cfg = cfgs.get("robot_datasets", [])
        if not robot_datasets_cfg:
            raise ValueError("No 'robot_datasets' entry found in the training config.")
    else:
        # Load from checkpoint (default)
        print(f"Loading robot_datasets config from checkpoint at {args.checkpoint_dir}/extra_args/config.json")
        robot_datasets_cfg = load_config_from_checkpoint(args.checkpoint_dir)

    # Load the policy first to get processor's image_transforms
    model = load_policy(
        checkpoint_dir=args.checkpoint_dir,
        attn_implementation=args.attn_implementation,
        torch_dtype=args.torch_dtype,
    )

    # Build the dataset with processor's image_transforms
    dataset = VlaDataset(
        robot_datasets=robot_datasets_cfg,
        load_images=True,
        image_transforms=model._processor.image_transforms,
    )

    dataset_length = len(dataset)
    print(f"Loaded VlaDataset with {dataset_length} samples")

    dataloader = DataLoader(
        dataset,
        batch_size=args.dataloader_batch_size,
        shuffle=True,
        num_workers=args.dataloader_num_workers,
        collate_fn=_single_item_collate if args.dataloader_batch_size == 1 else None,
    )

    # 执行开环推理
    num_batches = len(dataloader)
    num_iterations = min(args.requested_samples, num_batches)
    print(f"Starting open-loop inference over {num_iterations} / {num_batches} batches")

    # metrics accumulators
    all_preds = []
    all_gts = []

    for step, sample in enumerate(
        tqdm(dataloader, total=num_iterations if num_iterations > 0 else None)
    ):
        if step >= num_iterations:
            break
        gt = sample["cartesian_so3_dict.cartesian_pose_command"]
        pred = model.infer(sample)["actions"]

        # Convert to tensors and take first 31 dims
        if not isinstance(gt, torch.Tensor):
            gt = torch.from_numpy(_to_numpy(gt))
        if not isinstance(pred, torch.Tensor):
            pred = torch.from_numpy(_to_numpy(pred))

        gt = gt[..., :31]
        pred = pred[..., :31]

        print("pred action", pred)

        all_preds.append(pred)
        all_gts.append(gt)

    # report metrics
    if len(all_preds) > 0:
        # Concatenate all predictions and ground truths
        all_preds = torch.cat([p.flatten(0, -2) for p in all_preds], dim=0)
        all_gts = torch.cat([g.flatten(0, -2) for g in all_gts], dim=0)

        # Compute MAE and MSE per dimension
        mae_per_dim = torch.abs(all_preds - all_gts).mean(dim=0)
        mse_per_dim = torch.pow(all_preds - all_gts, 2).mean(dim=0)

        # Overall metrics
        overall_mae = mae_per_dim.mean().item()
        overall_mse = mse_per_dim.mean().item()
        overall_rmse = torch.sqrt(mse_per_dim.mean()).item()

        print("Per-dim MAE (31):", np.round(mae_per_dim.cpu().numpy(), 6))
        print("Per-dim MSE (31):", np.round(mse_per_dim.cpu().numpy(), 6))
        print("Overall MAE:", round(overall_mae, 6))
        print("Overall MSE:", round(overall_mse, 6))
        print("Overall RMSE:", round(overall_rmse, 6))
    else:
        print("No steps to evaluate.")


if __name__ == "__main__":
    main()
