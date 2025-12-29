"""Offline inference helper script for inspecting model predictions."""

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Dict, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tqdm import tqdm
from torch.utils.data import DataLoader

from src.serving import create_trained_policy
from src.utils.logging import setup_logging
from src.datasets import VlaDataset

STATE_KEY = "cartesian_so3_dict.cartesian_pose_state"
ACTION_KEY = "cartesian_so3_dict.cartesian_pose_command"

class Infer_Dataset(VlaDataset):
    def __getitem__(self, index):
        for idx, dataset in enumerate(self.action_dataset):
            dataset_length = math.ceil(len(dataset) / self.dataset_skip_frames[idx])
            if index < dataset_length:
                data_dict = dataset[index * self.dataset_skip_frames[idx]]
                raw_data = {
                    "raw_state": data_dict.get(STATE_KEY).clone(),
                    "raw_actions": data_dict.get(ACTION_KEY).clone(),
                }
                data_dict = {**data_dict, "dataset_name": self.dataset_names[idx]}
                if self.per_sample_transform is not None:
                    data_dict = self.per_sample_transform(data_dict)
                return {**data_dict, **raw_data}
            index -= dataset_length
        raise IndexError("Index out of range")


def plot_predictions_vs_ground_truth(preds: torch.Tensor, gts: torch.Tensor, mae_per_dim: torch.Tensor, output_dir: str):
    """
    Plot time series comparison for torso, left_arm, and right_arm dimensions.

    Args:
        preds: Predictions tensor of shape (num_samples, action_dim)
        gts: Ground truth tensor of shape (num_samples, action_dim)
        mae_per_dim: MAE per dimension tensor of shape (action_dim,)
        output_dir: Directory to save the plots
    """
    num_dims = preds.shape[1]
    action_dim_names = [
        "torso_tx", "torso_ty", "torso_tz", "torso_rx_6d_1", "torso_rx_6d_2", "torso_rx_6d_3",
        "torso_rx_6d_4", "torso_rx_6d_5", "torso_rx_6d_6",
        "left_arm_tx", "left_arm_ty", "left_arm_tz", "left_arm_rx_6d_1", "left_arm_rx_6d_2", "left_arm_rx_6d_3",
        "left_arm_rx_6d_4", "left_arm_rx_6d_5", "left_arm_rx_6d_6",
        "left_gripper",
        "right_arm_tx", "right_arm_ty", "right_arm_tz", "right_arm_rx_6d_1", "right_arm_rx_6d_2", "right_arm_rx_6d_3",
        "right_arm_rx_6d_4", "right_arm_rx_6d_5", "right_arm_rx_6d_6",
        "right_gripper", "head_pan", "head_tilt"
    ]

    # Create output directory
    output_path = Path(output_dir) / "inference_plots"
    output_path.mkdir(exist_ok=True)

    # Define body parts and their dimension ranges
    body_parts = [
        ("torso", 0, 9),
        ("left_arm", 9, 18),
        ("right_arm", 18, 27)
    ]

    # Plot time series comparison for each body part
    for part_name, start_dim, end_dim in body_parts:
        # Adjust end_dim to not exceed actual number of dimensions
        end_dim = min(end_dim, num_dims)
        num_part_dims = end_dim - start_dim

        # Create subplots: 3 rows x 3 cols for 9 dimensions
        fig, axes = plt.subplots(3, 3, figsize=(18, 12))
        fig.suptitle(f'{part_name.replace("_", " ").title()} - Time Series Comparison', fontsize=16)

        time_steps = np.arange(min(500, preds.shape[0]))  # Show first 500 samples

        for i in range(9):
            row = i // 3
            col = i % 3
            ax = axes[row, col]

            dim = start_dim + i
            if dim < num_dims:
                # Plot ground truth and prediction
                ax.plot(time_steps, gts[:len(time_steps), dim].cpu().numpy(),
                        label='Ground Truth', alpha=0.8, linewidth=1, color='blue')
                ax.plot(time_steps, preds[:len(time_steps), dim].cpu().numpy(),
                        label='Prediction', alpha=0.8, linewidth=1, color='orange')

                dim_name = action_dim_names[dim] if dim < len(action_dim_names) else f"dim_{dim}"
                ax.set_title(f'{dim_name} (MAE: {mae_per_dim[dim].item():.4f})', fontsize=10)
                ax.set_xlabel('Time Step', fontsize=9)
                ax.set_ylabel('Value', fontsize=9)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)
            else:
                # Hide unused subplots
                ax.set_visible(False)

        plt.tight_layout()
        plt.savefig(output_path / f"time_series_{part_name}.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved {part_name} time series plot to {output_path / f'time_series_{part_name}.png'}")


class Collate_fn():
    def __init__(
        self,
        processor,
        ):
        self.processor = processor

    def __call__(self, instances: Sequence[Dict]):
        raw_state = torch.stack([instance.pop("raw_state", None) for instance in instances], dim=0)
        raw_actions = torch.stack([instance.pop("raw_actions", None) for instance in instances], dim=0)
        dataset_name = [instance.pop("dataset_name", None) for instance in instances]
        processed = self.processor(instances)
        return raw_state, raw_actions, dataset_name, processed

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
    
    key_mapping = {
        "images": {
            "head": "images_dict.head.rgb",
            "left_wrist": "images_dict.left.rgb",
            "right_wrist": "images_dict.right.rgb",
        },
        "state": "cartesian_so3_dict.cartesian_pose_state",
        "actions": "cartesian_so3_dict.cartesian_pose_command",
        "prompt": "prompt",
    }

    policy = create_trained_policy(
        checkpoint_dir=checkpoint_dir,
        attn_implementation=attn_implementation,
        key_mapping=key_mapping,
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
        default=10,
        help="Batch size for the inference dataloader.",
    )
    parser.add_argument(
        "--dataloader-num-workers",
        type=int,
        default=0,
        help="Number of workers for the inference dataloader.",
    )
    return parser.parse_args()

def _to_numpy(array_like):
    """Convert torch.Tensor or array-like to numpy.ndarray."""
    if isinstance(array_like, torch.Tensor):
        return array_like.detach().cpu().numpy()
    return np.asarray(array_like)


robot_so3 = {
        'toso_x': (0, 9),
        'arm_0_x': (9, 10),
        'arm_0_y': (10, 11),
        'arm_0_z': (11, 12),
        'arm_0_R': (12, 18),
        'effector_0': (18, 19), # left arm
        'arm_1_x': (19, 20),
        'arm_1_y': (20, 21),
        'arm_1_z': (21, 22),
        'arm_1_R': (22, 28),
        'effector_1': (28, 29), # right arm
        'head_0': (29, 31),
    }


def draw_picture(pred_action_list: np.ndarray, gt_actions_list: np.ndarray, output_path: Path, joint_range: tuple, use_so3: bool):
    sub_graph_labels = [None for _ in range(31)]

    items = robot_so3

    for key, value in items.items():
        for idx, i in enumerate(range(value[0], value[1])):
            sub_graph_labels[i] = f"{key}_{idx}"
    
    sub_graph_labels = sub_graph_labels[joint_range[0]:joint_range[1]]

    # Create subplots.
    N = pred_action_list.shape[1]
    fig, axs = plt.subplots(N, 1, figsize=(15, 15), sharex=True)
    axs = np.atleast_1d(axs)  # Handle the N=1 case.


    # Plot each dimension.
    for i in range(N):
        axs[i].plot(pred_action_list[:, i], color='green', label='pred')
        axs[i].plot(gt_actions_list[:, i], color='blue', linestyle='--', label='action')
        axs[i].set_ylabel(sub_graph_labels[i])
        axs[i].grid(True)

    # Add legend.
    axs[N-1].legend(loc='lower right')

    # Adjust spacing between subplots.
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"save picture to {output_path}")
    plt.close()


def _to_numpy(array_like):
    """Convert torch.Tensor or array-like to numpy.ndarray."""
    if isinstance(array_like, torch.Tensor):
        return array_like.detach().cpu().numpy()
    return np.asarray(array_like)


def main():
    setup_logging(level="info")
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
    # Extract camera_keys_filter from processor
    camera_keys_filter = None
    if hasattr(model._processor, 'key_mapping') and 'images' in model._processor.key_mapping:
        if isinstance(model._processor.key_mapping['images'], dict):
            camera_keys_filter = list(model._processor.key_mapping['images'].values())
            logging.info(f"Filtering camera keys to load: {camera_keys_filter}")

    # Build the dataset with processor's image_transforms
    dataset = Infer_Dataset(
        robot_datasets=robot_datasets_cfg,
        load_images=True,
        seed=42,
        per_sample_transform=model._processor.input_transforms,
        camera_keys_filter=camera_keys_filter
    )

    dataset_length = len(dataset)
    print(f"Loaded VlaDataset with {dataset_length} samples")

    dataloader = DataLoader(
        dataset,
        batch_size=args.dataloader_batch_size,
        shuffle=False,
        num_workers=args.dataloader_num_workers,
        collate_fn=Collate_fn(model._processor),
    )

    # Run open-loop inference.
    num_batches = len(dataloader)
    num_iterations = min(args.requested_samples, num_batches)
    print(f"Starting open-loop inference over {num_iterations} / {num_batches} batches")

    # metrics accumulators
    all_preds = []
    all_gts = []

    for step, sample in enumerate(
        tqdm(dataloader, total=num_iterations if num_iterations > 0 else None)
    ):
        raw_state, raw_actions, dataset_name, batch = sample

        if step >= num_iterations:
            break
        pred = model.infer_batch(batch, raw_state, dataset_name)["actions"]

        # Convert to tensors and take first 31 dims
        if not isinstance(raw_actions, torch.Tensor):
            raw_actions = torch.from_numpy(_to_numpy(raw_actions))
        if not isinstance(pred, torch.Tensor):
            pred = torch.from_numpy(_to_numpy(pred))

        all_preds.append(pred)
        all_gts.append(raw_actions)

    all_preds = torch.cat([p for p in all_preds], dim=0)
    all_gts = torch.cat([g for g in all_gts], dim=0)
    all_preds = all_preds.reshape(-1, all_preds.shape[-1])
    all_gts = all_gts.reshape(-1, all_gts.shape[-1])

    draw_picture(np.array(all_preds)[..., 9:19], np.array(all_gts)[..., 9:19], Path(f"left.png"), (9,19), use_so3=True)


    # # report metrics
    # if len(all_preds) > 0:
    #     # Compute MAE and MSE per dimension
    #     mae_per_dim = torch.abs(all_preds - all_gts).mean(dim=0)
    #     mse_per_dim = torch.pow(all_preds - all_gts, 2).mean(dim=0)

    #     # Overall metrics
    #     overall_mae = mae_per_dim.mean().item()
    #     overall_mse = mse_per_dim.mean().item()
    #     overall_rmse = torch.sqrt(mse_per_dim.mean()).item()

    #     print("Per-dim MAE (31):", np.round(mae_per_dim.cpu().numpy(), 6))
    #     print("Per-dim MSE (31):", np.round(mse_per_dim.cpu().numpy(), 6))
    #     print("Overall MAE:", round(overall_mae, 6))
    #     print("Overall MSE:", round(overall_mse, 6))
    #     print("Overall RMSE:", round(overall_rmse, 6))

    #     # Plot predictions vs ground truth for each dimension
    #     print("\nGenerating plots...")
    #     plot_predictions_vs_ground_truth(all_preds, all_gts, mae_per_dim, output_dir=args.checkpoint_dir)
    # else:
    #     print("No steps to evaluate.")


if __name__ == "__main__":
    main()
