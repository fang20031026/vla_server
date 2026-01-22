"""Trajectory-level evaluation script for robot action models.

This script loads complete trajectories from LeRobot datasets, runs model inference
on each frame, computes L1 loss per body part, and generates visualizations.
"""

import dataclasses
import json
import logging
import os
from dataclasses import field
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import numpy as np
import torch
import tyro
import yaml
from tqdm import tqdm

from src.datasets.dataset import DataConfig, _build_delta_timestamps, _parse_repo_id_list, _resolve_lerobot_dataset
from src.serving import create_trained_policy
from src.serving.policy import Policy
from src.utils.logging import setup_logging

module_logger = logging.getLogger(__name__)

STATE_KEY = "cartesian_so3_dict.cartesian_pose_state"
ACTION_KEY = "cartesian_so3_dict.cartesian_pose_command"


@dataclasses.dataclass
class Args:
    """Arguments for trajectory-level evaluation."""

    # Model and checkpoint
    checkpoint_dir: str
    """Path to model checkpoint directory."""

    config_path: str | None = None
    """Optional override config path for robot_datasets."""

    attn_implementation: str = "eager"
    """Attention implementation: 'eager' or 'flash_attention_2'."""

    torch_dtype: str = "bfloat16"
    """Torch dtype for model loading."""

    denoise_num_steps: int = 10
    """Number of denoising steps for flow matching models."""

    cfg_beta: float = 1.0
    """CFG beta parameter for classifier-free guidance."""

    rtc_delay: int = 0
    """RTC delay for real-time chunking (0 = disabled)."""

    # Trajectory selection
    num_trajectories: int = 3
    """Number of trajectories to evaluate."""

    episode_indices: list[int] = field(default_factory=list)
    """Specific episode indices to evaluate. If empty, randomly sample from dataset."""

    # Sampling parameters
    sample_stride: int = 1
    """Stride for sampling frames within trajectory."""

    # Loss computation
    compare_steps: int = 1
    """Compare first N steps of action prediction with ground truth."""

    # Output configuration
    output_dir: str = "./dummy_infer_results"
    """Output directory for visualizations and metrics."""

    output_format: str = "png"
    """Output format: 'png' or 'pdf'."""

    # Misc
    seed: int = 42
    """Random seed for reproducibility."""

    device: str = "cuda"
    """Device for inference."""


@dataclasses.dataclass
class BodyPartLoss:
    """Loss statistics for a single body part."""

    name: str
    dim_range: tuple[int, int]
    l1_loss: float
    l1_per_dim: np.ndarray


def get_total_episodes(
    robot_datasets_cfg: list[dict],
) -> int:
    """Get total number of episodes from the first repo in config.

    Args:
        robot_datasets_cfg: Robot datasets configuration

    Returns:
        Total number of episodes in the first repo
    """
    data_config = DataConfig(**robot_datasets_cfg[0])
    lerobot_dataset = _resolve_lerobot_dataset(data_config.lerobot_version)
    repo_ids, _ = _parse_repo_id_list(data_config.repo_id_list)

    # Get metadata for the first repo
    sub_dataset_root = os.path.join(data_config.dataset_root, repo_ids[0])
    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(
        "lerobot_dataset",
        root=sub_dataset_root,
        local_files_only=data_config.local_files_only,
    )
    return dataset_meta.total_episodes


def create_inference_dataset(
    robot_datasets_cfg: list[dict],
    episode_indices: list[int],
    lerobot_dataset: ModuleType,
) -> "lerobot_dataset.MultiLeRobotDataset":
    """Create dataset for inference with specific episodes.

    Args:
        robot_datasets_cfg: Robot datasets configuration
        episode_indices: List of episode indices to load
        lerobot_dataset: LeRobot dataset module

    Returns:
        MultiLeRobotDataset with only specified episodes
    """
    data_config = DataConfig(**robot_datasets_cfg[0])
    repo_ids, _ = _parse_repo_id_list(data_config.repo_id_list)

    # Only use the first repo for simplicity
    first_repo = repo_ids[0]
    episodes_dict = {first_repo: episode_indices}

    # Get fps from dataset metadata for delta_timestamps conversion
    sub_dataset_root = os.path.join(data_config.dataset_root, first_repo)
    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(
        "lerobot_dataset",
        root=sub_dataset_root,
        local_files_only=data_config.local_files_only,
    )
    fps = dataset_meta.fps

    # Convert delta_timestamps config to actual timestamp lists
    delta_timestamps = _build_delta_timestamps(data_config.delta_timestamps, fps)

    module_logger.info("Creating dataset with repo: %s, episodes: %s, fps: %s", first_repo, episode_indices, fps)

    dataset = lerobot_dataset.MultiLeRobotDataset(
        repo_ids=[first_repo],
        root=data_config.dataset_root,
        episodes=episodes_dict,
        delta_timestamps=delta_timestamps,
        local_files_only=data_config.local_files_only,
    )

    return dataset


def load_config_from_checkpoint(checkpoint_dir: str) -> list[dict]:
    """Load robot_datasets configuration from checkpoint's extra_args/config.json."""
    config_path = Path(checkpoint_dir) / "extra_args" / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration not found at {config_path}. "
            f"Make sure the checkpoint was saved with extra_args."
        )

    with open(config_path, "r") as f:
        config = json.load(f)

    data_args = config.get("data_args")
    if not data_args:
        raise ValueError(f"No 'data_args' entry found in checkpoint config at {config_path}")

    robot_datasets = data_args.get("robot_datasets")
    if not robot_datasets:
        raise ValueError(f"No 'robot_datasets' entry found in data_args at {config_path}")

    return robot_datasets


def load_policy(
    checkpoint_dir: str,
    attn_implementation: str = "eager",
    torch_dtype: str = "bfloat16",
    denoise_num_steps: int = 10,
    cfg_beta: float = 1.0,
    rtc_delay: int = 0,
) -> Policy:
    """Load policy from checkpoint."""
    module_logger.info("Loading policy from %s", checkpoint_dir)
    dtype = getattr(torch, torch_dtype)

    key_mapping = {
        "images": {
            "head": "images_dict.head.rgb",
            "left_wrist": "images_dict.left.rgb",
            "right_wrist": "images_dict.right.rgb",
        },
        "state": STATE_KEY,
        "actions": ACTION_KEY,
        "prompt": "prompt",
    }

    policy = create_trained_policy(
        checkpoint_dir=checkpoint_dir,
        attn_implementation=attn_implementation,
        key_mapping=key_mapping,
        torch_dtype=dtype,
        denoise_num_steps=denoise_num_steps,
        cfg_beta=cfg_beta,
        rtc_delay=rtc_delay,
    )
    module_logger.info("Policy loaded successfully")
    return policy


def infer_trajectory(
    policy: Policy,
    trajectory_frames: list[dict],
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on all frames of a trajectory.

    Args:
        policy: Loaded policy for inference
        trajectory_frames: List of frame data dicts

    Returns:
        pred_actions: (num_frames, chunk_size, action_dim)
        gt_actions: (num_frames, chunk_size, action_dim)
    """
    pred_list = []
    gt_list = []

    for frame in tqdm(trajectory_frames, desc="Inferring frames", leave=False):
        raw_state = frame["raw_state"].numpy()
        raw_actions = frame["raw_actions"].numpy()

        # Build observation dict for policy (without raw_ keys)
        obs = {k: v for k, v in frame.items() if not k.startswith("raw_")}
        obs["state"] = raw_state.copy()

        # Run inference
        result = policy.infer(obs)
        pred_actions = result["actions"]

        pred_list.append(pred_actions)
        gt_list.append(raw_actions)

    return np.stack(pred_list), np.stack(gt_list)


def compute_body_part_losses(
    pred_actions: np.ndarray,
    gt_actions: np.ndarray,
    action_valid_dim: dict[str, list[int]],
    compare_steps: int = 1,
) -> dict[str, BodyPartLoss]:
    """Compute L1 loss per body part.

    Args:
        pred_actions: Predicted actions of shape (num_frames, chunk_size, action_dim)
        gt_actions: Ground truth actions of shape (num_frames, chunk_size, action_dim)
        action_valid_dim: Mapping from body part name to [start, end] dimension indices
        compare_steps: Number of future steps to compare

    Returns:
        Dictionary mapping body part name to BodyPartLoss
    """
    chunk_size = pred_actions.shape[1]
    actual_compare_steps = min(compare_steps, chunk_size)

    pred = pred_actions[:, :actual_compare_steps, :]
    gt = gt_actions[:, :actual_compare_steps, :]

    pred_flat = pred.reshape(-1, pred.shape[-1])
    gt_flat = gt.reshape(-1, gt.shape[-1])

    results = {}
    for part_name, dim_range in action_valid_dim.items():
        start, end = dim_range[0], dim_range[1]
        pred_part = pred_flat[:, start:end]
        gt_part = gt_flat[:, start:end]

        l1_diff = np.abs(pred_part - gt_part)
        l1_per_dim = l1_diff.mean(axis=0)
        l1_loss = l1_per_dim.mean()

        results[part_name] = BodyPartLoss(
            name=part_name,
            dim_range=(start, end),
            l1_loss=float(l1_loss),
            l1_per_dim=l1_per_dim,
        )

    return results


def compute_overall_loss(body_part_losses: dict[str, BodyPartLoss]) -> float:
    """Compute overall L1 loss across all body parts."""
    total_loss = 0.0
    total_dims = 0
    for loss in body_part_losses.values():
        num_dims = loss.dim_range[1] - loss.dim_range[0]
        total_loss += loss.l1_loss * num_dims
        total_dims += num_dims
    return total_loss / total_dims if total_dims > 0 else 0.0


def create_trajectory_visualization(
    pred_actions: np.ndarray,
    gt_actions: np.ndarray,
    body_part_losses: dict[str, BodyPartLoss],
    action_valid_dim: dict[str, list[int]],
    episode_idx: int,
    output_path: Path,
    compare_steps: int = 1,
) -> None:
    """Create visualization for a single trajectory."""
    body_part_order = [
        ["torso", "left_arm", "right_arm"],
        ["left_gripper", "right_gripper", "head"],
    ]

    body_part_order = [[bp for bp in row if bp in action_valid_dim] for row in body_part_order]
    body_part_order = [row for row in body_part_order if row]

    num_rows = len(body_part_order)
    max_cols = max(len(row) for row in body_part_order) if body_part_order else 1
    max_dims = max(
        (end - start for part in action_valid_dim.values() for start, end in [(part[0], part[1])]),
        default=1,
    )

    fig_height = 2 * max_dims * num_rows + 2
    fig = plt.figure(figsize=(6 * max_cols, fig_height))

    overall_loss = compute_overall_loss(body_part_losses)
    num_frames = pred_actions.shape[0]
    fig.suptitle(
        f"Trajectory {episode_idx} - Overall L1: {overall_loss:.4f} | Frames: {num_frames} | Compare Steps: {compare_steps}",
        fontsize=14,
        fontweight="bold",
    )

    time_steps = np.arange(num_frames)
    actual_compare_steps = min(compare_steps, pred_actions.shape[1])
    gt = gt_actions[:, 0, :]  # GT only uses current frame

    for row_idx, row_parts in enumerate(body_part_order):
        for col_idx, part_name in enumerate(row_parts):
            start, end = action_valid_dim[part_name]
            num_dims = end - start
            loss_info = body_part_losses[part_name]

            for dim_idx in range(num_dims):
                ax_idx = row_idx * max_cols * max_dims + col_idx * max_dims + dim_idx + 1
                if ax_idx > num_rows * max_cols * max_dims:
                    continue

                ax = fig.add_subplot(num_rows * max_dims, max_cols, ax_idx)

                global_dim = start + dim_idx
                gt_dim = gt[:, global_dim]

                ax.plot(time_steps, gt_dim, "b-", linewidth=1, alpha=0.8)

                # Plot each prediction step with decreasing alpha
                for step in range(actual_compare_steps):
                    pred_step = pred_actions[:, step, global_dim]
                    alpha = max(0.2, 0.8 - step * 0.1)
                    ax.plot(time_steps, pred_step, "r-", linewidth=1, alpha=alpha)

                dim_l1 = loss_info.l1_per_dim[dim_idx]
                if dim_idx == 0:
                    ax.set_title(f"{part_name} (L1: {loss_info.l1_loss:.4f})", fontsize=10)

                ax.set_ylabel(f"d{dim_idx}\n{dim_l1:.3f}", fontsize=8)
                ax.grid(True, alpha=0.3)
                ax.tick_params(labelsize=7)

                if dim_idx == num_dims - 1:
                    ax.set_xlabel("Frame", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    module_logger.info("Saved trajectory visualization to %s", output_path)


def create_summary_visualization(
    all_trajectory_losses: list[dict[str, BodyPartLoss]],
    episode_indices: list[int],
    output_path: Path,
) -> None:
    """Create summary bar chart comparing losses across trajectories."""
    if not all_trajectory_losses:
        return

    body_parts = list(all_trajectory_losses[0].keys())
    num_trajectories = len(all_trajectory_losses)

    _, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax1 = axes[0]
    x = np.arange(len(body_parts))
    width = 0.8 / max(num_trajectories, 1)

    for i, (traj_losses, ep_idx) in enumerate(zip(all_trajectory_losses, episode_indices)):
        losses = [traj_losses[bp].l1_loss for bp in body_parts]
        offset = (i - num_trajectories / 2 + 0.5) * width
        ax1.bar(x + offset, losses, width, label=f"Ep {ep_idx}")

    ax1.set_xlabel("Body Part")
    ax1.set_ylabel("L1 Loss")
    ax1.set_title("L1 Loss per Body Part")
    ax1.set_xticks(x)
    ax1.set_xticklabels(body_parts, rotation=45, ha="right")
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis="y")

    ax2 = axes[1]
    overall_losses = [compute_overall_loss(tl) for tl in all_trajectory_losses]
    ax2.bar(range(num_trajectories), overall_losses, color="steelblue")
    ax2.set_xlabel("Trajectory")
    ax2.set_ylabel("Overall L1 Loss")
    ax2.set_title("Overall L1 Loss per Trajectory")
    ax2.set_xticks(range(num_trajectories))
    ax2.set_xticklabels([f"Ep {i}" for i in episode_indices])
    ax2.grid(True, alpha=0.3, axis="y")

    if overall_losses:
        mean_loss = np.mean(overall_losses)
        ax2.axhline(y=mean_loss, color="r", linestyle="--", label=f"Mean: {mean_loss:.4f}")
        ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    module_logger.info("Saved summary visualization to %s", output_path)


def save_metrics(
    output_dir: Path,
    episode_idx: int,
    body_part_losses: dict[str, BodyPartLoss],
) -> None:
    """Save metrics for a single trajectory."""
    metrics = {
        "episode_idx": episode_idx,
        "overall_loss": compute_overall_loss(body_part_losses),
        "body_parts": {
            name: {
                "l1_loss": loss.l1_loss,
                "dim_range": list(loss.dim_range),
                "l1_per_dim": loss.l1_per_dim.tolist(),
            }
            for name, loss in body_part_losses.items()
        },
    }

    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)


def save_summary(
    output_dir: Path,
    checkpoint_name: str,
    episode_indices: list[int],
    all_trajectory_losses: list[dict[str, BodyPartLoss]],
) -> None:
    """Save summary metrics for all trajectories."""
    summary = {
        "checkpoint": checkpoint_name,
        "episodes": episode_indices,
        "overall_mean_loss": float(np.mean([compute_overall_loss(tl) for tl in all_trajectory_losses])),
        "per_trajectory": [
            {
                "episode_idx": ep_idx,
                "overall_loss": compute_overall_loss(tl),
                "body_parts": {
                    name: {"l1_loss": loss.l1_loss, "dim_range": list(loss.dim_range)}
                    for name, loss in tl.items()
                },
            }
            for ep_idx, tl in zip(episode_indices, all_trajectory_losses)
        ],
    }

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    module_logger.info("Saved summary to %s", summary_path)


def main(args: Args) -> None:
    """Main entry point for trajectory-level evaluation."""
    setup_logging(level="info")
    np.set_printoptions(precision=4)

    # Set seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    checkpoint_name = Path(args.checkpoint_dir).name
    result_dir = output_dir / checkpoint_name
    result_dir.mkdir(parents=True, exist_ok=True)

    # Load robot_datasets config
    if args.config_path:
        module_logger.info("Loading config from %s (override)", args.config_path)
        with open(args.config_path, "r") as f:
            cfgs = yaml.safe_load(f)
        robot_datasets_cfg = cfgs.get("robot_datasets", [])
    else:
        module_logger.info("Loading config from checkpoint")
        robot_datasets_cfg = load_config_from_checkpoint(args.checkpoint_dir)

    # Get lerobot dataset module
    data_config = DataConfig(**robot_datasets_cfg[0])
    lerobot_dataset = _resolve_lerobot_dataset(data_config.lerobot_version)

    # Load policy
    policy = load_policy(
        args.checkpoint_dir,
        args.attn_implementation,
        args.torch_dtype,
        args.denoise_num_steps,
        args.cfg_beta,
        args.rtc_delay,
    )

    # Get action_valid_dim from processor
    processor = policy._processor
    action_valid_dim = getattr(processor, "action_valid_dim", None)
    if action_valid_dim is None:
        module_logger.warning("Processor does not have action_valid_dim, using default")
        action_valid_dim = {
            "torso": [0, 9],
            "left_arm": [9, 18],
            "left_gripper": [18, 19],
            "right_arm": [19, 28],
            "right_gripper": [28, 29],
            "head": [29, 31],
        }

    module_logger.info("Action valid dimensions: %s", action_valid_dim)

    # Get episode indices
    if args.episode_indices:
        episode_indices = args.episode_indices
        module_logger.info("Using specified episode indices: %s", episode_indices)
    else:
        total_episodes = get_total_episodes(robot_datasets_cfg)
        module_logger.info("Total episodes in first repo: %d", total_episodes)

        rng = np.random.RandomState(args.seed)
        num_to_sample = min(args.num_trajectories, total_episodes)
        episode_indices = sorted(rng.choice(total_episodes, size=num_to_sample, replace=False).tolist())
        module_logger.info("Sampled episode indices: %s", episode_indices)

    # Create dataset with selected episodes
    module_logger.info("Creating dataset with selected episodes...")
    dataset = create_inference_dataset(robot_datasets_cfg, episode_indices, lerobot_dataset)
    module_logger.info("Dataset created with %d frames", len(dataset))

    # Process dataset by iterating through frames and detecting episode boundaries
    all_trajectory_losses = []
    current_episode_frames = []
    processed_episodes = []

    module_logger.info("Processing frames...")
    for idx in tqdm(range(len(dataset)), desc="Processing frames"):
        item = dataset[idx]

        # Get episode metadata
        ep_idx = int(item["episode_index"])
        frame_index = int(item["frame_index"])
        episode_length = int(item["episode_length"])

        # Save raw data before transform
        raw_state = item.get(STATE_KEY)
        raw_actions = item.get(ACTION_KEY)

        if raw_state is None or raw_actions is None:
            module_logger.warning("Frame %d missing state or actions, skipping", idx)
            continue

        raw_data = {
            "raw_state": raw_state.clone() if isinstance(raw_state, torch.Tensor) else torch.from_numpy(np.array(raw_state)),
            "raw_actions": raw_actions.clone() if isinstance(raw_actions, torch.Tensor) else torch.from_numpy(np.array(raw_actions)),
        }

        # Apply transform
        item["dataset_name"] = data_config.dataset_name
        transformed_item = processor.input_transforms(item)
        transformed_item.update(raw_data)

        # Check stride
        if frame_index % args.sample_stride != 0 and frame_index != episode_length - 1:
            # Skip this frame unless it's the last frame
            if frame_index == episode_length - 1:
                pass  # Always include last frame
            else:
                continue

        current_episode_frames.append(transformed_item)

        # Check if this is the last frame of the episode
        if frame_index == episode_length - 1:
            if len(current_episode_frames) > 0:
                module_logger.info(
                    "Processing episode %d: %d frames (stride=%d)",
                    ep_idx,
                    len(current_episode_frames),
                    args.sample_stride,
                )

                # Run inference on this episode
                pred_actions, gt_actions = infer_trajectory(policy, current_episode_frames)
                module_logger.info(
                    "Inference complete: pred shape %s, gt shape %s",
                    pred_actions.shape,
                    gt_actions.shape,
                )

                # Compute losses
                body_part_losses = compute_body_part_losses(
                    pred_actions,
                    gt_actions,
                    action_valid_dim,
                    args.compare_steps,
                )

                overall_loss = compute_overall_loss(body_part_losses)
                module_logger.info("Episode %d overall L1 loss: %.4f", ep_idx, overall_loss)
                for part_name, loss in body_part_losses.items():
                    module_logger.info("  %s: L1=%.4f", part_name, loss.l1_loss)

                all_trajectory_losses.append(body_part_losses)
                processed_episodes.append(ep_idx)

                # Create episode output directory and save results
                ep_output_dir = result_dir / f"episode_{ep_idx:04d}"
                ep_output_dir.mkdir(exist_ok=True)

                create_trajectory_visualization(
                    pred_actions,
                    gt_actions,
                    body_part_losses,
                    action_valid_dim,
                    ep_idx,
                    ep_output_dir / f"trajectory.{args.output_format}",
                    args.compare_steps,
                )

                save_metrics(ep_output_dir, ep_idx, body_part_losses)

            # Reset for next episode
            current_episode_frames = []

    # Create summary visualization
    if all_trajectory_losses:
        create_summary_visualization(
            all_trajectory_losses,
            processed_episodes,
            result_dir / f"summary.{args.output_format}",
        )

        save_summary(result_dir, checkpoint_name, processed_episodes, all_trajectory_losses)

        mean_loss = np.mean([compute_overall_loss(tl) for tl in all_trajectory_losses])
        module_logger.info("=" * 50)
        module_logger.info("Evaluation complete!")
        module_logger.info("Processed %d episodes", len(processed_episodes))
        module_logger.info("Overall mean L1 loss: %.4f", mean_loss)
        module_logger.info("Results saved to: %s", result_dir)
    else:
        module_logger.warning("No episodes were processed!")


if __name__ == "__main__":
    setup_logging(level="info")
    main(tyro.cli(Args))
