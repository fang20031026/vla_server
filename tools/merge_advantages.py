#!/usr/bin/env python3
"""
Merge pre-computed advantages from LeRobot datasets to generate statistics.

This script reads advantage values that have already been computed and saved in
the parquet files, then generates:
1. advantage_statistics.json: Per-dataset statistics
2. per_repo_advantage_statistics.json: Per-repo statistics

Usage:
    python tools/merge_advantages.py \
        --config_path configs/train/example.yaml \
        --output_dir /path/to/output
"""

import yaml
import json
import tyro
import logging
import numpy as np
import dataclasses
import pyarrow.parquet as pq

from pathlib import Path
from tqdm import tqdm
from typing import Dict, Any, Optional
from transformers import HfArgumentParser

from src.datasets.dataset import _resolve_lerobot_dataset
from src.utils import WarningFilter
from src.trainer import CustomTrainingArguments, DataArguments, ModelArguments

logging.getLogger().addFilter(WarningFilter())


@dataclasses.dataclass
class Args:
    """Arguments for the merge_advantages script."""
    # Path to the training configuration YAML file.
    config_path: str
    # Output directory for statistics files (if not specified, use normalization_base_path from config)
    output_dir: Optional[str] = None


def load_advantages_from_dataset(dataset_root: Path, repo_id: str, lerobot_version: str = 'v20') -> np.ndarray:
    """
    Load pre-computed advantages from a LeRobot dataset.

    Args:
        dataset_root: Root directory of the dataset
        repo_id: Repository ID
        lerobot_version: LeRobot dataset version ('v16' or 'v20')

    Returns:
        Numpy array of advantages for all frames in the dataset
    """
    dataset_path = dataset_root / repo_id
    meta_path = dataset_path / "meta" / "info.json"

    if not meta_path.exists():
        raise FileNotFoundError(f"info.json not found: {meta_path}")

    # Load dataset metadata
    with open(meta_path, 'r') as f:
        info = json.load(f)

    # Check if advantage feature exists
    if 'advantage' not in info['features']:
        raise ValueError(f"Dataset {repo_id} does not have advantage feature. "
                        f"Please run compute_advantages.py first.")

    # Get dataset metadata to iterate over episodes
    lerobot_module = _resolve_lerobot_dataset(lerobot_version)
    dataset_meta = lerobot_module.LeRobotDatasetMetadata(
        "lerobot_dataset",
        root=dataset_path,
        local_files_only=True
    )

    total_episodes = dataset_meta.total_episodes
    all_advantages = []

    logging.info(f"Loading advantages from {total_episodes} episodes in {repo_id}...")

    # Read advantages from each episode parquet file
    for episode_idx in tqdm(range(total_episodes), desc=f"Loading {repo_id}"):
        # Find which chunk this episode belongs to
        chunk_idx = episode_idx // info['chunks_size']

        # Construct parquet file path
        parquet_file = dataset_path / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{episode_idx:06d}.parquet"

        if not parquet_file.exists():
            logging.warning(f"Parquet file not found: {parquet_file}, skipping...")
            continue

        # Read parquet file
        table = pq.read_table(parquet_file)

        # Check if advantage column exists
        if 'advantage' not in table.column_names:
            raise ValueError(f"Episode {episode_idx} in {repo_id} does not have advantage column")

        # Extract advantage values
        episode_advantages = table.column('advantage').to_numpy()
        all_advantages.extend(episode_advantages.flatten().tolist())

    return np.array(all_advantages, dtype=np.float32)


def compute_statistics(advantages: np.ndarray) -> Dict[str, Any]:
    """
    Compute statistics for advantage values.

    Args:
        advantages: Numpy array of advantage values

    Returns:
        Dictionary containing mean, std, and percentiles
    """
    # Compute all percentiles (0-100)
    all_percentiles = list(range(101))  # 0, 1, 2, ..., 100
    all_percentile_values = np.percentile(advantages, all_percentiles)

    stats = {
        "total_frames": int(len(advantages)),
        "mean": float(advantages.mean()),
        "std": float(advantages.std()),
        "percentiles": {
            f"{p}": float(v)
            for p, v in zip(all_percentiles, all_percentile_values)
        }
    }

    return stats


def main(args: Args) -> None:
    config_path = Path(args.config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # Load config
    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)
        cfgs['deepspeed'] = None

    parser = HfArgumentParser((DataArguments, ModelArguments, CustomTrainingArguments))
    data_args, _, _ = parser.parse_dict(cfgs)

    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        # Try to get from processor_kwargs
        if 'processor_kwargs' in cfgs and 'normalization_base_path' in cfgs['processor_kwargs']:
            output_dir = Path(cfgs['processor_kwargs']['normalization_base_path'])
        else:
            raise ValueError("output_dir not specified and normalization_base_path not found in config")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_json_path = output_dir / "advantage_statistics.json"
    per_repo_json_path = output_dir / "per_repo_advantage_statistics.json"

    # Dictionary to store statistics
    all_statistics = {}
    per_repo_statistics = {}

    # Process each robot dataset
    for robot_dataset in data_args.robot_datasets:
        dataset_name = robot_dataset['dataset_name']
        dataset_root = Path(robot_dataset['dataset_root'])
        lerobot_version = robot_dataset.get('lerobot_version', 'v20')

        # Collect all advantages for this robot_dataset
        all_advantages_for_dataset = []

        # Extract repo_id_list from nested format
        repo_id_list = []
        for item in robot_dataset['repo_id_list']:
            if isinstance(item, list):
                repo_id_list.append(item[0])
            else:
                repo_id_list.append(item)

        logging.info(f"\n{'='*60}")
        logging.info(f"Processing dataset: {dataset_name}")
        logging.info(f"{'='*60}")

        # Process each repo_id
        for repo_id in repo_id_list:
            logging.info(f"\nProcessing repo: {repo_id}")

            try:
                # Load pre-computed advantages from parquet files
                advantages = load_advantages_from_dataset(
                    dataset_root=dataset_root,
                    repo_id=repo_id,
                    lerobot_version=lerobot_version
                )

                # Collect for dataset-level statistics
                all_advantages_for_dataset.extend(advantages.tolist())

                # Compute per-repo statistics with granular percentiles (0, 5, 10, ..., 100)
                percentiles_to_compute = list(range(0, 101, 5))  # 0, 5, 10, 15, ..., 95, 100
                repo_percentile_values = np.percentile(advantages, percentiles_to_compute)

                repo_key = f"{dataset_name}/{repo_id}"
                repo_stats = {
                    "dataset_name": dataset_name,
                    "repo_id": repo_id,
                    "total_frames": int(len(advantages)),
                    "mean": float(advantages.mean()),
                    "std": float(advantages.std()),
                    "percentiles": {
                        f"{p}": float(v)
                        for p, v in zip(percentiles_to_compute, repo_percentile_values)
                    }
                }
                per_repo_statistics[repo_key] = repo_stats

                # Log per-repo statistics
                logging.info(f"  Total frames: {len(advantages)}")
                logging.info(f"  Mean: {advantages.mean():.6f}")
                logging.info(f"  Std:  {advantages.std():.6f}")
                logging.info(f"  Percentiles: Min={repo_percentile_values[0]:.6f}, "
                            f"25%={np.percentile(advantages, 25):.6f}, "
                            f"50%={np.percentile(advantages, 50):.6f}, "
                            f"75%={np.percentile(advantages, 75):.6f}, "
                            f"Max={repo_percentile_values[-1]:.6f}")

            except Exception as e:
                logging.error(f"Failed to process {repo_id}: {e}")
                continue

        # Compute dataset-level statistics
        if all_advantages_for_dataset:
            all_advantages_array = np.array(all_advantages_for_dataset)
            dataset_stats = compute_statistics(all_advantages_array)
            dataset_stats['repo_ids'] = robot_dataset['repo_id_list']
            all_statistics[dataset_name] = dataset_stats

            # Log dataset statistics
            display_percentiles = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
            percentiles = dataset_stats['percentiles']

            logging.info(f"\n{'='*60}")
            logging.info(f"Dataset Statistics for {dataset_name}")
            logging.info(f"{'='*60}")
            logging.info(f"Total frames: {dataset_stats['total_frames']}")
            logging.info(f"Mean: {dataset_stats['mean']:.6f}")
            logging.info(f"Std:  {dataset_stats['std']:.6f}")
            logging.info(f"\nPercentiles:")
            for p in display_percentiles:
                v = percentiles[str(p)]
                if p == 0:
                    logging.info(f"  Min:  {v:.6f}")
                elif p == 100:
                    logging.info(f"  Max:  {v:.6f}")
                else:
                    logging.info(f"  {p:3d}%: {v:.6f}")
            logging.info(f"{'='*60}\n")

    # Save statistics to JSON files
    if all_statistics:
        with open(output_json_path, 'w') as f:
            json.dump(all_statistics, f, indent=4)
        logging.info(f"\nSaved dataset statistics to {output_json_path}")

    if per_repo_statistics:
        with open(per_repo_json_path, 'w') as f:
            json.dump(per_repo_statistics, f, indent=4)
        logging.info(f"Saved per-repo statistics to {per_repo_json_path}")

    logging.info(f"\n{'='*60}")
    logging.info(f"Summary")
    logging.info(f"{'='*60}")
    logging.info(f"Total datasets processed: {len(all_statistics)}")
    logging.info(f"Total repos processed: {len(per_repo_statistics)}")
    logging.info(f"Output directory: {output_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
