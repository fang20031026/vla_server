"""
Compute per-frame reward and write them back to the LeRobot dataset.

This script computes reward for each frame based on frame_index and episode_length
(coarse task) or sub_task_index (fine task), and writes the computed rewards
back to the original dataset with the key `reward`.

It updates:
1) meta/info.json: add/update `reward` feature
2) data/chunk-xxx/episode_xxxxxx.parquet: add/replace `reward` column
"""

import dataclasses
import json
import logging
from pathlib import Path
from typing import List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tyro
import yaml
from tqdm import tqdm
from transformers import HfArgumentParser

from src.datasets.dataset import _resolve_lerobot_dataset
from src.trainer import CustomTrainingArguments, DataArguments, ModelArguments
from src.utils.logging import setup_logging


@dataclasses.dataclass
class Args:
    """Arguments for the compute_rewards script."""

    config_path: str
    """Path to the training configuration YAML file."""

    use_coarse_task: bool = True
    """Use coarse task mode for reward computation."""


def compute_rewards(
    dataset_root: Path,
    repo_id: str,
    use_coarse_task: bool,
    lerobot_version: str,
) -> np.ndarray:
    """Compute reward for each frame in the dataset.

    Args:
        dataset_root: Root directory of the dataset.
        repo_id: Repository ID of the dataset.
        use_coarse_task: Whether to use coarse task mode.
        lerobot_version: LeRobot dataset version (v16 or v20).

    Returns:
        Array of rewards for each frame.
    """
    dataset_path = dataset_root / repo_id

    lerobot_module = _resolve_lerobot_dataset(lerobot_version)
    dataset_meta = lerobot_module.LeRobotDatasetMetadata(
        "lerobot_dataset",
        root=dataset_path,
        local_files_only=True,
    )

    total_episodes = dataset_meta.total_episodes
    rewards: List[float] = []

    # Load info.json to get chunks_size
    meta_path = dataset_path / "meta" / "info.json"
    with open(meta_path, "r") as f:
        info = json.load(f)
    chunks_size = info.get("chunks_size", 1000)

    logging.info(f"Computing rewards for {total_episodes} episodes (use_coarse_task={use_coarse_task})...")

    for episode_idx in tqdm(range(total_episodes), desc="Computing rewards"):
        episode_length = dataset_meta.episodes[episode_idx]["length"]

        if use_coarse_task:
            # coarse task: reward = frame_index - episode_length + 1
            for frame_idx in range(episode_length):
                reward = frame_idx - episode_length + 1
                rewards.append(float(reward))
        else:
            # fine task: reward = -sub_task_index[1]
            chunk_idx = episode_idx // chunks_size
            parquet_file = (
                dataset_path / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{episode_idx:06d}.parquet"
            )

            if not parquet_file.exists():
                logging.warning(f"Parquet file not found: {parquet_file}, using coarse task fallback")
                for frame_idx in range(episode_length):
                    reward = frame_idx - episode_length + 1
                    rewards.append(float(reward))
                continue

            table = pq.read_table(parquet_file)

            if "sub_task_index" not in table.column_names:
                logging.warning(f"sub_task_index not found in {parquet_file}, using coarse task fallback")
                for frame_idx in range(episode_length):
                    reward = frame_idx - episode_length + 1
                    rewards.append(float(reward))
                continue

            sub_task_indices = table["sub_task_index"].to_pylist()
            for sub_task_index in sub_task_indices:
                # sub_task_index is [start_offset, remaining_frames]
                reward = -sub_task_index[1]
                rewards.append(float(reward))

    return np.array(rewards, dtype=np.float32)


def write_rewards_to_dataset(
    dataset_root: Path,
    repo_id: str,
    rewards: np.ndarray,
    lerobot_version: str,
) -> None:
    """Write computed rewards back to the LeRobot dataset under the key `reward`.

    Args:
        dataset_root: Root directory of the dataset.
        repo_id: Repository ID of the dataset.
        rewards: Array of rewards for each frame.
        lerobot_version: LeRobot dataset version (v16 or v20).
    """
    dataset_path = dataset_root / repo_id
    meta_path = dataset_path / "meta" / "info.json"

    if not meta_path.exists():
        raise FileNotFoundError(f"info.json not found: {meta_path}")

    logging.info(f"Updating {meta_path} ...")
    with open(meta_path, "r") as f:
        info = json.load(f)

    desired_feature = {"dtype": "float32", "shape": [1], "names": "reward"}
    existing_feature = info.get("features", {}).get("reward")
    if existing_feature != desired_feature:
        info.setdefault("features", {})["reward"] = desired_feature
        with open(meta_path, "w") as f:
            json.dump(info, f, indent=4)
        if existing_feature is None:
            logging.info("Added 'reward' feature to info.json")
        else:
            logging.info("Updated 'reward' feature in info.json")
    else:
        logging.info("'reward' feature already exists in info.json")

    lerobot_module = _resolve_lerobot_dataset(lerobot_version)
    dataset_meta = lerobot_module.LeRobotDatasetMetadata(
        "lerobot_dataset",
        root=dataset_path,
        local_files_only=True,
    )

    total_episodes = dataset_meta.total_episodes
    chunks_size = info.get("chunks_size", 1000)
    start_idx = 0

    logging.info(f"Writing rewards to {total_episodes} episodes ...")
    for episode_idx in tqdm(range(total_episodes), desc="Writing rewards"):
        episode_length = dataset_meta.episodes[episode_idx]["length"]
        end_idx = start_idx + episode_length
        episode_rewards = rewards[start_idx:end_idx]
        start_idx = end_idx

        chunk_idx = episode_idx // chunks_size
        parquet_file = (
            dataset_path / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{episode_idx:06d}.parquet"
        )

        if not parquet_file.exists():
            logging.warning(f"Parquet file not found: {parquet_file}, skipping...")
            continue

        table = pq.read_table(parquet_file)

        reward_array = pa.array(episode_rewards, type=pa.float32())
        if "reward" in table.column_names:
            reward_idx = table.column_names.index("reward")
            table = table.set_column(reward_idx, "reward", reward_array)
        else:
            table = table.append_column("reward", reward_array)

        pq.write_table(table, parquet_file)

    if start_idx != len(rewards):
        logging.warning(
            f"Episode metadata consumed {start_idx} frames, but rewards has {len(rewards)}; "
            "dataset metadata may not match dataset iteration order."
        )

    logging.info(
        "Successfully wrote rewards to dataset; "
        f"mean={rewards.mean():.4f}, std={rewards.std():.4f}, "
        f"min={rewards.min():.4f}, max={rewards.max():.4f}"
    )


def main(args: Args) -> None:
    config_path = Path(args.config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)
        cfgs["deepspeed"] = None

    parser = HfArgumentParser((DataArguments, ModelArguments, CustomTrainingArguments))
    data_args, _, _ = parser.parse_dict(cfgs)

    for robot_dataset in data_args.robot_datasets:
        dataset_name = robot_dataset["dataset_name"]
        dataset_root = Path(robot_dataset["dataset_root"])
        lerobot_version = robot_dataset.get("lerobot_version", "v20")

        repo_id_list: List[str] = []
        for item in robot_dataset["repo_id_list"]:
            if isinstance(item, list):
                repo_id_list.append(item[0])
            else:
                repo_id_list.append(item)

        for repo_id in repo_id_list:
            logging.info(f"\n{'='*60}")
            logging.info(f"Processing: {dataset_name} / {repo_id}")
            logging.info(f"{'='*60}")

            rewards = compute_rewards(
                dataset_root=dataset_root,
                repo_id=repo_id,
                use_coarse_task=args.use_coarse_task,
                lerobot_version=lerobot_version,
            )

            write_rewards_to_dataset(
                dataset_root=dataset_root,
                repo_id=repo_id,
                rewards=rewards,
                lerobot_version=lerobot_version,
            )

            logging.info(f"Completed processing {repo_id}")


if __name__ == "__main__":
    setup_logging(level="info")
    main(tyro.cli(Args))
