"""
Compute N-step advantages from precomputed values stored in a LeRobot dataset.

This script is a "fast" alternative to tools/compute_advantages.py:
- It does NOT load a value model or processor.
- It reads per-frame value estimates directly from dataset parquet files (default key: `value`).
- It computes N-step advantages with the same formula and reward shaping as compute_advantages.py.
- It writes the result back into the original dataset under key `advantage`.

Formula:
    A(o_t) = [R_{t:t+N} + V(o_{t+N})] - V(o_t)

Reward shaping (same as compute_advantages.py):
    - each step: -1
    - terminal step: success -> 0, failure -> -max_episode_length
    - normalized reward: reward / max_episode_length

Notes:
    - `value` is assumed to be the normalized value in [-1, 0] (as written by tools/compute_values.py).
    - For frames near episode end, the future index is clamped to the last frame and bootstrap is disabled.
"""

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    """Arguments for the compute_advantages_fast script."""
    # Path to the training configuration YAML file.
    config_path: str
    # N-step for advantage calculation.
    n_step: int = 32
    # Dataset key where per-frame values are stored.
    value_key: str = "value"
    # Output directory for statistics JSON (default: <normalization_base_path>/<config_name>).
    output_dir: Optional[str] = None
    # Whether to compute and save statistics JSON (may use extra memory).
    save_statistics: bool = True


def _extract_repo_ids(robot_dataset: Dict[str, Any]) -> List[str]:
    repo_id_list: List[str] = []
    for item in robot_dataset["repo_id_list"]:
        if isinstance(item, list):
            repo_id_list.append(item[0])
        else:
            repo_id_list.append(item)
    return repo_id_list


def _ensure_feature(info: Dict[str, Any], key: str, *, dtype: str, shape: List[int], names: str) -> bool:
    """Ensure info['features'][key] matches desired schema. Returns True if updated."""
    desired = {"dtype": dtype, "shape": shape, "names": names}
    features = info.setdefault("features", {})
    if features.get(key) != desired:
        features[key] = desired
        return True
    return False


def _column_to_float32_numpy(column: pa.ChunkedArray) -> np.ndarray:
    col = column.combine_chunks()
    if pa.types.is_list(col.type) or pa.types.is_fixed_size_list(col.type):
        out = np.empty(len(col), dtype=np.float32)
        for idx, item in enumerate(col.to_pylist()):
            if item is None:
                out[idx] = np.nan
            elif isinstance(item, list) and len(item) > 0 and item[0] is not None:
                out[idx] = np.float32(item[0])
            else:
                out[idx] = np.nan
        return out
    arr = col.to_numpy(zero_copy_only=False)
    return np.asarray(arr, dtype=np.float32)


def _infer_episode_success(table: pa.Table, dataset_meta, episode_idx: int) -> float:
    if "is_episode_success" in table.column_names:
        success_arr = _column_to_float32_numpy(table["is_episode_success"])
        if len(success_arr) > 0 and not np.isnan(success_arr[-1]):
            return float(success_arr[-1])

    # Best-effort from metadata
    episode_meta = dataset_meta.episodes[episode_idx]
    for key in ("is_episode_success", "success", "is_success"):
        if key in episode_meta:
            try:
                return float(episode_meta[key])
            except Exception:
                continue

    return 1.0


def _compute_episode_advantages(
    values: np.ndarray,
    n_step: int,
    max_episode_length: int,
    is_episode_success: float,
) -> np.ndarray:
    if max_episode_length <= 0:
        raise ValueError(f"max_episode_length must be > 0, got {max_episode_length}")

    episode_length = int(values.shape[0])
    t = np.arange(episode_length, dtype=np.int32)
    end = episode_length - 1
    future = np.minimum(t + int(n_step), end)

    is_episode_end = (future == end).astype(np.float32)
    reward_t_n = (t - future).astype(np.float32) + is_episode_end * (float(is_episode_success) - 1.0) * float(
        max_episode_length
    )
    normalized_reward_t_n = reward_t_n / float(max_episode_length)

    v_t = values.astype(np.float32, copy=False)
    v_future = v_t[future]
    bootstrap = v_future * (1.0 - is_episode_end)

    advantages = normalized_reward_t_n + bootstrap - v_t
    return advantages.astype(np.float32, copy=False)


def _compute_max_episode_length_for_dataset(dataset_root: Path, repo_ids: List[str], lerobot_version: str) -> int:
    lerobot_module = _resolve_lerobot_dataset(lerobot_version)
    max_len = 0
    for repo_id in repo_ids:
        dataset_path = dataset_root / repo_id
        dataset_meta = lerobot_module.LeRobotDatasetMetadata(
            "lerobot_dataset",
            root=dataset_path,
            local_files_only=True,
        )
        if dataset_meta.total_episodes <= 0:
            continue
        repo_max = max(int(ep["length"]) for ep in dataset_meta.episodes)
        max_len = max(max_len, repo_max)
    if max_len <= 0:
        raise ValueError(f"Failed to determine max_episode_length for {dataset_root} with repo_ids={repo_ids}")
    return max_len


def _compute_and_write_advantages_for_repo(
    *,
    dataset_root: Path,
    repo_id: str,
    lerobot_version: str,
    n_step: int,
    value_key: str,
    max_episode_length: int,
    save_statistics: bool,
) -> Optional[np.ndarray]:
    dataset_path = dataset_root / repo_id
    meta_path = dataset_path / "meta" / "info.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"info.json not found: {meta_path}")

    with open(meta_path, "r") as f:
        info = json.load(f)

    updated = _ensure_feature(info, "advantage", dtype="float32", shape=[1], names="advantage")
    if updated:
        with open(meta_path, "w") as f:
            json.dump(info, f, indent=4)
        logging.info("Added/updated 'advantage' feature in info.json")

    chunks_size = int(info.get("chunks_size", 1000))

    lerobot_module = _resolve_lerobot_dataset(lerobot_version)
    dataset_meta = lerobot_module.LeRobotDatasetMetadata(
        "lerobot_dataset",
        root=dataset_path,
        local_files_only=True,
    )

    total_episodes = dataset_meta.total_episodes
    if total_episodes <= 0:
        logging.warning(f"No episodes found for {repo_id}")
        return None

    collected: List[np.ndarray] = []

    for episode_idx in tqdm(range(total_episodes), desc=f"Computing advantages ({repo_id})"):
        chunk_idx = episode_idx // chunks_size
        parquet_file = dataset_path / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{episode_idx:06d}.parquet"
        if not parquet_file.exists():
            logging.warning(f"Parquet file not found: {parquet_file}, skipping...")
            continue

        table = pq.read_table(parquet_file)
        if value_key not in table.column_names:
            raise ValueError(
                f"Value column '{value_key}' not found in {parquet_file}. "
                "Please run tools/compute_values.py first."
            )

        values = _column_to_float32_numpy(table[value_key])
        if values.shape[0] != table.num_rows:
            raise ValueError(
                f"Row count mismatch for {parquet_file}: table rows={table.num_rows}, "
                f"but '{value_key}' has {values.shape[0]} rows."
            )

        is_episode_success = _infer_episode_success(table, dataset_meta, episode_idx)
        advantages = _compute_episode_advantages(
            values=values,
            n_step=n_step,
            max_episode_length=max_episode_length,
            is_episode_success=is_episode_success,
        )

        advantage_array = pa.array(advantages, type=pa.float32())
        if "advantage" in table.column_names:
            adv_idx = table.column_names.index("advantage")
            table = table.set_column(adv_idx, "advantage", advantage_array)
        else:
            table = table.append_column("advantage", advantage_array)

        pq.write_table(table, parquet_file)

        if save_statistics:
            collected.append(advantages)

    if not save_statistics:
        return None

    if not collected:
        return None

    return np.concatenate(collected, axis=0)


def main(args: Args) -> None:
    config_path = Path(args.config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)
        cfgs["deepspeed"] = None

    parser = HfArgumentParser((DataArguments, ModelArguments, CustomTrainingArguments))
    data_args, model_args, _ = parser.parse_dict(cfgs)

    task_name = config_path.stem

    output_dir: Optional[Path]
    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
    else:
        norm_base = (model_args.processor_kwargs or {}).get("normalization_base_path")
        if norm_base:
            base_path = Path(norm_base)
            output_dir = base_path if base_path.name == task_name else (base_path / task_name)
        else:
            output_dir = None

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_json_path = output_dir / "advantage_statistics.json"
        per_repo_json_path = output_dir / "per_repo_advantage_statistics.json"
    else:
        output_json_path = None
        per_repo_json_path = None

    all_statistics: Dict[str, Any] = {}
    per_repo_statistics: Dict[str, Any] = {}

    for robot_dataset in data_args.robot_datasets:
        dataset_name = robot_dataset["dataset_name"]
        dataset_root = Path(robot_dataset["dataset_root"])
        lerobot_version = robot_dataset["lerobot_version"]

        repo_ids = _extract_repo_ids(robot_dataset)

        max_episode_length = _compute_max_episode_length_for_dataset(dataset_root, repo_ids, lerobot_version)
        logging.info(f"[{dataset_name}] max_episode_length={max_episode_length} (computed from metadata)")

        all_advantages_for_dataset: List[np.ndarray] = []

        for repo_id in repo_ids:
            logging.info(f"\n{'='*60}")
            logging.info(f"Processing: {dataset_name} / {repo_id}")
            logging.info(f"{'='*60}")

            repo_advantages = _compute_and_write_advantages_for_repo(
                dataset_root=dataset_root,
                repo_id=repo_id,
                lerobot_version=lerobot_version,
                n_step=args.n_step,
                value_key=args.value_key,
                max_episode_length=max_episode_length,
                save_statistics=args.save_statistics,
            )

            if repo_advantages is not None:
                all_advantages_for_dataset.append(repo_advantages)

                percentiles_to_compute = list(range(0, 101, 5))
                repo_percentile_values = np.percentile(repo_advantages, percentiles_to_compute)
                repo_key = f"{dataset_name}/{repo_id}"
                repo_stats = {
                    "dataset_name": dataset_name,
                    "repo_id": repo_id,
                    "total_frames": int(len(repo_advantages)),
                    "mean": float(repo_advantages.mean()),
                    "std": float(repo_advantages.std()),
                    "percentiles": {
                        f"{p}": float(v) for p, v in zip(percentiles_to_compute, repo_percentile_values)
                    },
                }
                per_repo_statistics[repo_key] = repo_stats

                if per_repo_json_path is not None:
                    if per_repo_json_path.exists():
                        with open(per_repo_json_path, "r") as f:
                            existing_stats = json.load(f)
                    else:
                        existing_stats = {}
                    existing_stats[repo_key] = repo_stats
                    with open(per_repo_json_path, "w") as f:
                        json.dump(existing_stats, f, indent=4)

                logging.info(
                    f"Repo advantage stats: mean={repo_advantages.mean():.6f}, std={repo_advantages.std():.6f}, "
                    f"min={repo_advantages.min():.6f}, max={repo_advantages.max():.6f}"
                )

        if args.save_statistics and all_advantages_for_dataset:
            all_advantages_array = (
                all_advantages_for_dataset[0]
                if len(all_advantages_for_dataset) == 1
                else np.concatenate(all_advantages_for_dataset, axis=0)
            )

            all_percentiles = list(range(101))
            all_percentile_values = np.percentile(all_advantages_array, all_percentiles)
            dataset_stats = {
                "total_frames": int(len(all_advantages_array)),
                "mean": float(all_advantages_array.mean()),
                "std": float(all_advantages_array.std()),
                "percentiles": {f"{p}": float(v) for p, v in zip(all_percentiles, all_percentile_values)},
                "repo_ids": robot_dataset["repo_id_list"],
            }
            all_statistics[dataset_name] = dataset_stats

            display_percentiles = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
            logging.info(f"\n{'='*60}")
            logging.info(f"Advantage Statistics for {dataset_name}")
            logging.info(f"{'='*60}")
            logging.info(f"Total frames: {len(all_advantages_array)}")
            logging.info(f"Mean: {all_advantages_array.mean():.6f}")
            logging.info(f"Std:  {all_advantages_array.std():.6f}")
            logging.info("\nPercentiles:")
            for p in display_percentiles:
                v = all_percentile_values[p]
                if p == 0:
                    logging.info(f"  Min:  {v:.6f}")
                elif p == 100:
                    logging.info(f"  Max:  {v:.6f}")
                else:
                    logging.info(f"  {p:3d}%: {v:.6f}")
            logging.info(f"{'='*60}\n")

    if args.save_statistics and output_json_path is not None and all_statistics:
        with open(output_json_path, "w") as f:
            json.dump(all_statistics, f, indent=4)
        logging.info(f"Saved advantage statistics to {output_json_path}")


if __name__ == "__main__":
    setup_logging(level="info")
    main(tyro.cli(Args))
