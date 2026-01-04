#!/usr/bin/env python3
"""
Fast version: Compute action tokens for entire dataset first, then write to parquet.

This script processes each repo_id separately:
1. Load all frames for a single repo_id
2. Tokenize all actions in batched manner
3. Write all tokens to parquet files at once

This approach is faster than the original because:
- Reduces I/O overhead by batching writes per repo_id
- Uses prefetching and pinned memory for efficient data loading
- Avoids per-frame flush operations
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoConfig, AutoProcessor

from src.datasets import VlaDataset
from src.datasets.dataset import _resolve_lerobot_dataset
from src.models import ensure_model_registered
from src.trainer import create_processor
from src.utils.logging import setup_logging

NUM_DCT_TOKENS = 2048
NUM_LOC_TOKENS = 1024
NUM_SEG_TOKENS = 128
NUM_DCT_PAD_TOKENS = 32
GEMMA_TOKENIZER_SIZE = 256_000
PALIGEMMA_TOKENIZER_SIZE = GEMMA_TOKENIZER_SIZE + NUM_LOC_TOKENS + NUM_SEG_TOKENS
PAD_LOC_SEG_TOKEN_RANGE = (
    PALIGEMMA_TOKENIZER_SIZE - (NUM_SEG_TOKENS + NUM_LOC_TOKENS + NUM_DCT_PAD_TOKENS),
    PALIGEMMA_TOKENIZER_SIZE,
)
DCT_TOKEN_RANGE = (PAD_LOC_SEG_TOKEN_RANGE[0] - NUM_DCT_TOKENS, PAD_LOC_SEG_TOKEN_RANGE[0])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--output_key", type=str, default="action_token")
    parser.add_argument("--tokenizer_name_or_path", type=str, default="physical-intelligence/fast")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=8)
    return parser.parse_args()


def _resolve_config_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


def _resolve_path(value: str, *, repo_root: Path, config_dir: Path) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    candidate = (repo_root / p).resolve()
    if candidate.exists():
        return candidate
    return (config_dir / p).resolve()


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise TypeError(f"Config file must be a dict: {path}")
    return cfg


def _normalize_processor_kwargs(
    processor_kwargs: dict[str, Any],
    *,
    task_name: str,
    repo_root: Path,
    config_dir: Path,
) -> dict[str, Any]:
    normalized = dict(processor_kwargs)
    normalized.setdefault("phase", "train")

    base_value = normalized.get("normalization_base_path")
    base_path = repo_root / "assets" if base_value is None else _resolve_path(str(base_value), repo_root=repo_root, config_dir=config_dir)
    if base_path.name != task_name:
        base_path = base_path / task_name
    normalized["normalization_base_path"] = str(base_path)

    return normalized


def _extract_token_ids(tokens: Any) -> list[int]:
    """Extract token IDs from single-sample tokenizer output."""
    if isinstance(tokens, Mapping):
        if "input_ids" in tokens:
            tokens = tokens["input_ids"]
        elif "tokens" in tokens:
            tokens = tokens["tokens"]
    if isinstance(tokens, np.ndarray):
        tokens = tokens.tolist()
    if isinstance(tokens, torch.Tensor):
        tokens = tokens.detach().cpu().tolist()
    if not isinstance(tokens, list):
        raise TypeError(f"Unsupported action_tokenizer output type: {type(tokens)}")
    if tokens and isinstance(tokens[0], list):
        if len(tokens) == 1:
            tokens = tokens[0]
        else:
            tokens = [x for sub in tokens for x in sub]
    return [int(x) for x in tokens]


def _extract_batch_token_ids(tokens: Any) -> List[List[int]]:
    """Extract token IDs from batch tokenizer output.

    Args:
        tokens: Output from action_tokenizer with batch input.
                Expected format: list[list[int]] or similar nested structure.

    Returns:
        List of token ID lists, one per sample in the batch.
    """
    if isinstance(tokens, Mapping):
        if "input_ids" in tokens:
            tokens = tokens["input_ids"]
        elif "tokens" in tokens:
            tokens = tokens["tokens"]
    if isinstance(tokens, np.ndarray):
        tokens = tokens.tolist()
    if isinstance(tokens, torch.Tensor):
        tokens = tokens.detach().cpu().tolist()

    if not isinstance(tokens, list):
        raise TypeError(f"Unsupported action_tokenizer output type: {type(tokens)}")

    # Handle batch output: list[list[int]]
    if tokens and isinstance(tokens[0], list):
        return [[int(x) for x in row] for row in tokens]

    # Single sample wrapped as batch
    return [[int(x) for x in tokens]]


def _act_tokens_to_paligemma_tokens(tokens: list[int] | np.ndarray) -> list[int]:
    arr = np.asarray(tokens, dtype=np.int64)
    if arr.size == 0:
        return []

    if arr.min() >= DCT_TOKEN_RANGE[0] and arr.max() < DCT_TOKEN_RANGE[1]:
        return arr.tolist()

    if arr.min() < 0 or arr.max() >= NUM_DCT_TOKENS:
        raise ValueError(f"Action token id out of range [0, {NUM_DCT_TOKENS}): min={arr.min()}, max={arr.max()}")
    return (arr + DCT_TOKEN_RANGE[0]).tolist()


def _update_info_json(*, repo_path: Path, output_key: str) -> None:
    info_path = repo_path / "meta" / "info.json"
    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    desired_feature = {"dtype": "int64", "shape": [-1], "names": None}
    existing_feature = info.get("features", {}).get(output_key)
    if existing_feature != desired_feature:
        info.setdefault("features", {})[output_key] = desired_feature
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)
        logging.info(f"Updated info.json with '{output_key}' feature")


def compute_action_tokens(
    action_tokenizer,
    dataset: VlaDataset,
    action_key: str,
    batch_size: int = 512,
    num_workers: int = 8,
) -> List[List[int]]:
    """Compute action tokens for all frames in a dataset.

    Returns tokens in dataset iteration order (sorted by episode_index, then frame_index).
    """
    total_frames = len(dataset)
    all_tokens: List[List[int]] = [None] * total_frames  # type: ignore

    logging.info(f"Computing action tokens for {total_frames} frames...")

    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        actions = torch.stack([x[action_key] for x in batch], dim=0)
        return {"actions": actions, "batch_size": len(batch)}

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=4 if num_workers > 0 else None,
        collate_fn=collate_fn,
    )

    write_index = 0
    for batch_dict in tqdm(dataloader, desc="Tokenizing actions"):
        bs = batch_dict["batch_size"]
        actions_batch = batch_dict["actions"].numpy().astype(np.float32)

        # Batch tokenize: actions_batch shape [B, timesteps, action_dim]
        batch_tokens = _extract_batch_token_ids(action_tokenizer(actions_batch))

        # Convert each sample's tokens to paligemma format
        for i in range(bs):
            paligemma_tokens = _act_tokens_to_paligemma_tokens(batch_tokens[i])
            all_tokens[write_index] = paligemma_tokens
            write_index += 1

    if write_index != total_frames:
        logging.warning(f"Produced {write_index} frames, expected {total_frames}")
        all_tokens = all_tokens[:write_index]

    return all_tokens


def write_tokens_to_dataset(
    repo_path: Path,
    dataset_meta: Any,
    all_tokens: List[List[int]],
    output_key: str,
) -> Dict[str, int]:
    """Write computed action tokens back to the LeRobot dataset.

    Assumes tokens are in episode order (episode 0 frames, then episode 1 frames, etc.).
    """
    total_episodes = dataset_meta.total_episodes
    start_idx = 0
    token_len_stats = {"min": float("inf"), "max": 0}

    logging.info(f"Writing tokens to {total_episodes} episodes...")
    for episode_idx in tqdm(range(total_episodes), desc="Writing tokens"):
        episode_length = dataset_meta.episodes[episode_idx]["length"]
        end_idx = start_idx + episode_length
        episode_tokens = all_tokens[start_idx:end_idx]
        start_idx = end_idx

        # Update token length stats
        for tokens in episode_tokens:
            if tokens is not None:
                token_len = len(tokens)
                token_len_stats["min"] = min(token_len_stats["min"], token_len)
                token_len_stats["max"] = max(token_len_stats["max"], token_len)

        parquet_path = repo_path / dataset_meta.get_data_file_path(episode_idx)
        if not parquet_path.exists():
            logging.warning(f"Parquet file not found: {parquet_path}, skipping...")
            continue

        table = pq.read_table(parquet_path)
        if table.num_rows != len(episode_tokens):
            raise ValueError(
                f"Episode {episode_idx} row count mismatch: parquet={table.num_rows}, tokens={len(episode_tokens)}"
            )

        token_array = pa.array(episode_tokens, type=pa.list_(pa.int64()))
        if output_key in table.column_names:
            col_idx = table.column_names.index(output_key)
            table = table.set_column(col_idx, output_key, token_array)
        else:
            table = table.append_column(output_key, token_array)

        pq.write_table(table, parquet_path)

    if start_idx != len(all_tokens):
        logging.warning(
            f"Episode metadata consumed {start_idx} frames, but tokens has {len(all_tokens)}"
        )

    return token_len_stats


def main() -> None:
    setup_logging()
    args = _parse_args()

    config_path = _resolve_config_path(args.config_path)
    cfg = _load_yaml(config_path)
    task_name = config_path.stem
    repo_root = Path(__file__).resolve().parents[2]
    config_dir = config_path.parent

    robot_datasets = cfg.get("robot_datasets")
    if not isinstance(robot_datasets, list) or not robot_datasets:
        raise ValueError("Missing robot_datasets in config")

    processor_kwargs = cfg.get("processor_kwargs") or {}
    if not isinstance(processor_kwargs, dict):
        raise TypeError("processor_kwargs must be a dict")
    processor_kwargs = _normalize_processor_kwargs(
        processor_kwargs,
        task_name=task_name,
        repo_root=repo_root,
        config_dir=config_dir,
    )

    # Disable image loading for faster processing
    key_mapping = processor_kwargs.get("key_mapping")
    if isinstance(key_mapping, dict) and isinstance(key_mapping.get("images"), dict) and key_mapping["images"]:
        key_mapping = dict(key_mapping)
        key_mapping["images"] = {}
        processor_kwargs = dict(processor_kwargs)
        processor_kwargs["key_mapping"] = key_mapping

    model_name_or_path = cfg.get("model_name_or_path")
    if not isinstance(model_name_or_path, str) or not model_name_or_path:
        raise ValueError("Missing model_name_or_path in config")
    processor_name_or_path = cfg.get("processor_name_or_path") or model_name_or_path

    ensure_model_registered(model_name_or_path)
    model_type = model_name_or_path
    model_path = Path(model_name_or_path)
    if model_path.exists():
        model_type = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True).model_type

    try:
        processor = AutoProcessor.from_pretrained(processor_name_or_path, **processor_kwargs)
    except (OSError, ValueError) as e:
        logging.warning("AutoProcessor.from_pretrained failed (%s), falling back to create_processor(%s)", e, model_type)
        processor = create_processor(model_type, **processor_kwargs)

    per_sample_transform = getattr(processor, "input_transforms", None)
    if per_sample_transform is None:
        raise ValueError("Processor missing input_transforms")

    processor_key_mapping = getattr(processor, "key_mapping", None)
    if not isinstance(processor_key_mapping, dict):
        raise TypeError("processor.key_mapping must be a dict")
    action_key = processor_key_mapping.get("actions")
    if not isinstance(action_key, str) or not action_key:
        raise ValueError("processor.key_mapping.actions cannot be empty")

    action_tokenizer = AutoProcessor.from_pretrained(args.tokenizer_name_or_path, trust_remote_code=True)

    # Process each robot_dataset entry
    for robot_dataset in robot_datasets:
        dataset_name = robot_dataset.get("dataset_name", "unknown")
        dataset_root_value = robot_dataset.get("dataset_root")
        if not dataset_root_value:
            raise ValueError("robot_datasets.dataset_root cannot be empty")
        dataset_root = _resolve_path(str(dataset_root_value), repo_root=repo_root, config_dir=config_dir)
        lerobot_version = str(robot_dataset.get("lerobot_version", "v20"))

        # Extract repo_id_list
        repo_id_list: List[str] = []
        for item in robot_dataset.get("repo_id_list", []):
            if isinstance(item, list):
                repo_id_list.append(item[0])
            else:
                repo_id_list.append(item)

        # Process each repo_id separately
        for repo_id in repo_id_list:
            logging.info(f"\n{'='*60}")
            logging.info(f"Processing: {dataset_name} / {repo_id}")
            logging.info(f"{'='*60}")

            repo_path = dataset_root / repo_id

            # Create single-repo dataset config
            single_repo_config = robot_dataset.copy()
            single_repo_config["repo_id_list"] = [[repo_id, 1.0]]
            single_repo_config["skip_frames"] = 0
            single_repo_config["dataset_root"] = str(dataset_root)

            # Create VlaDataset for this single repo
            vla_dataset = VlaDataset(
                robot_datasets=[single_repo_config],
                load_images=False,
                seed=42,
                per_sample_transform=per_sample_transform,
                per_sample_transform_eval=None,
                camera_keys_filter=None,
                video_resolution=None,
            )

            # Compute all action tokens
            all_tokens = compute_action_tokens(
                action_tokenizer=action_tokenizer,
                dataset=vla_dataset,
                action_key=action_key,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )

            # Load dataset metadata
            lerobot_module = _resolve_lerobot_dataset(lerobot_version)
            dataset_meta = lerobot_module.LeRobotDatasetMetadata(
                "lerobot_dataset",
                root=repo_path,
                local_files_only=True,
            )

            # Update info.json
            _update_info_json(repo_path=repo_path, output_key=args.output_key)

            # Write tokens to parquet files
            token_len_stats = write_tokens_to_dataset(
                repo_path=repo_path,
                dataset_meta=dataset_meta,
                all_tokens=all_tokens,
                output_key=args.output_key,
            )

            logging.info(
                f"Completed {repo_id}: token_len min={token_len_stats['min']}, max={token_len_stats['max']}"
            )

    logging.info(f"\nFinished writing action_token, token_range={DCT_TOKEN_RANGE}")


if __name__ == "__main__":
    main()
