import yaml
import json
import tyro
import torch
import logging
import numpy as np
import dataclasses
import pyarrow as pa
import pyarrow.parquet as pq
from peft import PeftModel
from pathlib import Path
from tqdm import tqdm
from typing import List
from torch.utils.data import DataLoader
from contextlib import nullcontext
from transformers import HfArgumentParser, AutoProcessor

from src.datasets import VlaDataset
from src.datasets.dataset import _resolve_lerobot_dataset
from src.utils import WarningFilter
from src.trainer import CustomTrainingArguments, DataArguments, ModelArguments
from src.models.rm.pi06_value import Pi06ValueModel

logging.getLogger().addFilter(WarningFilter())


@dataclasses.dataclass
class Args:
    """Arguments for the compute_advantages script."""
    # Path to the checkpoint directory of the pretrained value model.
    checkpoint_dir: str
    # Path to the training configuration YAML file.
    config_path: str
    # Attention implementation.
    attn_implementation: str = "flash_attention_2"
    # Batch size for inference
    batch_size: int = 128
    # Number of DataLoader workers
    num_workers: int = 8
    # N-step for advantage calculation
    n_step: int = 32
    # List of keys in images_dict to apply delta_timestamps for future frames
    delta_timestamps_key: List[str] = dataclasses.field(
        default_factory=lambda: [
            "images_dict.head.rgb",
            # "images_dict.left.rgb",
            # "images_dict.right.rgb",
            # "cartesian_so3_dict.cartesian_pose_state",
            "frame_index",
        ]
    )


def compute_advantages_with_values(
    model,
    processor,
    dataset,
    delta_timestamps_key,
    repo_id,
    dataset_name,
    max_episode_length,
    batch_size=16,
    num_workers=0,
    torch_dtype=torch.float32
    ):
    """
    Compute N-step advantages and value estimates for all frames in a dataset.

    Formula: A(o_t, a_t) = [Σ_{t'=t}^{t+N-1} r_t' + V(o_{t+N})] - V(o_t)

    Performance Optimizations Applied:
        1. IPC Optimization: Extract metadata in worker, return only small tensors
           - Avoids returning full batch dicts (38MB -> 2KB per batch)
           - Reduces pickle/unpickle overhead by ~19000x
        2. GPU Transfer: Use non_blocking=True with pin_memory for async H2D copy
        3. Inference Mode: Use torch.inference_mode() instead of no_grad()
        4. DataLoader: persistent_workers + prefetch_factor for pipeline efficiency

    Args:
        model: Pi06ValueModel for value prediction
        processor: Processor for data preprocessing
        dataset: VlaDataset containing both t and t+N frames
        delta_timestamps_key: Keys to split for current/future frames
        repo_id: Repository ID for logging
        dataset_name: Dataset name for processing
        max_episode_length: Max episode length for reward computation
        batch_size: Batch size for inference
        num_workers: Number of DataLoader workers
        torch_dtype: Data type for model inference

    Returns:
        Tuple of (advantages, values_t, values_t_plus_n): Three numpy arrays
    """
    model.eval()
    advantages = []
    values_t = []
    values_t_plus_n = []

    total_frames = len(dataset)

    logging.info(f"Computing V(o_t) and V(o_{{t+N}}) for {total_frames} frames in {repo_id}")

    # Custom collate function to separate current and future frames
    def collate_fn(batch):
        batch_current = []
        batch_future = []

        # Extract metadata BEFORE processing (to avoid returning large dicts)
        episode_lengths = []
        current_frame_indices = []
        future_frame_indices = []
        is_episode_successes = []

        for instance in batch:
            current_instance = {'dataset_name': dataset_name}
            future_instance = {'dataset_name': dataset_name}

            for key, value in instance.items():
                # Only split keys that are configured with delta_timestamps
                if key in delta_timestamps_key:
                    # This key has 2 frames: [t=0, t=n_step]
                    current_instance[key] = value[0]  # t=0
                    future_instance[key] = value[1]   # t=n_step
                else:
                    # Scalar or single value, use as-is
                    current_instance[key] = value
                    future_instance[key] = value

            batch_current.append(current_instance)
            batch_future.append(future_instance)

            # Extract only needed metadata (avoid returning full dicts)
            episode_lengths.append(instance['episode_length'])
            current_frame_indices.append(current_instance['frame_index'])
            future_frame_indices.append(future_instance['frame_index'])
            is_episode_successes.append(instance.get('is_episode_success', 1))

        # Process in worker: combine and call processor
        combined_batch = batch_current + batch_future
        processed_combined = processor(combined_batch)

        # Return ONLY processed data and minimal metadata tensors
        return {
            'processed': processed_combined,
            'batch_size': len(batch_current),
            'episode_length': torch.tensor(episode_lengths, dtype=torch.float32),
            'current_frame_index': torch.tensor(current_frame_indices, dtype=torch.float32),
            'future_frame_index': torch.tensor(future_frame_indices, dtype=torch.float32),
            'is_episode_success': torch.tensor(is_episode_successes, dtype=torch.float32),
        }

    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=4 if num_workers > 0 else None,
        collate_fn=collate_fn,
    )

    with torch.inference_mode():
        # Use autocast for mixed precision inference when using flash_attention
        autocast_context = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16) if torch_dtype == torch.bfloat16 else nullcontext()

        with autocast_context:
            for batch_dict in tqdm(dataloader, desc="Computing advantages"):
                # Extract data from collate_fn (now just processed data + metadata tensors)
                processed_combined = batch_dict['processed']
                batch_size = batch_dict['batch_size']
                episode_length = batch_dict['episode_length']
                current_frame_index = batch_dict['current_frame_index']
                future_frame_index = batch_dict['future_frame_index']
                is_episode_success = batch_dict['is_episode_success']

                # Single inference call for both current and future frames
                normalized_values_combined = model.predict_value(
                    input_ids=processed_combined['input_ids'].to(model.device, non_blocking=True),
                    pixel_values=processed_combined['pixel_values'].to(model.device, non_blocking=True),
                    attention_mask=processed_combined['attention_mask'].to(model.device, non_blocking=True),
                    return_normalized=True,  # Get values in [-1, 0]
                    use_expectation=True,
                )

                # Split values back into current and future
                V_t = normalized_values_combined[:batch_size]  # (batch_size,)
                V_t_plus_n = normalized_values_combined[batch_size:]  # (batch_size,)

                # Check if episode ends between current and future frames
                is_episode_end = (future_frame_index + 1 >= episode_length).float()

                # Compute N-step rewards: R_{t:t+N} = sum_{t'=t}^{t+N-1} r_{t'}
                # Reward function: each step -1, terminal step: success=0, failure=-max_episode_length
                reward_t_n = current_frame_index - future_frame_index + is_episode_end * (is_episode_success - 1) * max_episode_length
                normlized_reward_t_n = reward_t_n / max_episode_length

                # Move values to CPU for computation
                V_t = V_t.cpu()
                V_t_plus_n = V_t_plus_n.cpu()

                # Compute advantages: A(o_t) = [R_{t:t+N} + V(o_{t+N})] - V(o_t)
                # When episode ends before t+N, don't use V(o_{t+N}) bootstrap
                bootstrap_value = V_t_plus_n * (1 - is_episode_end)
                batch_advantages = normlized_reward_t_n + bootstrap_value - V_t

                # Store results
                advantages.extend(batch_advantages.numpy().tolist())
                values_t.extend(V_t.numpy().tolist())
                values_t_plus_n.extend(V_t_plus_n.numpy().tolist())

    return np.array(advantages, dtype=np.float32), np.array(values_t, dtype=np.float32), np.array(values_t_plus_n, dtype=np.float32)

def write_advantages_to_dataset(dataset_root, repo_id, advantages, lerobot_version='v16'):
    """
    Write computed advantages back to the LeRobot dataset.

    Updates:
    1. meta/info.json: Add 'advantage' feature
    2. data/chunk-xxx/episode_xxxxxx.parquet: Add advantage column to each episode

    Args:
        dataset_root: Root directory of the dataset
        repo_id: Repository ID
        advantages: Numpy array of advantages for all frames
        lerobot_version: LeRobot dataset version ('v16' or 'v20')
    """

    dataset_path = Path(dataset_root) / repo_id
    meta_path = dataset_path / "meta" / "info.json"

    if not meta_path.exists():
        raise FileNotFoundError(f"info.json not found: {meta_path}")

    # Step 1: Update meta/info.json
    logging.info(f"Updating {meta_path}...")
    with open(meta_path, 'r') as f:
        info = json.load(f)

    # Add advantage feature if not exists
    if 'advantage' not in info['features']:
        info['features']['advantage'] = {
            'dtype': 'float32',
            'shape': [1],
            'names': "advantage"
        }

        with open(meta_path, 'w') as f:
            json.dump(info, f, indent=4)
        logging.info(f"Added 'advantage' feature to info.json")
    else:
        logging.info(f"'advantage' feature already exists in info.json")

    # Step 2: Process each episode parquet file
    # Split advantages by episode using metadata (much faster than iterating dataset)
    lerobot_module = _resolve_lerobot_dataset(lerobot_version)
    dataset_meta = lerobot_module.LeRobotDatasetMetadata(
        "lerobot_dataset",
        root=dataset_path,
        local_files_only=True
    )

    total_episodes = dataset_meta.total_episodes
    episode_advantages = {}

    start_idx = 0
    for episode_idx in range(total_episodes):
        episode_length = dataset_meta.episodes[episode_idx]['length']
        end_idx = start_idx + episode_length
        episode_advantages[episode_idx] = advantages[start_idx:end_idx].tolist()
        start_idx = end_idx

    logging.info(f"Writing advantages to {len(episode_advantages)} episodes...")

    # Process each episode
    for episode_idx, episode_advs in tqdm(episode_advantages.items(), desc="Writing advantages"):
        # Find which chunk this episode belongs to
        chunk_idx = episode_idx // info['chunks_size']

        # Construct parquet file path
        parquet_file = dataset_path / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{episode_idx:06d}.parquet"

        if not parquet_file.exists():
            logging.warning(f"Parquet file not found: {parquet_file}, skipping...")
            continue

        # Read existing parquet file
        table = pq.read_table(parquet_file)

        # Check if advantage column already exists
        if 'advantage' in table.column_names:
            # Remove old advantage column
            column_names = table.column_names
            advantage_idx = column_names.index('advantage')
            table = table.remove_column(advantage_idx)

        # Add advantage column
        advantage_array = pa.array(episode_advs, type=pa.float32())
        table = table.append_column('advantage', advantage_array)

        # Write back to parquet file
        pq.write_table(table, parquet_file)

    logging.info(f"Successfully wrote advantages to dataset")
    logging.info(f"Advantage statistics: mean={advantages.mean():.4f}, std={advantages.std():.4f}, "
                f"min={advantages.min():.4f}, max={advantages.max():.4f}")


def main(args: Args) -> None:
    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    config_path = Path(args.config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logging.info("Loading model...")

    # Choose dtype based on attention implementation
    # FlashAttention requires fp16/bf16, other implementations can use fp32
    if args.attn_implementation == "flash_attention_2":
        torch_dtype = torch.bfloat16
        logging.info("Using bfloat16 for flash_attention")
    else:
        torch_dtype = torch.float32
        logging.info("Using float32 for non-flash attention")

    # Check if checkpoint is LoRA
    checkpoint_path = Path(checkpoint_dir)
    adapter_config_path = checkpoint_path / "adapter_config.json"

    if adapter_config_path.exists():
        logging.info("Detected LoRA checkpoint for value model")

        # Load base model from ../base_model (relative to checkpoint)
        base_model_path = checkpoint_path.parent / "base_model"

        if not base_model_path.exists():
            raise FileNotFoundError(
                f"Base model not found at: {base_model_path}\n"
                f"When using LoRA checkpoints, base model should be saved at output_dir/base_model"
            )

        logging.info(f"Loading base value model from {base_model_path}")
        model = Pi06ValueModel.from_pretrained(
            str(base_model_path),
            device_map="auto",
            torch_dtype=torch_dtype,
            attn_implementation=args.attn_implementation,
        )

        # Load LoRA adapter
        logging.info(f"Loading LoRA adapter from {checkpoint_path}")
        model = PeftModel.from_pretrained(
            model,
            str(checkpoint_path),
            is_trainable=False
        )

        # Merge for inference
        logging.info("Merging LoRA weights...")
        model = model.merge_and_unload()
        logging.info("LoRA value model loaded and merged")
    else:
        # Regular checkpoint
        model = Pi06ValueModel.from_pretrained(
            checkpoint_dir,
            device_map="auto",
            torch_dtype=torch_dtype,
            attn_implementation=args.attn_implementation,
        )

    logging.info(f"Loading processor...")
    processor_args: Dict[str, Any] = {}
    processor_args["phase"] = "eval"
    processor = AutoProcessor.from_pretrained(checkpoint_dir, **processor_args)
    camera_keys_filter = None
    if hasattr(processor, 'key_mapping') and 'images' in processor.key_mapping:
        if isinstance(processor.key_mapping['images'], dict):
            camera_keys_filter = list(processor.key_mapping['images'].values())

    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)
        cfgs['deepspeed'] = None

    parser = HfArgumentParser((DataArguments, ModelArguments, CustomTrainingArguments))
    data_args, _, _ = parser.parse_dict(cfgs)

    output_dir = Path(processor.normalization_base_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json_path = output_dir / "advantage_statistics.json"
    per_repo_json_path = output_dir / "per_repo_advantage_statistics.json"

    # Dictionary to store statistics for all robot_datasets
    all_statistics = {}
    per_repo_statistics = {}

    # Compute advantages for each robot dataset and each repo_id
    for robot_dataset in data_args.robot_datasets:
        dataset_name = robot_dataset['dataset_name']
        dataset_root = Path(robot_dataset['dataset_root'])

        # Get max_episode_length for this dataset
        max_episode_length = processor._episode_length_max_cache[dataset_name]

        # Collect all advantages for this robot_dataset
        all_advantages_for_dataset = []

        # Extract repo_id_list and train_ratios from nested format
        repo_id_list = []
        for item in robot_dataset['repo_id_list']:
            if isinstance(item, list):
                repo_id_list.append(item[0])
            else:
                repo_id_list.append(item)

        for repo_id in repo_id_list:
            logging.info(f"\n{'='*60}")
            logging.info(f"Processing: {dataset_name} / {repo_id}")
            logging.info(f"{'='*60}")

            single_repo_dataset = robot_dataset.copy()
            single_repo_dataset['repo_id_list'] = [[repo_id, 1.0]] # Use only this repo_id
            single_repo_dataset['skip_frames'] = 0  # No skipping
            single_repo_dataset['delta_timestamps'] = {
                key: [0, args.n_step] for key in args.delta_timestamps_key
            }

            # Use VlaDataset which loads both t and t+N frames
            # Note: image_transforms NOT passed - will process on GPU instead
            vla_dataset_single = VlaDataset(
                robot_datasets=[single_repo_dataset],
                seed=42,
                per_sample_transform=processor.input_transforms,
                camera_keys_filter=camera_keys_filter,
                video_resolution=data_args.video_resolution,
            )

            # Compute advantages directly
            advantages, values_t, values_t_plus_n = compute_advantages_with_values(
                model=model,
                processor=processor,
                dataset=vla_dataset_single,
                delta_timestamps_key=args.delta_timestamps_key,
                repo_id=repo_id,
                dataset_name=dataset_name,
                max_episode_length=max_episode_length,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                torch_dtype=torch_dtype,
            )

            # Write advantages back to dataset
            write_advantages_to_dataset(
                dataset_root=dataset_root,
                repo_id=repo_id,
                advantages=advantages,
                lerobot_version=robot_dataset['lerobot_version']
            )

            # Collect advantages for dataset-level statistics
            all_advantages_for_dataset.extend(advantages.tolist())

            # Compute and store per-repo statistics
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

            # Save per-repo statistics immediately after computing
            if per_repo_json_path.exists():
                with open(per_repo_json_path, 'r') as f:
                    existing_stats = json.load(f)
            else:
                existing_stats = {}

            existing_stats[repo_key] = repo_stats

            with open(per_repo_json_path, 'w') as f:
                json.dump(existing_stats, f, indent=4)

            logging.info(f"Saved per-repo statistics to {per_repo_json_path}")

            # Log per-repo statistics
            logging.info(f"\nPer-repo advantage statistics for {repo_id}:")
            logging.info(f"  Total frames: {len(advantages)}")
            logging.info(f"  Mean: {advantages.mean():.6f}")
            logging.info(f"  Std:  {advantages.std():.6f}")
            logging.info(f"  Percentiles: Min={repo_percentile_values[0]:.6f}, "
                        f"25%={np.percentile(advantages, 25):.6f}, "
                        f"50%={np.percentile(advantages, 50):.6f}, "
                        f"75%={np.percentile(advantages, 75):.6f}, "
                        f"Max={repo_percentile_values[-1]:.6f}")

            logging.info(f"Completed processing {repo_id}")

        # Compute and log percentile statistics for this robot_dataset
        if all_advantages_for_dataset:
            all_advantages_array = np.array(all_advantages_for_dataset)

            # Compute all percentiles (0-100)
            all_percentiles = list(range(101))  # 0, 1, 2, ..., 100
            all_percentile_values = np.percentile(all_advantages_array, all_percentiles)

            # Store statistics in dictionary with all percentiles
            dataset_stats = {
                "total_frames": int(len(all_advantages_array)),
                "mean": float(all_advantages_array.mean()),
                "std": float(all_advantages_array.std()),
                "percentiles": {
                    f"{p}": float(v)
                    for p, v in zip(all_percentiles, all_percentile_values)
                },
                "repo_ids": robot_dataset['repo_id_list']
            }
            all_statistics[dataset_name] = dataset_stats

            # Log only selected percentiles for readability
            display_percentiles = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
            logging.info(f"\n{'='*60}")
            logging.info(f"Advantage Statistics for {dataset_name}")
            logging.info(f"{'='*60}")
            logging.info(f"Total frames: {len(all_advantages_array)}")
            logging.info(f"Mean: {all_advantages_array.mean():.6f}")
            logging.info(f"Std:  {all_advantages_array.std():.6f}")
            logging.info(f"\nPercentiles:")
            for p in display_percentiles:
                v = all_percentile_values[p]
                if p == 0:
                    logging.info(f"  Min:  {v:.6f}")
                elif p == 100:
                    logging.info(f"  Max:  {v:.6f}")
                else:
                    logging.info(f"  {p:3d}%: {v:.6f}")
            logging.info(f"{'='*60}\n")

    # Save all statistics to JSON file
    if all_statistics:
        with open(output_json_path, 'w') as f:
            json.dump(all_statistics, f, indent=4)
        logging.info(f"Saved advantage statistics to {output_json_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))