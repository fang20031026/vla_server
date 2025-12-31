"""
Compute per-frame value predictions and write them back to the LeRobot dataset.

This script loads a value model checkpoint and runs batched inference over all
frames in each repo_id specified by the training config. The predicted values
are written back to the original dataset with the key `value`.

It updates:
1) meta/info.json: add/update `value` feature
2) data/chunk-xxx/episode_xxxxxx.parquet: add/replace `value` column
"""

import dataclasses
import json
import logging
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import tyro
import yaml
from peft import PeftModel
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, HfArgumentParser

from src.datasets import VlaDataset
from src.datasets.dataset import _resolve_lerobot_dataset
from src.models.rm.pi06_value import Pi06ValueModel
from src.trainer import CustomTrainingArguments, DataArguments, ModelArguments
from src.utils.logging import setup_logging


@dataclasses.dataclass
class Args:
    """Arguments for the compute_values script."""
    # Path to the checkpoint directory of the pretrained value model.
    checkpoint_dir: str
    # Path to the training configuration YAML file.
    config_path: str
    # Attention implementation.
    attn_implementation: str = "flash_attention_2"
    # Batch size for inference.
    batch_size: int = 128
    # Number of DataLoader workers.
    num_workers: int = 8
    # Use expectation (soft selection) vs argmax (hard selection).
    use_expectation: bool = True


def compute_values(
    model: Pi06ValueModel,
    processor,
    dataset: VlaDataset,
    dataset_name: str,
    batch_size: int = 128,
    num_workers: int = 8,
    torch_dtype: torch.dtype = torch.float32,
    use_expectation: bool = True,
) -> np.ndarray:
    """Compute value predictions for all frames in a dataset."""
    model.eval()
    total_frames = len(dataset)
    values = np.empty(total_frames, dtype=np.float32)
    write_index = 0

    logging.info(f"Computing values for {total_frames} frames in {dataset_name} ...")

    # Only pass the keys needed by the processor to cut down Python work in collate_fn.
    processor_input_keys: List[str] | None = None
    try:
        if hasattr(processor, "key_mapping") and isinstance(getattr(processor, "key_mapping"), dict):
            images_mapping = processor.key_mapping.get("images", {})
            if isinstance(images_mapping, dict):
                image_keys = list(images_mapping.values())
            else:
                image_keys = list(dict(images_mapping).values())
            prompt_key = processor.key_mapping.get("prompt", None)
            state_key = processor.key_mapping.get("state", None)

            processor_input_keys = []
            processor_input_keys.extend(image_keys)
            if prompt_key is not None:
                processor_input_keys.append(prompt_key)
            if getattr(processor, "state_use", False) and state_key is not None:
                processor_input_keys.append(state_key)
    except Exception:
        processor_input_keys = None

    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        trimmed_batch: List[Dict[str, Any]] = []
        for instance in batch:
            trimmed_instance: Dict[str, Any] = {"dataset_name": dataset_name}
            keys_iter = processor_input_keys if processor_input_keys is not None else instance.keys()
            for key in keys_iter:
                if key not in instance:
                    continue
                trimmed_instance[key] = instance[key]
            trimmed_batch.append(trimmed_instance)

        processed_batch = processor(trimmed_batch)
        processed = processed_batch.data if hasattr(processed_batch, "data") else processed_batch
        return {
            "input_ids": processed["input_ids"],
            "pixel_values": processed["pixel_values"],
            "attention_mask": processed["attention_mask"],
            "batch_size": len(trimmed_batch),
        }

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
        autocast_context = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if (torch_dtype == torch.bfloat16 and model.device.type == "cuda")
            else nullcontext()
        )

        for batch_dict in tqdm(dataloader, desc="Computing values"):
            bs = batch_dict["batch_size"]
            with autocast_context:
                predicted_values = model.predict_value(
                    input_ids=batch_dict["input_ids"].to(model.device, non_blocking=True),
                    pixel_values=batch_dict["pixel_values"].to(model.device, non_blocking=True),
                    attention_mask=batch_dict["attention_mask"].to(model.device, non_blocking=True),
                    return_normalized=True,
                    use_expectation=use_expectation,
                )

            end = write_index + bs
            values[write_index:end] = predicted_values.float().cpu().numpy()
            write_index = end

    if write_index != total_frames:
        logging.warning(
            f"Produced {write_index} frames, expected {total_frames}; truncating outputs."
        )
        values = values[:write_index]

    return values


def write_values_to_dataset(
    dataset_root: str | Path,
    repo_id: str,
    values: np.ndarray,
    lerobot_version: str = "v16",
) -> None:
    """Write computed values back to the LeRobot dataset under the key `value`."""
    dataset_path = Path(dataset_root) / repo_id
    meta_path = dataset_path / "meta" / "info.json"

    if not meta_path.exists():
        raise FileNotFoundError(f"info.json not found: {meta_path}")

    logging.info(f"Updating {meta_path} ...")
    with open(meta_path, "r") as f:
        info = json.load(f)

    desired_feature = {"dtype": "float32", "shape": [1], "names": "value"}
    existing_feature = info.get("features", {}).get("value")
    if existing_feature != desired_feature:
        info.setdefault("features", {})["value"] = desired_feature
        with open(meta_path, "w") as f:
            json.dump(info, f, indent=4)
        if existing_feature is None:
            logging.info("Added 'value' feature to info.json")
        else:
            logging.info("Updated 'value' feature in info.json")
    else:
        logging.info("'value' feature already exists in info.json")

    lerobot_module = _resolve_lerobot_dataset(lerobot_version)
    dataset_meta = lerobot_module.LeRobotDatasetMetadata(
        "lerobot_dataset",
        root=dataset_path,
        local_files_only=True,
    )

    total_episodes = dataset_meta.total_episodes
    start_idx = 0

    logging.info(f"Writing values to {total_episodes} episodes ...")
    for episode_idx in tqdm(range(total_episodes), desc="Writing values"):
        episode_length = dataset_meta.episodes[episode_idx]["length"]
        end_idx = start_idx + episode_length
        episode_values = values[start_idx:end_idx]
        start_idx = end_idx

        chunk_idx = episode_idx // info["chunks_size"]
        parquet_file = (
            dataset_path / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{episode_idx:06d}.parquet"
        )

        if not parquet_file.exists():
            logging.warning(f"Parquet file not found: {parquet_file}, skipping...")
            continue

        table = pq.read_table(parquet_file)

        value_array = pa.array(episode_values, type=pa.float32())
        if "value" in table.column_names:
            value_idx = table.column_names.index("value")
            table = table.set_column(value_idx, "value", value_array)
        else:
            table = table.append_column("value", value_array)

        pq.write_table(table, parquet_file)

    if start_idx != len(values):
        logging.warning(
            f"Episode metadata consumed {start_idx} frames, but values has {len(values)}; "
            "dataset metadata may not match dataset iteration order."
        )

    logging.info(
        "Successfully wrote values to dataset; "
        f"mean={values.mean():.4f}, std={values.std():.4f}, "
        f"min={values.min():.4f}, max={values.max():.4f}"
    )


def main(args: Args) -> None:
    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    config_path = Path(args.config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logging.info("Loading model...")

    if args.attn_implementation == "flash_attention_2":
        torch_dtype = torch.bfloat16
        logging.info("Using bfloat16 for flash_attention")
    else:
        torch_dtype = torch.float32
        logging.info("Using float32 for non-flash attention")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_map = {"": local_rank} if torch.cuda.is_available() else {"": "cpu"}

    adapter_config_path = checkpoint_dir / "adapter_config.json"
    if adapter_config_path.exists():
        logging.info("Detected LoRA checkpoint for value model")

        base_model_path = checkpoint_dir.parent / "base_model"
        if not base_model_path.exists():
            raise FileNotFoundError(
                f"Base model not found at: {base_model_path}\n"
                "When using LoRA checkpoints, base model should be saved at output_dir/base_model"
            )

        logging.info(f"Loading base value model from {base_model_path}")
        model = Pi06ValueModel.from_pretrained(
            str(base_model_path),
            device_map=device_map,
            tp_plan=None,
            torch_dtype=torch_dtype,
            attn_implementation=args.attn_implementation,
        )

        logging.info(f"Loading LoRA adapter from {checkpoint_dir}")
        model = PeftModel.from_pretrained(model, str(checkpoint_dir), is_trainable=False)

        logging.info("Merging LoRA weights...")
        model = model.merge_and_unload()
        logging.info("LoRA value model loaded and merged")
    else:
        model = Pi06ValueModel.from_pretrained(
            checkpoint_dir,
            device_map=device_map,
            tp_plan=None,
            torch_dtype=torch_dtype,
            attn_implementation=args.attn_implementation,
        )

    logging.info("Loading processor...")
    processor_args: Dict[str, Any] = {"phase": "eval"}
    processor = AutoProcessor.from_pretrained(checkpoint_dir, **processor_args)

    camera_keys_filter = None
    if hasattr(processor, "key_mapping") and "images" in processor.key_mapping:
        if isinstance(processor.key_mapping["images"], dict):
            camera_keys_filter = list(processor.key_mapping["images"].values())

    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)
        cfgs["deepspeed"] = None

    parser = HfArgumentParser((DataArguments, ModelArguments, CustomTrainingArguments))
    data_args, _, _ = parser.parse_dict(cfgs)

    for robot_dataset in data_args.robot_datasets:
        dataset_name = robot_dataset["dataset_name"]
        dataset_root = Path(robot_dataset["dataset_root"])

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

            single_repo_dataset = robot_dataset.copy()
            single_repo_dataset["repo_id_list"] = [[repo_id, 1.0]]
            single_repo_dataset["skip_frames"] = 0
            single_repo_dataset["delta_timestamps"] = {}

            vla_dataset_single = VlaDataset(
                robot_datasets=[single_repo_dataset],
                seed=42,
                per_sample_transform=processor.input_transforms,
                camera_keys_filter=camera_keys_filter,
                video_resolution=data_args.video_resolution,
            )

            predicted_values = compute_values(
                model=model,
                processor=processor,
                dataset=vla_dataset_single,
                dataset_name=dataset_name,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                torch_dtype=torch_dtype,
                use_expectation=args.use_expectation,
            )

            write_values_to_dataset(
                dataset_root=dataset_root,
                repo_id=repo_id,
                values=predicted_values,
                lerobot_version=robot_dataset["lerobot_version"],
            )

            logging.info(f"Completed processing {repo_id}")


if __name__ == "__main__":
    setup_logging(level="info")
    main(tyro.cli(Args))
