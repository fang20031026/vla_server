import os
import tqdm
import yaml
import argparse
import numpy as np
from pathlib import Path
import multiprocessing as mp
from collections import defaultdict

from torch.utils.data import DataLoader
from transformers import AutoConfig, HfArgumentParser

import vla.utils.normalize as normalize
from vla.datasets.dataset import VlaDataset
from vla.trainer.config import CustomTrainingArguments, DataArguments, ModelArguments
from vla.trainer.vla_trainer import create_processor
from vla.models import ensure_model_registered

def parse_args():
    parser = argparse.ArgumentParser(description="Compute normalization statistics for VLA processors.")
    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to the training configuration YAML file.",
    )
    parser.add_argument(
        "--load_images",
        action="store_true",
        help="If set, keep loading images when iterating the dataset (default: False).",
    )
    return parser.parse_args()



def _prepare_processor(model_args: ModelArguments, model_config):
    processor_kwargs = dict(model_args.processor_kwargs or {})
    normalization_base = processor_kwargs.get("normalization_base_path")
    if normalization_base is None:
        raise ValueError("processor_kwargs must include `normalization_base_path` to determine output location.")

    share_norm = processor_kwargs.get("share_normalization_stats", False)

    processor_kwargs.update(
        {
            "phase": "train",
            "normalization_mode": "none",
            "normalization_base_path": None,
        }
    )
    processor = create_processor(model_config.model_type, **processor_kwargs)
    return processor, Path(normalization_base), bool(share_norm)


def main():
    args = parse_args()
    config_path = Path(args.config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)
    parser = HfArgumentParser((DataArguments, ModelArguments, CustomTrainingArguments))
    data_args, model_args, training_args = parser.parse_dict(cfgs)
    task_name = config_path.stem

    ensure_model_registered(model_args.model_name_or_path)
    if os.path.exists(model_args.model_name_or_path):
        model_config = AutoConfig.from_pretrained(model_args.model_name_or_path)
    else:
        model_config = AutoConfig.for_model(
            model_args.model_name_or_path,
            **model_args.to_config_kwargs(),
        )

    processor, norm_base_path, share_norm_stats = _prepare_processor(model_args, model_config)

    batch_size = training_args.per_device_train_batch_size
    if batch_size is None or batch_size < 1:
        raise ValueError("per_device_train_batch_size must be a positive integer in the training config.")

    if training_args.dataloader_num_workers and training_args.dataloader_num_workers > 0:
        num_workers = training_args.dataloader_num_workers
    else:
        num_workers = max(mp.cpu_count() - 1, 1)

    vla_dataset = VlaDataset(robot_datasets=data_args.robot_datasets, load_images=args.load_images)
    stats_per_dataset: dict[str, dict[str, normalize.RunningStats]] = defaultdict(
        lambda: defaultdict(normalize.RunningStats)
    )

    shared_target_name = vla_dataset.dataset_names[0] if share_norm_stats and vla_dataset.dataset_names else None

    skipped_targets: set[str] = set()

    for dataset_name, dataset in zip(vla_dataset.dataset_names, vla_dataset.action_dataset):
        target_key = shared_target_name or dataset_name
        stats_path = norm_base_path / task_name / target_key / "norm_stats.json"
        if stats_path.exists():
            if target_key not in skipped_targets:
                print(
                    f"[compute_norm_stats] Found existing statistics at {stats_path}. "
                    f"Skipping computation for target '{target_key}'."
                )
                skipped_targets.add(target_key)
            continue

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=processor.compute_state_actions_normalization,
        )

        for batch in tqdm.tqdm(dataloader, desc=f"Computing stats [{dataset_name}]"):
            state, actions = batch

            if state is not None:
                stats_per_dataset[target_key]["state"].update(
                    state.astype(np.float64)
                )
            if actions is not None:
                stats_per_dataset[target_key]["actions"].update(
                    actions.astype(np.float64)
                )

    for dataset_name, field_stats in stats_per_dataset.items():
        norm_stats = {}
        for field, stats in field_stats.items():
            try:
                norm_stats[field] = stats.get_statistics()
            except ValueError:
                continue

        if not norm_stats:
            raise ValueError(f"No statistics computed for dataset {dataset_name}.")

        target_dir = norm_base_path / task_name / dataset_name
        normalize.save(target_dir, norm_stats)
        print(f"[compute_norm_stats] Saved statistics for {dataset_name} to {target_dir / 'norm_stats.json'}")


if __name__ == "__main__":
    main()