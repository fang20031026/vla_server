import os
import tqdm
import yaml
import argparse
import logging
import numpy as np
from pathlib import Path
import multiprocessing as mp
from collections import defaultdict

from torch.utils.data import DataLoader
from transformers import AutoConfig, HfArgumentParser

from src.utils import normalize, WarningFilter
from src.datasets import VlaDataset
from src.trainer import create_processor, CustomTrainingArguments, DataArguments, ModelArguments
from src.models import ensure_model_registered

logging.getLogger().addFilter(WarningFilter())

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
    normalization_mode_ori = processor_kwargs.get("normalization_mode", "none")
    normalization_per_timestep = processor_kwargs.get("normalization_per_timestep", False)
    processor_kwargs.update(
        {
            "phase": "train",
            "normalization_mode": "none",
            "normalization_base_path": None,
            "advantage_use": False,
        }
    )
    processor = create_processor(model_config.model_type, **processor_kwargs)
    return processor, Path(normalization_base), bool(share_norm), normalization_mode_ori, bool(normalization_per_timestep)

def main():
    args = parse_args()
    config_path = Path(args.config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)
        cfgs['deepspeed'] = None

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

    processor, norm_base_path, _, normalization_mode, normalization_per_timestep = _prepare_processor(model_args, model_config)

    action_mode = processor.action_mode
    state_axis = processor.state_axis
    action_axis = processor.action_axis
 
    batch_size = training_args.per_device_train_batch_size
    if batch_size is None or batch_size < 1:
        raise ValueError("per_device_train_batch_size must be a positive integer in the training config.")

    if training_args.dataloader_num_workers >= 0:
        num_workers = training_args.dataloader_num_workers
    else:
        num_workers = max(mp.cpu_count() - 1, 1)
    
    # 首先检查所有 dataset_name 和 share_norm 的统计信息是否都已存在
    all_datasets_exist = True
    dataset_names_to_check = [robot_dataset['dataset_name'] for robot_dataset in data_args.robot_datasets]

    # 检查每个 dataset_name 的统计信息
    for dataset_name in dataset_names_to_check:
        dataset_stats_path = norm_base_path / task_name / dataset_name / "norm_stats.json"
        if not dataset_stats_path.exists():
            all_datasets_exist = False
            break

    # 检查 share_norm 的统计信息
    share_norm_stats_path = norm_base_path / task_name / "share_norm" / "norm_stats.json"
    if not share_norm_stats_path.exists():
        all_datasets_exist = False

    # 如果所有 dataset 和 share_norm 的统计信息都已存在，直接退出
    if all_datasets_exist:
        print("[compute_norm_stats] All dataset and share_norm statistics already exist. Exiting.")
        return

    # 为每个 dataset_name 和 share_norm 维护两种统计信息：
    # 1. merged: 从已有 repo norm 文件加载并立即合并的 NormStats (mean_std 模式)
    # 2. running: 通过数据计算的 RunningStats 或 PerTimestepRunningStats (quantile 或需要重新计算的)
    stats_per_dataset_merged: dict[str, dict[str, normalize.NormStats]] = defaultdict(dict)

    # running stats 根据 normalization_per_timestep 选择不同的类型
    if normalization_per_timestep:
        # 获取 chunk_size
        chunk_size = getattr(model_args.model_kwargs, 'chunk_size', 32)
        if chunk_size is None:
            raise ValueError("normalization_per_timestep=True requires processor to have chunk_size attribute.")
        print(f"[compute_norm_stats] Using per-timestep normalization with chunk_size={chunk_size}")
        stats_per_dataset_running: dict[str, dict[str, normalize.PerTimestepRunningStats]] = defaultdict(
            lambda: {
                "state": normalize.RunningStats(),  # state 仍然使用普通统计
                "actions": normalize.PerTimestepRunningStats(chunk_size),
                "episode_length": normalize.RunningStats(),
            }
        )
        stats_share_norm_running: dict[str, normalize.RunningStats | normalize.PerTimestepRunningStats] = {
            "state": normalize.RunningStats(),
            "actions": normalize.PerTimestepRunningStats(chunk_size),
            "episode_length": normalize.RunningStats(),
        }
    else:
        print("[compute_norm_stats] Using standard (flattened) normalization")
        stats_per_dataset_running: dict[str, dict[str, normalize.RunningStats]] = defaultdict(
            lambda: defaultdict(normalize.RunningStats)
        )
        stats_share_norm_running: dict[str, normalize.RunningStats] = defaultdict(normalize.RunningStats)

    stats_share_norm_merged: dict[str, normalize.NormStats] = {}

    # 遍历每个 robot_dataset
    for robot_dataset in data_args.robot_datasets:
        dataset_name = robot_dataset['dataset_name']
        dataset_root = Path(robot_dataset['dataset_root'])

        # Extract repo_id_list and train_ratios from nested format
        repo_id_list = []
        for item in robot_dataset['repo_id_list']:
            if isinstance(item, list):
                repo_id_list.append(item[0])
            else:
                repo_id_list.append(item)

        # 遍历每个 repo_id
        for repo_id in repo_id_list:
            meta_dir = dataset_root / repo_id / "meta"
            norm_filename = f"norm_stats_{action_mode}_{state_axis}_{action_axis}"
            # 文件名包含 per-timestep 标记
            if normalization_per_timestep:
                norm_filename = norm_filename + "_per_timestep"
            if robot_dataset.get('use_coarse_task', False):
                norm_filename = norm_filename + "_coarse"

            norm_filename = norm_filename + ".json"
            repo_stats_path = meta_dir / norm_filename

            # 检查该 repo_id 的统计信息是否已存在
            if repo_stats_path.exists():
                if normalization_mode == "mean_std":
                    # mean_std 模式：读取已有统计信息并立即合并
                    print(f"[compute_norm_stats] Loading existing statistics for repo_id '{repo_id}' from {repo_stats_path}.")
                    try:
                        repo_norm_stats = normalize.load(meta_dir, norm_filename)

                        # 立即合并到 dataset 的累积统计中
                        for field, new_stats in repo_norm_stats.items():
                            stats_per_dataset_merged[dataset_name][field] = normalize.merge_mean_std_stats(
                                stats_per_dataset_merged[dataset_name].get(field),
                                new_stats
                            )

                        # 立即合并到 share_norm 的累积统计中
                        for field, new_stats in repo_norm_stats.items():
                            stats_share_norm_merged[field] = normalize.merge_mean_std_stats(
                                stats_share_norm_merged.get(field),
                                new_stats
                            )

                        print(f"[compute_norm_stats] Loaded and merged statistics for {repo_id}")
                        continue  # 跳过数据遍历
                    except Exception as e:
                        print(f"[compute_norm_stats] Warning: Failed to load stats for {repo_id}: {e}. Recomputing...")
                elif normalization_mode == "quantile":
                    # quantile 模式：即使存在也要重新计算
                    print(f"[compute_norm_stats] Statistics exist for repo_id '{repo_id}' but normalization_mode is 'quantile'. Recomputing...")
                else:
                    # 其他模式：跳过
                    print(f"[compute_norm_stats] Found existing statistics for repo_id '{repo_id}' at {repo_stats_path}. Skipping.")
                    continue

            print(f"[compute_norm_stats] Computing statistics for repo_id: {repo_id}")

            # 创建只包含当前 repo_id 的配置
            single_repo_dataset = robot_dataset.copy()
            single_repo_dataset['repo_id_list'] = [[repo_id, 1.0]]  # Use nested format for consistency

            # 创建 VlaDataset（只包含当前 repo_id）
            vla_dataset_single = VlaDataset(
                robot_datasets=[single_repo_dataset],
                load_images=args.load_images,
                seed=training_args.seed,
                per_sample_transform=processor.input_transforms,
            )
            dataloader = DataLoader(
                vla_dataset_single,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                collate_fn=processor.compute_state_actions_normalization,
            )

            # 为当前 repo_id 创建临时 RunningStats 或 PerTimestepRunningStats
            if normalization_per_timestep:
                repo_stats_per_field: dict[str, normalize.RunningStats | normalize.PerTimestepRunningStats] = {
                    "state": normalize.RunningStats(),
                    "actions": normalize.PerTimestepRunningStats(chunk_size),
                    "episode_length": normalize.RunningStats(),
                }
            else:
                repo_stats_per_field: dict[str, normalize.RunningStats] = defaultdict(normalize.RunningStats)

            # 遍历数据，更新 running stats
            for batch in tqdm.tqdm(dataloader, desc=f"Computing stats [{repo_id}]"):
                state, actions, episode_length = batch

                if state is not None:
                    state_float64 = state.astype(np.float64)
                    # 1. 更新当前 repo_id 的统计信息
                    repo_stats_per_field["state"].update(state_float64)
                    # 2. 更新 dataset_name 的 running stats
                    stats_per_dataset_running[dataset_name]["state"].update(state_float64)
                    # 3. 更新全部数据的 running stats
                    stats_share_norm_running["state"].update(state_float64)

                if actions is not None:
                    actions_float64 = actions.astype(np.float64)
                    # 1. 更新当前 repo_id 的统计信息
                    repo_stats_per_field["actions"].update(actions_float64)
                    # 2. 更新 dataset_name 的 running stats
                    stats_per_dataset_running[dataset_name]["actions"].update(actions_float64)
                    # 3. 更新全部数据的 running stats
                    stats_share_norm_running["actions"].update(actions_float64)

                if episode_length is not None:
                    episode_length_float64 = episode_length.astype(np.float64)
                    # 1. 更新当前 repo_id 的统计信息
                    repo_stats_per_field["episode_length"].update(episode_length_float64)
                    # 2. 更新 dataset_name 的 running stats
                    stats_per_dataset_running[dataset_name]["episode_length"].update(episode_length_float64)
                    # 3. 更新全部数据的 running stats
                    stats_share_norm_running["episode_length"].update(episode_length_float64)


            # 保存当前 repo_id 的统计信息到 dataset_root/repo_id/meta/
            repo_norm_stats = {}
            for field, stats in repo_stats_per_field.items():
                try:
                    repo_norm_stats[field] = stats.get_statistics()
                except ValueError:
                    continue

            if not repo_norm_stats:
                raise ValueError(f"No statistics computed for repo_id {repo_id}.")

            normalize.save(meta_dir, repo_norm_stats, norm_filename)
            print(f"[compute_norm_stats] Saved statistics for {repo_id} to {repo_stats_path}")

    # 保存每个 dataset_name 的统计信息到 norm_base_path/task_name/dataset_name/
    for dataset_name in set(list(stats_per_dataset_merged.keys()) + list(stats_per_dataset_running.keys())):
        target_dir = norm_base_path / task_name / dataset_name
        dataset_stats_path = target_dir / "norm_stats.json"

        norm_stats = {}
        # 合并 merged 和 running 的统计信息
        all_fields = set(
            list(stats_per_dataset_merged[dataset_name].keys()) +
            list(stats_per_dataset_running[dataset_name].keys())
        )

        # Sort fields to ensure consistent ordering
        for field in sorted(all_fields):
            merged_stat = stats_per_dataset_merged[dataset_name].get(field)
            running_stat = stats_per_dataset_running[dataset_name].get(field)

            # 从 running 获取 NormStats
            if running_stat is not None:
                try:
                    running_norm_stat = running_stat.get_statistics()
                except ValueError:
                    running_norm_stat = None
            else:
                running_norm_stat = None

            # 合并 merged 和 running
            if normalization_mode == "mean_std":
                norm_stats[field] = normalize.merge_mean_std_stats(merged_stat, running_norm_stat)
            else:
                # quantile 模式只用 running
                norm_stats[field] = running_norm_stat

        if not norm_stats:
            raise ValueError(f"No statistics computed for dataset {dataset_name}.")

        normalize.save(target_dir, norm_stats)
        print(f"[compute_norm_stats] Saved statistics for {dataset_name} to {dataset_stats_path}")

    # 保存全部数据的统计信息到 norm_base_path/task_name/share_norm/
    share_norm_dir = norm_base_path / task_name / "share_norm"
    share_norm_stats_path = share_norm_dir / "norm_stats.json"

    share_norm_stats_dict = {}
    all_fields = set(list(stats_share_norm_merged.keys()) + list(stats_share_norm_running.keys()))

    for field in sorted(all_fields):
        merged_stat = stats_share_norm_merged.get(field)
        running_stat = stats_share_norm_running.get(field)

        # 从 running 获取 NormStats
        if running_stat is not None:
            try:
                running_norm_stat = running_stat.get_statistics()
            except ValueError:
                running_norm_stat = None
        else:
            running_norm_stat = None

        # 合并 merged 和 running
        if normalization_mode == "mean_std":
            share_norm_stats_dict[field] = normalize.merge_mean_std_stats(merged_stat, running_norm_stat)
        else:
            # quantile 模式只用 running
            share_norm_stats_dict[field] = running_norm_stat

    if share_norm_stats_dict:
        normalize.save(share_norm_dir, share_norm_stats_dict)
        print(f"[compute_norm_stats] Saved shared statistics for all data to {share_norm_stats_path}")
    else:
        print("[compute_norm_stats] Warning: No shared statistics computed.")


if __name__ == "__main__":
    main()