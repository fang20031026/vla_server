#!/usr/bin/env python3
"""
Merge multiple LeRobot datasets into a single dataset.

This script merges:
- `meta/tasks.jsonl` (deduplicate by task text)
- `data/*.parquet` (reindex `task_index`, then fix `episode_index`/`index`)
- `videos/*` (copy videos alongside episodes)
- `meta/info.json`, `meta/episodes.jsonl`, and `meta/merge_info.json`

Usage:
    python tools/merge_lerobot_datasets.py \\
        --dataset-dirs /path/to/ds1,/path/to/ds2 \\
        --output-dir /path/to/output
"""

import argparse
import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import jsonlines
import pandas as pd
from tqdm import tqdm

from src.utils.logging import setup_logging

def collect_source_datasets(dataset_dir: str | Path) -> list[str]:
    """Recursively collect source dataset identifiers for provenance tracking."""
    dataset_path = Path(dataset_dir)
    merge_info_path = dataset_path / "meta" / "merge_info.json"

    if merge_info_path.exists():
        # This is a merged dataset, get its source datasets
        with open(merge_info_path, "r", encoding="utf-8") as f:
            merge_info = json.load(f)
            return merge_info.get("source_datasets", [dataset_path.parent.name])
    else:
        # Original dataset, use parent directory name as identifier
        # e.g., "hdf5_output_20251219_xxx/lerobot_so3_data_30hz" -> "hdf5_output_20251219_xxx"
        return [dataset_path.parent.name]


def collect_expanded_details(dataset_dir: str | Path) -> list[dict]:
    """Collect dataset details, expanding merged datasets recursively."""
    dataset_path = Path(dataset_dir)
    merge_info_path = dataset_path / "meta" / "merge_info.json"
    info_path = dataset_path / "meta" / "info.json"

    if merge_info_path.exists():
        # This is a merged dataset, expand its dataset_details
        with open(merge_info_path, "r", encoding="utf-8") as f:
            merge_info = json.load(f)
        return merge_info.get("dataset_details", [])
    else:
        # Original dataset, return itself as detail
        if info_path.exists():
            with open(info_path, "r", encoding="utf-8") as f:
                info = json.load(f)
            return [{
                "name": dataset_path.parent.name,
                "path": str(dataset_path),
                "episodes": info.get("total_episodes", 0),
                "frames": info.get("total_frames", 0),
                "is_merged": False,
                "source_datasets": [dataset_path.name]
            }]
        else:
            return []


def merge_lerobot_datasets(dataset_dirs: list[str], output_dir: str | Path, chunk_size: int = 1000, max_workers: int = 8) -> None:
    """Merge multiple LeRobot datasets under `output_dir`."""
    output_dir = Path(output_dir)
    (output_dir / "data").mkdir(parents=True, exist_ok=True)
    (output_dir / "videos").mkdir(parents=True, exist_ok=True)
    (output_dir / "meta").mkdir(parents=True, exist_ok=True)

    # Collect all source datasets recursively and expanded details
    all_source_datasets = []
    all_expanded_details = []

    for dataset_dir in dataset_dirs:
        # Collect source datasets (for source_datasets field)
        source_datasets = collect_source_datasets(dataset_dir)
        all_source_datasets.extend(source_datasets)

        # Collect expanded details (recursively expand merged datasets)
        expanded_details = collect_expanded_details(dataset_dir)
        all_expanded_details.extend(expanded_details)

    merged_info = {
        "codebase_version": "v2.0",
        "robot_type": None,
        "total_episodes": 0,
        "total_frames": 0,
        "total_tasks": 0,
        "total_videos": 0,
        "total_chunks": 0,
        "chunks_size": chunk_size,
        "fps": 30,
        "splits": {},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": None,
    }

    logging.info("Merging %d datasets into %s", len(dataset_dirs), output_dir)

    # Step 1: Merge and deduplicate tasks.jsonl (by task text).
    task_text_to_entry = {}
    for dataset_dir in dataset_dirs:
        tasks_path = Path(dataset_dir) / "meta/tasks.jsonl"
        with open(tasks_path, "r", encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line.strip())
                task_text = entry["task"]
                if task_text not in task_text_to_entry:
                    task_text_to_entry[task_text] = entry
    all_tasks = sorted(task_text_to_entry.values(), key=lambda x: x["task"])
    for i, task in enumerate(all_tasks):
        task["task_index"] = i
    
    # Map task text -> new task_index for parquet rewriting.
    map_task_text_to_new_id = {t["task"]: t["task_index"] for t in all_tasks}

    # Step 2: Collect episode parquet/video paths and meta.
    all_jobs = []
    views = [
        "images_dict.head.rgb", "images_dict.left.rgb", "images_dict.right.rgb",
        # "images_dict.stereo_left.rgb", "images_dict.stereo_right.rgb"
    ]
    for dataset_dir in dataset_dirs:
        dataset_path = Path(dataset_dir)
        info_path = dataset_path / "meta/info.json"
        episodes_path = dataset_path / "meta/episodes.jsonl"
        tasks_path = dataset_path / "meta/tasks.jsonl"

        # Meta
        with open(info_path, "r", encoding="utf-8") as f:
            info = json.load(f)
        merged_info["robot_type"] = info["robot_type"]
        merged_info["features"] = info["features"]
        merged_info["total_frames"] += info.get("total_frames", 0)
        merged_info["total_videos"] += info.get("total_videos", 0)

        # Load tasks for this dataset to remap task_index.
        with jsonlines.open(tasks_path, "r") as f:
            tasks_for_dataset = list(f)

        # All parquet files (sorted)
        parquet_files = sorted(dataset_path.glob("data/chunk-*/*.parquet"))
        # Episodes metadata
        episodes_jsonl_entries = []
        if episodes_path.exists():
            with open(episodes_path, "r", encoding="utf-8") as f:
                for line in f:
                    ep = json.loads(line.strip())
                    episodes_jsonl_entries.append(ep)
        # Collect videos for each episode.
        for i, parquet_file in enumerate(parquet_files):
            ep_meta = episodes_jsonl_entries[i] if i < len(episodes_jsonl_entries) else None
            video_dict = {}
            for view in views:
                # Videos are aligned with parquet names:
                # videos/chunk-000/images_dict.head.rgb/episode_000000.mp4
                video_path = parquet_file.parent.parent / "videos" / view / f"{parquet_file.stem}.mp4"
                # Fallback: dataset_path/videos/chunk-000/images_dict.head.rgb/episode_000000.mp4
                if not video_path.exists():
                    video_path = dataset_path / "videos" / parquet_file.parent.name / view / f"{parquet_file.stem}.mp4"
                video_dict[view] = video_path
            all_jobs.append((parquet_file, video_dict, ep_meta, tasks_for_dataset))

    # Step 3: Merge and copy episodes (rewrite task_index).
    def copy_episode_and_videos_with_index(args_indexed):
        i, (parquet_path, video_dict, ep_meta, tasks_for_dataset) = args_indexed
        episode_name = f"episode_{i:06d}"
        chunk_id = i // chunk_size
        chunk_dir = f"chunk-{chunk_id:03d}"

        # Read source parquet, remap task_index, and write to output (do not modify source).
        new_parquet_dir = output_dir / "data" / chunk_dir
        new_parquet_dir.mkdir(parents=True, exist_ok=True)
        df = pd.read_parquet(parquet_path)
        all_task_ids = df['task_index'].to_numpy()
        new_task_ids = []
        for task_ids in all_task_ids:
            new_task_id = []
            for task_id in task_ids:
                prompt = tasks_for_dataset[task_id]["task"]
                new_task_id.append(map_task_text_to_new_id[prompt])
            new_task_ids.append(new_task_id)
        df['task_index'] = new_task_ids
        df.to_parquet(new_parquet_dir / f"{episode_name}.parquet", index=False)

        # Copy videos
        for view, video_src in video_dict.items():
            video_dst_dir = output_dir / "videos" / chunk_dir / view
            video_dst_dir.mkdir(parents=True, exist_ok=True)
            if video_src.exists():
                shutil.copy(video_src, video_dst_dir / f"{episode_name}.mp4")
            else:
                logging.warning("Missing source video: %s", video_src)

        # Build episodes.jsonl entry
        if ep_meta is not None:
            ep_meta_new = dict(ep_meta)
            ep_meta_new["episode_index"] = i
            ep_meta_new["episode_chunk"] = chunk_id
            return ep_meta_new
        else:
            return None

    # Run in a thread pool.
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        new_episodes = list(tqdm(executor.map(copy_episode_and_videos_with_index, enumerate(all_jobs)), total=len(all_jobs)))

    # Step 4: Write merged meta files.
    episode_counter = len(all_jobs)
    merged_info["total_episodes"] = episode_counter
    merged_info["total_chunks"] = (episode_counter + chunk_size - 1) // chunk_size
    merged_info["total_tasks"] = len(all_tasks)
    merged_info["splits"] = {"train": f"0:{episode_counter}"}

    with open(output_dir / "meta/info.json", "w", encoding="utf-8") as f:
        json.dump(merged_info, f, indent=2)

    with open(output_dir / "meta/tasks.jsonl", "w", encoding="utf-8") as f:
        for task in all_tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")

    merged_episodes = [ep for ep in new_episodes if ep is not None]
    if merged_episodes:
        with open(output_dir / "meta/episodes.jsonl", "w", encoding="utf-8") as f:
            for ep in merged_episodes:
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # Step 5: Write merge_info.json for provenance tracking.
    input_dataset_names = []
    for d in dataset_dirs:
        p = Path(d)
        input_dataset_names.append(p.parent.name)

    merge_metadata = {
        "merge_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_input_datasets": len(dataset_dirs),
        "input_datasets": input_dataset_names,
        "source_datasets": sorted(list(set(all_source_datasets))),  # Deduplicated original sources
        "dataset_details": all_expanded_details,  # Expanded details from all sources (including merged datasets)
        "merged_statistics": {
            "total_episodes": episode_counter,
            "total_frames": merged_info["total_frames"],
            "total_tasks": len(all_tasks),
            "total_videos": merged_info["total_videos"],
            "total_chunks": merged_info["total_chunks"],
            "chunk_size": chunk_size
        }
    }

    with open(output_dir / "meta/merge_info.json", "w", encoding="utf-8") as f:
        json.dump(merge_metadata, f, indent=2, ensure_ascii=False)

    logging.info("Merge complete: %d episodes -> %s", episode_counter, output_dir)
    logging.info("Saved merge metadata to %s", output_dir / "meta/merge_info.json")

def fix_lerobot_index(dataset_dir: str | Path) -> None:
    """Fix `episode_index` and global `index` fields in parquet files."""
    dataset_dir = Path(dataset_dir)
    episode_list = sorted(list(dataset_dir.rglob('*.parquet')))
    index = 0
    for idx, data in enumerate(tqdm(episode_list)):
        df = pd.read_parquet(data)
        
        # fix episode_index
        df['episode_index'] = pd.Series([idx] * len(df['task_index']))

        # fix index
        df['index'] = pd.Series(range(index, index + len(df['task_index'])))
        index += len(df['task_index'])
    
        df.to_parquet(data)
        
if __name__ == "__main__":
    setup_logging(level="info")
    parser = argparse.ArgumentParser(description="Merge multiple LeRobot datasets into one.")
    parser.add_argument("--dataset-dirs", type=str, required=True, help="Comma-separated dataset directories.")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for the merged dataset.")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Episodes per chunk directory.")
    parser.add_argument("--max-workers", type=int, default=20, help="Thread workers for copying episodes/videos.")
    args = parser.parse_args()
    dirs = [d.strip() for d in args.dataset_dirs.split(",") if d.strip()]
    merge_lerobot_datasets(
        dataset_dirs=dirs,
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        max_workers=args.max_workers
    )
    logging.info("Fixing parquet indices under %s", args.output_dir)
    fix_lerobot_index(args.output_dir)
