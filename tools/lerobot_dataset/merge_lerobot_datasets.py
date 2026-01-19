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
        --input_dirs /path/to/ds1,/path/to/ds2 \\
        --output_dir /path/to/output
"""

import argparse
import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.utils.logging import setup_logging

# Default video views to copy
DEFAULT_VIDEO_VIEWS = [
    "images_dict.head.rgb",
    "images_dict.left.rgb",
    "images_dict.right.rgb",
]


def load_json(path: Path) -> dict:
    """Load JSON file and return parsed dict."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict, indent: int = 2) -> None:
    """Save dict to JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_jsonl(path: Path) -> list[dict]:
    """Load JSONL file and return list of dicts."""
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line.strip()))
    return entries


def save_jsonl(path: Path, entries: list[dict]) -> None:
    """Save list of dicts to JSONL file."""
    with open(path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def collect_dataset_metadata(dataset_dir: Path) -> tuple[list[str], list[dict]]:
    """
    Collect source datasets and expanded details from a dataset directory.

    For merged datasets, recursively expands the source information.
    For original datasets, returns the dataset's own information.

    Returns:
        Tuple of (source_datasets, expanded_details)
    """
    merge_info_path = dataset_dir / "meta" / "merge_info.json"
    info_path = dataset_dir / "meta" / "info.json"

    if merge_info_path.exists():
        merge_info = load_json(merge_info_path)
        source_datasets = merge_info.get("source_datasets", [dataset_dir.parent.name])
        expanded_details = merge_info.get("dataset_details", [])
        return source_datasets, expanded_details

    # Original dataset
    source_datasets = [dataset_dir.parent.name]
    expanded_details = []

    if info_path.exists():
        info = load_json(info_path)
        expanded_details.append({
            "name": dataset_dir.parent.name,
            "path": str(dataset_dir),
            "episodes": info.get("total_episodes", 0),
            "frames": info.get("total_frames", 0),
            "is_merged": False,
            "source_datasets": [dataset_dir.name],
        })

    return source_datasets, expanded_details


def merge_tasks(dataset_dirs: list[Path]) -> tuple[list[dict], dict[str, int]]:
    """
    Merge and deduplicate tasks from multiple datasets.

    Returns:
        Tuple of (all_tasks, task_text_to_index_map)
    """
    task_text_to_entry = {}

    for dataset_dir in dataset_dirs:
        tasks_path = dataset_dir / "meta" / "tasks.jsonl"
        for entry in load_jsonl(tasks_path):
            task_text = entry["task"]
            if task_text not in task_text_to_entry:
                task_text_to_entry[task_text] = entry

    all_tasks = sorted(task_text_to_entry.values(), key=lambda x: x["task"])
    for i, task in enumerate(all_tasks):
        task["task_index"] = i

    task_text_to_index = {t["task"]: t["task_index"] for t in all_tasks}
    return all_tasks, task_text_to_index


def collect_episode_jobs(
    dataset_dirs: list[Path],
    video_views: list[str],
) -> tuple[list[tuple], dict[str, Any]]:
    """
    Collect all episode jobs (parquet files, videos, metadata) from datasets.

    Returns:
        Tuple of (jobs, aggregated_info) where jobs is list of
        (parquet_path, video_dict, episode_meta, tasks_for_dataset)
    """
    all_jobs = []
    aggregated_info = {
        "robot_type": None,
        "features": None,
        "total_frames": 0,
        "total_videos": 0,
    }

    for dataset_dir in dataset_dirs:
        info = load_json(dataset_dir / "meta" / "info.json")
        aggregated_info["robot_type"] = info["robot_type"]
        aggregated_info["features"] = info["features"]
        aggregated_info["total_frames"] += info.get("total_frames", 0)
        aggregated_info["total_videos"] += info.get("total_videos", 0)

        tasks_for_dataset = load_jsonl(dataset_dir / "meta" / "tasks.jsonl")
        episodes_path = dataset_dir / "meta" / "episodes.jsonl"
        episodes_meta = load_jsonl(episodes_path) if episodes_path.exists() else []

        parquet_files = sorted(dataset_dir.glob("data/chunk-*/*.parquet"))

        for i, parquet_file in enumerate(parquet_files):
            ep_meta = episodes_meta[i] if i < len(episodes_meta) else None
            video_dict = {}

            for view in video_views:
                # Primary path: videos/chunk-xxx/view/episode_xxxxxx.mp4
                video_path = dataset_dir / "videos" / parquet_file.parent.name / view / f"{parquet_file.stem}.mp4"
                video_dict[view] = video_path

            all_jobs.append((parquet_file, video_dict, ep_meta, tasks_for_dataset))

    return all_jobs, aggregated_info


def process_episode(
    episode_index: int,
    parquet_path: Path,
    video_dict: dict[str, Path],
    ep_meta: dict | None,
    tasks_for_dataset: list[dict],
    task_text_to_index: dict[str, int],
    output_dir: Path,
    chunk_size: int,
) -> dict | None:
    """
    Process a single episode: remap task indices, copy parquet and videos.

    Returns:
        Updated episode metadata or None
    """
    chunk_id = episode_index // chunk_size
    chunk_dir = f"chunk-{chunk_id:03d}"
    episode_name = f"episode_{episode_index:06d}"

    # Remap task indices and save parquet
    df = pd.read_parquet(parquet_path)
    new_task_ids = []
    for task_ids in df["task_index"].to_numpy():
        new_task_ids.append([
            task_text_to_index[tasks_for_dataset[tid]["task"]]
            for tid in task_ids
        ])
    df["task_index"] = new_task_ids

    new_parquet_dir = output_dir / "data" / chunk_dir
    new_parquet_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(new_parquet_dir / f"{episode_name}.parquet", index=False)

    # Copy videos
    for view, video_src in video_dict.items():
        video_dst_dir = output_dir / "videos" / chunk_dir / view
        video_dst_dir.mkdir(parents=True, exist_ok=True)
        if video_src.exists():
            shutil.copy(video_src, video_dst_dir / f"{episode_name}.mp4")
        else:
            logging.warning("Missing source video: %s", video_src)

    # Return updated episode metadata
    if ep_meta is None:
        return None

    return {
        **ep_meta,
        "episode_index": episode_index,
        "episode_chunk": chunk_id,
    }


def merge_lerobot_datasets(
    dataset_dirs: list[str],
    output_dir: str | Path,
    chunk_size: int = 1000,
    max_workers: int = 8,
    video_views: list[str] | None = None,
) -> None:
    """
    Merge multiple LeRobot datasets into a single dataset.

    Args:
        dataset_dirs: List of dataset directory paths
        output_dir: Output directory for merged dataset
        chunk_size: Number of episodes per chunk directory
        max_workers: Number of thread workers for parallel processing
        video_views: List of video view names to copy (uses default if None)
    """
    output_dir = Path(output_dir)
    dataset_paths = [Path(d) for d in dataset_dirs]
    video_views = video_views or DEFAULT_VIDEO_VIEWS

    # Create output directories
    for subdir in ["data", "videos", "meta"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    logging.info("Merging %d datasets into %s", len(dataset_dirs), output_dir)

    # Collect metadata from all datasets
    all_source_datasets = []
    all_expanded_details = []
    for dataset_path in dataset_paths:
        sources, details = collect_dataset_metadata(dataset_path)
        all_source_datasets.extend(sources)
        all_expanded_details.extend(details)

    # Merge tasks
    all_tasks, task_text_to_index = merge_tasks(dataset_paths)

    # Collect episode jobs
    all_jobs, aggregated_info = collect_episode_jobs(dataset_paths, video_views)

    # Process episodes in parallel
    def process_job(args):
        idx, (parquet_path, video_dict, ep_meta, tasks_for_dataset) = args
        return process_episode(
            idx, parquet_path, video_dict, ep_meta, tasks_for_dataset,
            task_text_to_index, output_dir, chunk_size,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        new_episodes = list(tqdm(
            executor.map(process_job, enumerate(all_jobs)),
            total=len(all_jobs),
        ))

    # Write merged metadata
    episode_count = len(all_jobs)
    merged_info = {
        "codebase_version": "v2.0",
        "robot_type": aggregated_info["robot_type"],
        "total_episodes": episode_count,
        "total_frames": aggregated_info["total_frames"],
        "total_tasks": len(all_tasks),
        "total_videos": aggregated_info["total_videos"],
        "total_chunks": (episode_count + chunk_size - 1) // chunk_size,
        "chunks_size": chunk_size,
        "fps": 30,
        "splits": {"train": f"0:{episode_count}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": aggregated_info["features"],
    }
    save_json(output_dir / "meta" / "info.json", merged_info)
    save_jsonl(output_dir / "meta" / "tasks.jsonl", all_tasks)

    merged_episodes = [ep for ep in new_episodes if ep is not None]
    if merged_episodes:
        save_jsonl(output_dir / "meta" / "episodes.jsonl", merged_episodes)

    # Write merge provenance info
    merge_metadata = {
        "merge_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_input_datasets": len(dataset_dirs),
        "input_datasets": [Path(d).parent.name for d in dataset_dirs],
        "source_datasets": sorted(set(all_source_datasets)),
        "dataset_details": all_expanded_details,
        "merged_statistics": {
            "total_episodes": episode_count,
            "total_frames": aggregated_info["total_frames"],
            "total_tasks": len(all_tasks),
            "total_videos": aggregated_info["total_videos"],
            "total_chunks": merged_info["total_chunks"],
            "chunk_size": chunk_size,
        },
    }
    save_json(output_dir / "meta" / "merge_info.json", merge_metadata)

    logging.info("Merge complete: %d episodes -> %s", episode_count, output_dir)
    logging.info("Saved merge metadata to %s", output_dir / "meta/merge_info.json")


def fix_lerobot_index(dataset_dir: str | Path) -> None:
    """
    Fix `episode_index` and global `index` fields in parquet files.

    This ensures sequential indexing across all episodes after merging.
    """
    dataset_dir = Path(dataset_dir)
    episode_list = sorted(dataset_dir.rglob("*.parquet"))

    global_index = 0
    for episode_idx, parquet_path in enumerate(tqdm(episode_list)):
        df = pd.read_parquet(parquet_path)
        num_frames = len(df)

        df["episode_index"] = episode_idx
        df["index"] = range(global_index, global_index + num_frames)
        global_index += num_frames

        df.to_parquet(parquet_path)


def main() -> None:
    """Main entry point for merging LeRobot datasets."""
    setup_logging(level="info")

    parser = argparse.ArgumentParser(description="Merge multiple LeRobot datasets into one.")
    parser.add_argument("--input_dirs", type=str, required=True, help="Comma-separated dataset directories.")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for the merged dataset.")
    parser.add_argument("--chunk_size", type=int, default=1000, help="Episodes per chunk directory.")
    parser.add_argument("--max_workers", type=int, default=20, help="Thread workers for copying episodes/videos.")
    args = parser.parse_args()

    dirs = [d.strip() for d in args.input_dirs.split(",") if d.strip()]

    merge_lerobot_datasets(
        dataset_dirs=dirs,
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        max_workers=args.max_workers,
    )

    logging.info("Fixing parquet indices under %s", args.output_dir)
    fix_lerobot_index(args.output_dir)


if __name__ == "__main__":
    main()
