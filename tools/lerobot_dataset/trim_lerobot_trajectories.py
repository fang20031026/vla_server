#!/usr/bin/env python3
"""
Script to trim trailing frames from each episode in a LeRobot dataset.

This script removes the last N frames from each episode's parquet data,
updates the global index, and optionally trims the corresponding video files.

Usage:
    python trim_lerobot_trajectories.py --dataset-path <path> --num-frames <n>

Options:
    --dataset-path    Path to LeRobot dataset directory (required)
    --num-frames      Number of trailing frames to remove from each episode (required)
    --skip-videos     Skip video trimming (default: trim videos)

Example:
    python trim_lerobot_trajectories.py --dataset-path /path/to/dataset --num-frames 30
"""
import argparse
import json
import logging
import subprocess
import tempfile
import shutil
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from src.utils.logging import setup_logging


logger = logging.getLogger(__name__)


def get_episode_chunk(episode_index: int, chunk_size: int = 1000) -> int:
    """Calculate which chunk an episode belongs to."""
    return episode_index // chunk_size


def get_episode_path(data_dir: Path, episode_index: int, chunk_size: int = 1000) -> Path:
    """Get the path for an episode parquet file."""
    chunk = get_episode_chunk(episode_index, chunk_size)
    return data_dir / f"chunk-{chunk:03d}" / f"episode_{episode_index:06d}.parquet"


def get_all_video_directories(dataset_root: Path) -> list:
    """Detect all video directories (videos, videos_224_224, etc.)."""
    video_dirs = []

    if (dataset_root / "videos").exists():
        video_dirs.append(dataset_root / "videos")

    for item in dataset_root.iterdir():
        if item.is_dir() and item.name.startswith("videos_") and item.name != "videos":
            video_dirs.append(item)

    return sorted(video_dirs)


def get_video_paths_for_episode(video_dirs: list, episode_index: int, chunk_size: int = 1000) -> list:
    """Get all video paths for an episode across all video directories."""
    chunk = get_episode_chunk(episode_index, chunk_size)
    video_paths = []

    for video_dir in video_dirs:
        chunk_dir = video_dir / f"chunk-{chunk:03d}"
        if chunk_dir.exists():
            for camera_dir in chunk_dir.iterdir():
                if camera_dir.is_dir():
                    video_file = camera_dir / f"episode_{episode_index:06d}.mp4"
                    if video_file.exists():
                        video_paths.append(video_file)

    return video_paths


def trim_video_file(video_path: Path, new_duration: float) -> bool:
    """Trim a video file to the specified duration using ffmpeg.

    Args:
        video_path: Path to the video file
        new_duration: New duration in seconds

    Returns:
        True if successful, False otherwise
    """
    try:
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp:
            tmp_path = Path(tmp.name)

        cmd = [
            'ffmpeg', '-y',
            '-i', str(video_path),
            '-t', str(new_duration),
            '-c', 'copy',
            '-avoid_negative_ts', 'make_zero',
            str(tmp_path)
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            logger.error(f"ffmpeg error for {video_path}: {result.stderr}")
            tmp_path.unlink(missing_ok=True)
            return False

        shutil.move(str(tmp_path), str(video_path))
        return True

    except Exception as e:
        logger.error(f"Error trimming video {video_path}: {e}")
        return False


def trim_parquet_file(
    parquet_path: Path,
    num_frames_to_remove: int,
    global_start_index: int
) -> tuple:
    """Trim trailing frames from a parquet file.

    Args:
        parquet_path: Path to the parquet file
        num_frames_to_remove: Number of frames to remove from the end
        global_start_index: Starting global index for this episode

    Returns:
        Tuple of (new_length, original_length)
    """
    df = pd.read_parquet(parquet_path)
    original_length = len(df)

    if num_frames_to_remove >= original_length:
        raise ValueError(
            f"Cannot remove {num_frames_to_remove} frames from episode with only {original_length} frames"
        )

    df_trimmed = df.iloc[:-num_frames_to_remove].copy()
    new_length = len(df_trimmed)

    if 'frame_index' in df_trimmed.columns:
        df_trimmed['frame_index'] = range(new_length)

    if 'index' in df_trimmed.columns:
        df_trimmed['index'] = range(global_start_index, global_start_index + new_length)

    df_trimmed.to_parquet(parquet_path)

    return new_length, original_length


def load_episodes_jsonl(meta_dir: Path) -> list:
    """Load episodes from episodes.jsonl."""
    episodes_file = meta_dir / "episodes.jsonl"
    episodes = []
    with open(episodes_file, 'r') as f:
        for line in f:
            if line.strip():
                episodes.append(json.loads(line.strip()))
    return episodes


def save_episodes_jsonl(meta_dir: Path, episodes: list):
    """Save episodes to episodes.jsonl."""
    episodes_file = meta_dir / "episodes.jsonl"
    with open(episodes_file, 'w') as f:
        for episode in episodes:
            f.write(json.dumps(episode) + '\n')


def load_info_json(meta_dir: Path) -> dict:
    """Load info.json."""
    info_file = meta_dir / "info.json"
    with open(info_file, 'r') as f:
        return json.load(f)


def save_info_json(meta_dir: Path, info: dict):
    """Save info.json."""
    info_file = meta_dir / "info.json"
    with open(info_file, 'w') as f:
        json.dump(info, f, indent=4)


def main():
    setup_logging(level="info")

    parser = argparse.ArgumentParser(
        description='Trim trailing frames from each episode in a LeRobot dataset.'
    )
    parser.add_argument('--dataset-path', type=Path, required=True,
                        help='Path to LeRobot dataset directory')
    parser.add_argument('--num-frames', type=int, required=True,
                        help='Number of trailing frames to remove from each episode')
    parser.add_argument('--skip-videos', action='store_true',
                        help='Skip video trimming (default: trim videos)')
    args = parser.parse_args()

    dataset_root = args.dataset_path
    num_frames = args.num_frames
    skip_videos = args.skip_videos

    # Validate dataset path
    if not dataset_root.exists():
        logger.error(f"Dataset path does not exist: {dataset_root}")
        return 1

    data_dir = dataset_root / "data"
    meta_dir = dataset_root / "meta"

    if not data_dir.exists() or not meta_dir.exists():
        logger.error(f"Invalid dataset structure. Expected 'data' and 'meta' in {dataset_root}")
        return 1

    # Load metadata
    info = load_info_json(meta_dir)
    episodes = load_episodes_jsonl(meta_dir)
    fps = info.get('fps', 30)

    logger.info("=" * 60)
    logger.info("Trim LeRobot Trajectories")
    logger.info("=" * 60)
    logger.info(f"Dataset: {dataset_root}")
    logger.info(f"Frames to remove: {num_frames}")
    logger.info(f"Total episodes: {len(episodes)}")
    logger.info(f"FPS: {fps}")
    logger.info(f"Skip videos: {skip_videos}")
    logger.info("=" * 60)

    # Check for episodes that are too short (will be skipped)
    short_episodes = [ep for ep in episodes if ep['length'] <= num_frames]
    if short_episodes:
        logger.warning(f"Found {len(short_episodes)} episode(s) with length <= {num_frames} frames (will be skipped):")
        for ep in short_episodes:
            logger.warning(f"  - Episode {ep['episode_index']}: {ep['length']} frames")

    # Detect video directories
    video_dirs = get_all_video_directories(dataset_root)
    if video_dirs:
        logger.info(f"Found {len(video_dirs)} video directory(ies):")
        for vdir in video_dirs:
            logger.info(f"  - {vdir.name}")
    else:
        logger.info("No video directories found.")

    # Process parquet files
    logger.info("\nProcessing parquet files...")
    global_index = 0
    total_frames_removed = 0
    skipped_episodes = []
    processed_count = 0

    for episode in tqdm(episodes, desc="Trimming episodes"):
        episode_index = episode['episode_index']
        original_length = episode['length']

        # Skip episodes that are too short
        if original_length <= num_frames:
            skipped_episodes.append(episode_index)
            global_index += original_length  # Keep original length in global index
            continue

        parquet_path = get_episode_path(data_dir, episode_index)

        if not parquet_path.exists():
            logger.warning(f"Parquet file not found: {parquet_path}")
            global_index += original_length
            continue

        new_length, original_length = trim_parquet_file(
            parquet_path, num_frames, global_index
        )

        episode['length'] = new_length
        total_frames_removed += (original_length - new_length)
        global_index += new_length
        processed_count += 1

    # Process videos
    if not skip_videos and video_dirs:
        logger.info("\nTrimming video files...")
        skipped_set = set(skipped_episodes)
        for episode in tqdm(episodes, desc="Trimming videos"):
            episode_index = episode['episode_index']

            # Skip episodes that were skipped in parquet processing
            if episode_index in skipped_set:
                continue

            new_length = episode['length']
            new_duration = new_length / fps

            video_paths = get_video_paths_for_episode(video_dirs, episode_index)
            for video_path in video_paths:
                trim_video_file(video_path, new_duration)

    # Update metadata
    logger.info("\nUpdating metadata...")

    save_episodes_jsonl(meta_dir, episodes)
    logger.info(f"  Updated episodes.jsonl")

    old_total_frames = info['total_frames']
    info['total_frames'] = old_total_frames - total_frames_removed

    save_info_json(meta_dir, info)
    logger.info(f"  Updated info.json:")
    logger.info(f"    - total_frames: {old_total_frames} -> {info['total_frames']}")

    logger.info("\n" + "=" * 60)
    logger.info("Summary")
    logger.info("=" * 60)
    logger.info(f"Total episodes: {len(episodes)}")
    logger.info(f"Episodes processed: {processed_count}")
    logger.info(f"Episodes skipped (too short): {len(skipped_episodes)}")
    if skipped_episodes:
        logger.info(f"Skipped episode IDs: {skipped_episodes}")
    logger.info(f"Frames removed per episode: {num_frames}")
    logger.info(f"Total frames removed: {total_frames_removed}")
    logger.info("=" * 60)
    logger.info("Done!")

    return 0


if __name__ == "__main__":
    exit(main())
