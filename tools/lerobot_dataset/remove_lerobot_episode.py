#!/usr/bin/env python3
"""
Script to remove episodes from a LeRobot dataset and renumber subsequent episodes.
Supports removing multiple episodes at once.

This script supports multiple video directories (videos, videos_224_224, etc.) and will
automatically detect and process all of them.

Usage:
    python remove_lerobot_episode.py <dataset_path> -e <episodes>

Options:
    -e, --episodes  Episodes to remove (e.g., 1,5,10 or 1-10 or 1,5,10-20)

Example:
    python remove_lerobot_episode.py /path/to/dataset -e 85

The script will:
1. Detect all video directories (videos, videos_224_224, etc.)
2. Remove the specified episodes' data and video files from all directories
3. Renumber subsequent episodes in data and all video directories
4. Fix episode_index inside parquet files to match new filenames
5. Update metadata (episodes.jsonl and info.json)
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def parse_episode_ids(episode_str):
    """Parse episode string like '1,5,10-20' into sorted list (descending).

    Args:
        episode_str: String like '1,5,10' or '1-10' or '1,5,10-20'

    Returns:
        List of episode ids sorted in descending order (for safe deletion)
    """
    episodes = set()
    for part in episode_str.split(','):
        part = part.strip()
        if '-' in part:
            start, end = part.split('-')
            episodes.update(range(int(start), int(end) + 1))
        else:
            episodes.add(int(part))
    return sorted(episodes, reverse=True)


def get_episode_chunk(episode_index, chunk_size=1000):
    """Calculate which chunk an episode belongs to."""
    return episode_index // chunk_size

def fix_parquet_episode_index(parquet_path, correct_episode_index):
    """Fix episode_index inside a parquet file to match the filename.

    Args:
        parquet_path: Path to the parquet file
        correct_episode_index: The correct episode index (from filename)

    Returns:
        bool: True if successfully fixed, False otherwise
    """
    try:
        # Read parquet file
        table = pq.read_table(parquet_path)
        df = table.to_pandas()

        if 'episode_index' not in df.columns:
            print(f"    WARNING: No episode_index column in {parquet_path.name}")
            return False

        # Check if fix is needed
        current_values = df['episode_index'].unique()
        if len(current_values) == 1 and current_values[0] == correct_episode_index:
            # Already correct, no fix needed
            return True

        # Fix episode_index
        df['episode_index'] = correct_episode_index

        # Convert back to pyarrow Table
        new_table = pa.Table.from_pandas(df, schema=table.schema)

        # Write back parquet file
        pq.write_table(new_table, parquet_path)

        return True

    except Exception as e:
        print(f"    ERROR fixing episode_index in {parquet_path.name}: {e}")
        return False


def get_episode_path(base_dir, episode_index, chunk_size=1000):
    """Get the path for an episode file."""
    chunk = get_episode_chunk(episode_index, chunk_size)
    return base_dir / f"chunk-{chunk:03d}" / f"episode_{episode_index:06d}.parquet"

def get_all_video_directories(dataset_root):
    """Detect all video directories (videos, videos_224_224, etc.)."""
    video_dirs = []

    # Check for standard videos directory
    if (dataset_root / "videos").exists():
        video_dirs.append(dataset_root / "videos")

    # Check for resolution-specific video directories
    for item in dataset_root.iterdir():
        if item.is_dir() and item.name.startswith("videos_") and item.name != "videos":
            video_dirs.append(item)

    return sorted(video_dirs)

def get_video_paths(video_dirs, episode_index, chunk_size=1000):
    """Get all video paths for an episode across all video directories.

    Args:
        video_dirs: List of video directory paths (e.g., [Path("videos"), Path("videos_224_224")])
        episode_index: Episode index
        chunk_size: Chunk size (default 1000)

    Returns:
        List of video file paths
    """
    chunk = get_episode_chunk(episode_index, chunk_size)

    video_paths = []
    for video_dir in video_dirs:
        chunk_dir = video_dir / f"chunk-{chunk:03d}"

        if chunk_dir.exists():
            # Find all camera subdirectories
            for camera_dir in chunk_dir.iterdir():
                if camera_dir.is_dir():
                    video_file = camera_dir / f"episode_{episode_index:06d}.mp4"
                    if video_file.exists():
                        video_paths.append(video_file)

    return video_paths

def remove_episode_files(data_dir, video_dirs, episode_index):
    """Remove all files associated with an episode.

    Args:
        data_dir: Path to data directory
        video_dirs: List of video directory paths
        episode_index: Episode index to remove
    """
    print(f"Removing episode {episode_index} files...")

    # Remove data file
    data_file = get_episode_path(data_dir, episode_index)
    if data_file.exists():
        os.remove(data_file)
        print(f"  Removed: {data_file}")
    else:
        print(f"  Data file not found: {data_file}")

    # Remove video files from all video directories
    video_files = get_video_paths(video_dirs, episode_index)
    for video_file in video_files:
        os.remove(video_file)
        print(f"  Removed: {video_file}")

    if not video_files:
        print(f"  No video files found for episode {episode_index}")

def rename_episode_files(data_dir, video_dirs, old_index, new_index):
    """Rename an episode's data and video files, and fix episode_index inside parquet.

    Args:
        data_dir: Path to data directory
        video_dirs: List of video directory paths
        old_index: Old episode index
        new_index: New episode index
    """
    # Rename data file
    old_data_file = get_episode_path(data_dir, old_index)
    new_data_file = get_episode_path(data_dir, new_index)

    if old_data_file.exists():
        # Create destination directory if needed (for chunk boundary crossing)
        new_data_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old_data_file), str(new_data_file))

        # Fix episode_index inside the parquet file to match new filename
        fix_parquet_episode_index(new_data_file, new_index)
    else:
        print(f"  WARNING: Data file not found: {old_data_file}")

    # Rename video files in all video directories
    old_video_files = get_video_paths(video_dirs, old_index)
    for old_video_file in old_video_files:
        camera_name = old_video_file.parent.name
        # Determine which video directory this file belongs to
        video_dir_name = old_video_file.parent.parent.parent.name
        # Find the corresponding video directory in video_dirs
        target_video_dir = None
        for vdir in video_dirs:
            if vdir.name == video_dir_name:
                target_video_dir = vdir
                break

        if target_video_dir is None:
            print(f"  WARNING: Could not find video directory for {old_video_file}")
            continue

        new_chunk = get_episode_chunk(new_index)
        new_video_dir = target_video_dir / f"chunk-{new_chunk:03d}" / camera_name
        new_video_dir.mkdir(parents=True, exist_ok=True)
        new_video_file = new_video_dir / f"episode_{new_index:06d}.mp4"
        shutil.move(str(old_video_file), str(new_video_file))

def update_episodes_jsonl(meta_dir, episode_to_remove):
    """Update episodes.jsonl by removing episode and renumbering."""
    episodes_file = meta_dir / "episodes.jsonl"

    print(f"\nUpdating {episodes_file}...")

    # Read all episodes
    episodes = []
    with open(episodes_file, 'r') as f:
        for line in f:
            episode = json.loads(line.strip())
            episodes.append(episode)

    print(f"  Original episode count: {len(episodes)}")

    # Remove episode and renumber
    new_episodes = []
    for episode in episodes:
        episode_idx = episode['episode_index']
        if episode_idx == episode_to_remove:
            print(f"  Skipping episode {episode_idx}")
            continue
        elif episode_idx > episode_to_remove:
            # Renumber: decrease by 1
            episode['episode_index'] = episode_idx - 1
            new_episodes.append(episode)
        else:
            # Keep as is
            new_episodes.append(episode)

    print(f"  New episode count: {len(new_episodes)}")

    # Write back
    with open(episodes_file, 'w') as f:
        for episode in new_episodes:
            f.write(json.dumps(episode) + '\n')

    print(f"  Updated {episodes_file}")

    return len(episodes), len(new_episodes)

def update_info_json(meta_dir, new_total_episodes, removed_episode_length, num_videos_removed):
    """Update info.json with new totals.

    Args:
        meta_dir: Path to meta directory
        new_total_episodes: New total episode count
        removed_episode_length: Number of frames in removed episode
        num_videos_removed: Number of video files removed
    """
    info_file = meta_dir / "info.json"

    print(f"\nUpdating {info_file}...")

    with open(info_file, 'r') as f:
        info = json.load(f)

    print(f"  Old total_episodes: {info['total_episodes']}")
    print(f"  Old total_frames: {info['total_frames']}")
    print(f"  Old total_videos: {info['total_videos']}")

    # Update totals
    info['total_episodes'] = new_total_episodes
    info['total_frames'] = info['total_frames'] - removed_episode_length
    info['total_videos'] = info['total_videos'] - num_videos_removed

    # Update splits
    info['splits']['train'] = f"0:{new_total_episodes}"

    print(f"  New total_episodes: {info['total_episodes']}")
    print(f"  New total_frames: {info['total_frames']}")
    print(f"  New total_videos: {info['total_videos']}")

    with open(info_file, 'w') as f:
        json.dump(info, f, indent=4)

    print(f"  Updated {info_file}")

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Remove episodes from a LeRobot dataset and renumber subsequent episodes.'
    )
    parser.add_argument('dataset_path', type=str, help='Path to dataset directory')
    parser.add_argument('-e', '--episodes', required=True,
                        help='Episodes to remove (e.g., 1,5,10 or 1-10 or 1,5,10-20)')
    args = parser.parse_args()

    dataset_root = Path(args.dataset_path)
    episodes_to_remove = parse_episode_ids(args.episodes)

    # Validate dataset path
    if not dataset_root.exists():
        print(f"Error: Dataset path does not exist: {dataset_root}")
        return 1

    data_dir = dataset_root / "data"
    meta_dir = dataset_root / "meta"

    if not data_dir.exists() or not meta_dir.exists():
        print(f"Error: Invalid dataset structure. Expected 'data' and 'meta' subdirectories in {dataset_root}")
        return 1

    # Detect all video directories (videos, videos_224_224, etc.)
    video_dirs = get_all_video_directories(dataset_root)
    if not video_dirs:
        print(f"Warning: No video directories found in {dataset_root}")
        print("Will only process data files.")
    else:
        print(f"Found {len(video_dirs)} video director{'y' if len(video_dirs) == 1 else 'ies'}:")
        for vdir in video_dirs:
            print(f"  - {vdir.name}")

    print(f"\nDataset root: {dataset_root}")
    print(f"Episodes to remove: {sorted(episodes_to_remove)} (will process in descending order)\n")

    # Load metadata
    info_file = meta_dir / "info.json"
    with open(info_file, 'r') as f:
        info = json.load(f)

    total_episodes = info['total_episodes']
    print(f"Total episodes in dataset: {total_episodes}")

    # Validate all episodes are within range
    for ep in episodes_to_remove:
        if ep < 0 or ep >= total_episodes:
            print(f"Error: Episode {ep} is out of range [0, {total_episodes-1}]")
            return 1

    # Load episode info from episodes.jsonl
    episodes_file = meta_dir / "episodes.jsonl"
    episode_info = {}
    with open(episodes_file, 'r') as f:
        for line in f:
            episode = json.loads(line.strip())
            episode_info[episode['episode_index']] = episode

    # Calculate total frames and videos to be removed
    total_frames_removed = 0
    total_videos_removed = 0

    for ep in episodes_to_remove:
        if ep not in episode_info:
            print(f"Error: Episode {ep} not found in episodes.jsonl")
            return 1
        total_frames_removed += episode_info[ep]['length']
        total_videos_removed += len(get_video_paths(video_dirs, ep))

    print(f"\nWill remove {len(episodes_to_remove)} episode(s):")
    print(f"  - Total frames: {total_frames_removed}")
    print(f"  - Total video files: {total_videos_removed}\n")

    # Process episodes from highest to lowest index
    # This ensures that renumbering doesn't affect other episodes to be deleted
    current_total = total_episodes

    for i, episode_to_remove in enumerate(episodes_to_remove):
        print(f"\n{'='*50}")
        print(f"Processing episode {episode_to_remove} ({i+1}/{len(episodes_to_remove)})")
        print(f"{'='*50}")

        # Step 1: Remove episode files
        remove_episode_files(data_dir, video_dirs, episode_to_remove)

        # Step 2: Renumber episodes from front to back
        print(f"\nRenumbering episodes {episode_to_remove + 1} to {current_total - 1}...")
        for old_index in range(episode_to_remove + 1, current_total):
            new_index = old_index - 1
            print(f"  Renaming episode {old_index} -> {new_index}")
            rename_episode_files(data_dir, video_dirs, old_index, new_index)

        current_total -= 1

    # Step 3: Update metadata (once at the end)
    print(f"\n{'='*50}")
    print("Updating metadata...")
    print(f"{'='*50}")

    # Update episodes.jsonl - remove all deleted episodes and renumber
    new_episodes = []
    removed_set = set(episodes_to_remove)
    offset = 0

    # Read all episodes and sort by original index
    all_episodes = sorted(episode_info.values(), key=lambda x: x['episode_index'])

    for episode in all_episodes:
        orig_idx = episode['episode_index']
        if orig_idx in removed_set:
            offset += 1
            continue
        episode['episode_index'] = orig_idx - offset
        new_episodes.append(episode)

    # Write updated episodes.jsonl
    with open(episodes_file, 'w') as f:
        for episode in new_episodes:
            f.write(json.dumps(episode) + '\n')

    print(f"  Updated episodes.jsonl: {len(all_episodes)} -> {len(new_episodes)} episodes")

    # Update info.json
    info['total_episodes'] = len(new_episodes)
    info['total_frames'] = info['total_frames'] - total_frames_removed
    info['total_videos'] = info['total_videos'] - total_videos_removed
    info['splits']['train'] = f"0:{len(new_episodes)}"

    with open(info_file, 'w') as f:
        json.dump(info, f, indent=4)

    print(f"  Updated info.json:")
    print(f"    - total_episodes: {total_episodes} -> {info['total_episodes']}")
    print(f"    - total_frames: {total_episodes} -> {info['total_frames']}")
    print(f"    - total_videos: {total_episodes} -> {info['total_videos']}")

    print(f"\n✓ Successfully removed {len(episodes_to_remove)} episode(s)!")
    print(f"  - Removed episodes: {sorted(episodes_to_remove)}")
    print(f"  - New total episodes: {len(new_episodes)}")

    return 0


if __name__ == "__main__":
    exit(main())
