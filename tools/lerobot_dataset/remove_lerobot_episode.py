#!/usr/bin/env python3
"""
Script to remove any episode from a LeRobot dataset and renumber subsequent episodes.
CORRECT VERSION: Rename from front to back to avoid overwriting.

This script supports multiple video directories (videos, videos_224_224, etc.) and will
automatically detect and process all of them.

Usage:
    python remove_episode.py <dataset_path> <episode_id>

Example:
    python remove_episode.py /path/to/dataset 85

The script will:
1. Detect all video directories (videos, videos_224_224, etc.)
2. Remove the specified episode's data and video files from all directories
3. Renumber subsequent episodes in data and all video directories
4. Fix episode_index inside parquet files to match new filenames
5. Update metadata (episodes.jsonl and info.json)
"""
import os
import sys
import json
import shutil
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa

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
    if len(sys.argv) != 3:
        print("Usage: python remove_episode.py <dataset_path> <episode_id>")
        print("\nExample:")
        print("  python remove_episode.py /path/to/dataset 85")
        print("\nDataset path should point to the directory containing 'data', 'videos', and 'meta' subdirectories.")
        sys.exit(1)

    dataset_root = Path(sys.argv[1])
    episode_to_remove = int(sys.argv[2])

    # Validate dataset path
    if not dataset_root.exists():
        print(f"Error: Dataset path does not exist: {dataset_root}")
        sys.exit(1)

    data_dir = dataset_root / "data"
    meta_dir = dataset_root / "meta"

    if not data_dir.exists() or not meta_dir.exists():
        print(f"Error: Invalid dataset structure. Expected 'data' and 'meta' subdirectories in {dataset_root}")
        sys.exit(1)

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
    print(f"Episode to remove: {episode_to_remove}\n")

    # Step 1: Get episode length and total episodes before removal
    episodes_file = meta_dir / "episodes.jsonl"
    episode_length = 0
    episode_found = False

    with open(episodes_file, 'r') as f:
        for line in f:
            episode = json.loads(line.strip())
            if episode['episode_index'] == episode_to_remove:
                episode_length = episode['length']
                episode_found = True
                break

    if not episode_found:
        print(f"Error: Episode {episode_to_remove} not found in episodes.jsonl")
        sys.exit(1)

    print(f"Episode {episode_to_remove} has {episode_length} frames\n")

    info_file = meta_dir / "info.json"
    with open(info_file, 'r') as f:
        info = json.load(f)

    total_episodes = info['total_episodes']
    print(f"Total episodes in dataset: {total_episodes}\n")

    # Validate episode_to_remove is within range
    if episode_to_remove < 0 or episode_to_remove >= total_episodes:
        print(f"Error: Episode {episode_to_remove} is out of range [0, {total_episodes-1}]")
        sys.exit(1)

    # Step 2: Count videos that will be removed
    videos_to_remove = get_video_paths(video_dirs, episode_to_remove)
    num_videos_removed = len(videos_to_remove)
    print(f"Will remove {num_videos_removed} video files from {len(video_dirs)} video director{'y' if len(video_dirs) == 1 else 'ies'}")

    # Step 3: Remove episode files
    remove_episode_files(data_dir, video_dirs, episode_to_remove)

    # Step 4: Renumber episodes FROM FRONT TO BACK
    # This is the KEY FIX: rename from front to back to avoid overwriting
    print(f"\nRenumbering episodes FROM FRONT TO BACK...")

    for old_index in range(episode_to_remove + 1, total_episodes):
        new_index = old_index - 1
        print(f"  Renaming episode {old_index} -> {new_index}")
        rename_episode_files(data_dir, video_dirs, old_index, new_index)

    # Step 5: Update metadata
    _, new_total = update_episodes_jsonl(meta_dir, episode_to_remove)
    update_info_json(meta_dir, new_total, episode_length, num_videos_removed)

    print("\n✓ Episode removal and renumbering complete!")
    print(f"\nFinal verification:")
    print(f"  - Episodes 0-{episode_to_remove-1}: unchanged")
    print(f"  - Episode {episode_to_remove}: deleted")
    print(f"  - Episodes {episode_to_remove+1}-{total_episodes-1}: renumbered to {episode_to_remove}-{total_episodes-2}")
    print(f"  - Parquet files: episode_index field updated to match new filenames")

if __name__ == "__main__":
    main()
