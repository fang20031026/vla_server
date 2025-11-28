"""
Fix empty parquet files in LeRobot datasets.

This script finds and removes empty parquet files, then updates the dataset metadata.
"""
import json
import logging
from pathlib import Path
from typing import List

def find_empty_parquet_files(dataset_path: Path) -> List[Path]:
    """Find all empty parquet files in the dataset."""
    data_dir = dataset_path / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    empty_files = []
    for parquet_file in data_dir.rglob("*.parquet"):
        if parquet_file.stat().st_size == 0:
            empty_files.append(parquet_file)

    return empty_files


def remove_empty_episodes(dataset_path: Path, empty_files: List[Path]):
    """Remove empty parquet files and update metadata."""
    meta_dir = dataset_path / "meta"
    info_path = meta_dir / "info.json"
    episodes_path = meta_dir / "episodes.jsonl"

    if not info_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {info_path}")

    # Extract episode indices from filenames
    empty_episode_indices = set()
    for empty_file in empty_files:
        # Extract episode number from filename: episode_000041.parquet -> 41
        filename = empty_file.stem
        episode_idx = int(filename.split('_')[-1])
        empty_episode_indices.add(episode_idx)

        logging.info(f"Removing empty file: {empty_file}")
        empty_file.unlink()  # Delete the file

    logging.info(f"Removed {len(empty_files)} empty parquet file(s)")
    logging.info(f"Empty episode indices: {sorted(empty_episode_indices)}")

    # Update episodes.jsonl
    if episodes_path.exists():
        logging.info(f"Updating {episodes_path}")

        # Read all episodes
        episodes = []
        with open(episodes_path, 'r') as f:
            for line in f:
                episode = json.loads(line.strip())
                if episode['episode_index'] not in empty_episode_indices:
                    episodes.append(episode)
                else:
                    logging.info(f"Removing episode {episode['episode_index']} from metadata")

        # Write back
        with open(episodes_path, 'w') as f:
            for episode in episodes:
                f.write(json.dumps(episode) + '\n')

        logging.info(f"Updated episodes.jsonl: kept {len(episodes)} episodes")

    # Update info.json
    logging.info(f"Updating {info_path}")
    with open(info_path, 'r') as f:
        info = json.load(f)

    old_total = info.get('total_episodes', 0)
    new_total = old_total - len(empty_episode_indices)
    info['total_episodes'] = new_total

    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)

    logging.info(f"Updated info.json: total_episodes {old_total} -> {new_total}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Fix empty parquet files in LeRobot dataset")
    parser.add_argument("dataset_path", type=str, help="Path to the dataset (e.g., /path/to/repo_id)")
    parser.add_argument("--dry-run", action="store_true", help="Only list empty files without removing")

    args = parser.parse_args()

    dataset_path = Path(args.dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    # Find empty files
    logging.info(f"Scanning dataset: {dataset_path}")
    empty_files = find_empty_parquet_files(dataset_path)

    if not empty_files:
        logging.info("No empty parquet files found!")
        return

    logging.info(f"Found {len(empty_files)} empty parquet file(s):")
    for f in empty_files:
        logging.info(f"  - {f}")

    if args.dry_run:
        logging.info("Dry run mode - no files removed")
        return

    # Remove empty files
    remove_empty_episodes(dataset_path, empty_files)
    logging.info("Done!")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    main()
