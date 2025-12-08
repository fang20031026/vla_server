#!/usr/bin/env python3
"""
Create low-resolution video copies for faster data loading.

Usage:
    # Process from config file (recommended)
    python tools/create_low_res_videos.py --config configs/train/example.yaml --height 224 --width 224

    # Process single dataset
    python tools/create_low_res_videos.py --dataset_path /path/to/dataset --height 224 --width 224

    # Using shell script
    bash scripts/tools/create_low_res_videos.sh <config_name> [height] [width]
    bash scripts/tools/create_low_res_videos.sh pi0_playblock_cfg 224 224
"""

import argparse
import cv2
import json
import shutil
import yaml
from pathlib import Path
from tqdm import tqdm


def get_video_info(video_path):
    """Get video resolution and frame count."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.release()
    return width, height, fps, frame_count


def resize_video(input_path, output_path, target_width, target_height, maintain_aspect=True):
    """Resize video to target resolution."""
    # Open input video
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {input_path}")

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Calculate output size
    if maintain_aspect:
        # Resize with padding to maintain aspect ratio
        scale = min(target_width / orig_width, target_height / orig_height)
        new_width = int(orig_width * scale)
        new_height = int(orig_height * scale)
        out_width = target_width
        out_height = target_height
    else:
        # Direct resize (may distort)
        new_width = target_width
        new_height = target_height
        out_width = target_width
        out_height = target_height

    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (out_width, out_height)
    )

    if not out.isOpened():
        raise ValueError(f"Cannot create output video: {output_path}")

    # Process frames
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize frame
        if maintain_aspect:
            # Resize and pad
            resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)

            # Create black canvas
            canvas = np.zeros((out_height, out_width, 3), dtype=np.uint8)

            # Calculate padding
            y_offset = (out_height - new_height) // 2
            x_offset = (out_width - new_width) // 2

            # Place resized frame on canvas
            canvas[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized

            out.write(canvas)
        else:
            # Direct resize
            resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
            out.write(resized)

        frame_count += 1

    cap.release()
    out.release()

    return frame_count


def update_info_json(dataset_path, suffix="_224"):
    """Update info.json to add low-resolution video path (新增，不替换)."""
    info_path = dataset_path / "meta" / "info.json"

    if not info_path.exists():
        print(f"Warning: info.json not found at {info_path}")
        return False

    try:
        import json

        # Read existing info
        with open(info_path, 'r') as f:
            info = json.load(f)

        # Check if video_path exists
        if "video_path" not in info:
            print("Warning: 'video_path' key not found in info.json")
            return False

        # Get original video_path
        original_video_path = info["video_path"]

        # Create new key name: video_224_path
        new_key = f"video{suffix}_path"

        # Check if already exists
        if new_key in info:
            print(f"Note: '{new_key}' already exists in info.json, skipping update")
            return True

        # Create new path by replacing 'videos/' with 'videos_224/'
        new_video_path = original_video_path.replace("videos/", f"videos{suffix}/")

        # Add new key (不替换原有的 video_path)
        info[new_key] = new_video_path

        # Write back to file with proper formatting
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=4)

        print(f"\n✓ Updated {info_path}")
        print(f"  Added new key: '{new_key}' = '{new_video_path}'")
        print(f"  Original 'video_path' remains: '{original_video_path}'")

        return True

    except Exception as e:
        print(f"Error updating info.json: {e}")
        return False


def check_dataset_processed(dataset_path, suffix):
    """Check if dataset has already been processed.

    Returns True if both:
    1. videos{suffix} directory exists
    2. info.json contains video{suffix}_path key
    """
    dataset_path = Path(dataset_path)

    # Check if videos directory exists
    videos_dir = dataset_path / f"videos{suffix}"
    if not videos_dir.exists():
        return False

    # Check if info.json has the key
    info_path = dataset_path / "meta" / "info.json"
    if not info_path.exists():
        return False

    try:
        with open(info_path, 'r') as f:
            info = json.load(f)

        new_key = f"video{suffix}_path"
        return new_key in info
    except Exception:
        return False


def load_datasets_from_config(config_path):
    """Load dataset paths from training config file.

    Returns:
        List of dataset paths (dataset_root / repo_id)
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Extract robot_datasets
    robot_datasets = config.get('robot_datasets', [])
    if not robot_datasets:
        raise ValueError("No 'robot_datasets' found in config")

    dataset_paths = []
    for dataset_config in robot_datasets:
        dataset_root = Path(dataset_config.get('dataset_root', ''))
        repo_id_list = dataset_config.get('repo_id_list', [])

        for repo_id_entry in repo_id_list:
            # repo_id_entry is like ["path/to/dataset", 0.9]
            repo_id = repo_id_entry[0]
            dataset_path = dataset_root / repo_id
            dataset_paths.append(dataset_path)

    return dataset_paths


def process_datasets_from_config(config_path, target_width=224, target_height=224, maintain_aspect=True, suffix=None):
    """Process all datasets from a training config file."""
    # Auto-generate suffix if not provided
    if suffix is None:
        suffix = f"_{target_width}_{target_height}"

    # Load dataset paths from config
    print(f"Loading datasets from config: {config_path}")
    dataset_paths = load_datasets_from_config(config_path)
    print(f"Found {len(dataset_paths)} datasets to process\n")

    # Process each dataset
    processed = 0
    skipped = 0
    failed = 0

    for dataset_path in dataset_paths:
        print(f"\n{'='*80}")
        print(f"Processing dataset: {dataset_path}")
        print(f"{'='*80}")

        # Check if dataset exists
        if not dataset_path.exists():
            print(f"⚠ Dataset path does not exist, skipping: {dataset_path}")
            failed += 1
            continue

        # Check if already processed
        if check_dataset_processed(dataset_path, suffix):
            print(f"✓ Dataset already processed (videos{suffix}/ exists and info.json has key), skipping")
            skipped += 1
            continue

        # Process dataset
        try:
            process_dataset(
                dataset_path,
                target_width=target_width,
                target_height=target_height,
                maintain_aspect=maintain_aspect,
                suffix=suffix
            )
            processed += 1
        except Exception as e:
            print(f"✗ Failed to process dataset: {e}")
            failed += 1

    # Summary
    print(f"\n{'='*80}")
    print("Processing Summary:")
    print(f"  Total datasets: {len(dataset_paths)}")
    print(f"  ✓ Processed: {processed}")
    print(f"  ⊙ Skipped (already processed): {skipped}")
    print(f"  ✗ Failed: {failed}")
    print(f"{'='*80}")


def process_dataset(dataset_path, target_width=224, target_height=224, maintain_aspect=True, suffix=None):
    """Process all videos in a LeRobot dataset."""
    dataset_path = Path(dataset_path)
    videos_dir = dataset_path / "videos"

    if not videos_dir.exists():
        raise ValueError(f"Videos directory not found: {videos_dir}")

    # Auto-generate suffix if not provided
    if suffix is None:
        suffix = f"_{target_width}_{target_height}"

    # Find all video files
    video_files = list(videos_dir.rglob("*.mp4"))

    if not video_files:
        print(f"No video files found in {videos_dir}")
        return

    print(f"Found {len(video_files)} video files")

    # Get first video info
    if video_files:
        w, h, fps, frames = get_video_info(video_files[0])
        print(f"Original resolution: {w}x{h}, FPS: {fps}, Example frames: {frames}")

    # Process each video
    successful = 0
    failed = 0

    for video_path in tqdm(video_files, desc="Converting videos"):
        try:
            # Calculate output path
            relative_path = video_path.relative_to(videos_dir)

            # Replace the videos directory name with videos_224x224
            parts = list(relative_path.parts)
            if len(parts) > 0:
                # Create new path: videos/chunk-000/camera/episode.mp4 -> videos_224x224/chunk-000/camera/episode.mp4
                output_relative = Path(*parts)
            else:
                output_relative = relative_path

            output_path = dataset_path / f"videos{suffix}" / output_relative

            # Skip if already exists
            if output_path.exists():
                print(f"Skipping (exists): {output_relative}")
                continue

            # Resize video
            frames = resize_video(video_path, output_path, target_width, target_height, maintain_aspect)
            successful += 1

        except Exception as e:
            print(f"Failed to process {video_path}: {e}")
            failed += 1

    print(f"\nCompleted: {successful} successful, {failed} failed")
    print(f"Output directory: {dataset_path / f'videos{suffix}'}")

    # Update info.json to add new video path
    if successful > 0:
        update_info_json(dataset_path, suffix)


def main():
    parser = argparse.ArgumentParser(description="Create low-resolution video copies")

    # Create mutually exclusive group for config vs dataset_path
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--config",
        type=str,
        help="Path to training config file (e.g., configs/train/example.yaml)"
    )
    input_group.add_argument(
        "--dataset_path",
        type=str,
        help="Path to single LeRobot dataset (e.g., /path/to/lerobot_so3_data_30hz)"
    )

    parser.add_argument(
        "--height",
        type=int,
        default=224,
        help="Target height (default: 224)"
    )
    parser.add_argument(
        "--width",
        type=int,
        default=224,
        help="Target width (default: 224)"
    )
    parser.add_argument(
        "--no_aspect",
        action="store_true",
        help="Disable aspect ratio preservation (may cause distortion)"
    )

    args = parser.parse_args()

    # Import numpy here
    import numpy as np
    globals()['np'] = np

    # Process based on input mode
    if args.config:
        # Process from config file
        process_datasets_from_config(
            args.config,
            target_width=args.width,
            target_height=args.height,
            maintain_aspect=not args.no_aspect
        )
    else:
        # Process single dataset
        process_dataset(
            args.dataset_path,
            target_width=args.width,
            target_height=args.height,
            maintain_aspect=not args.no_aspect
        )


if __name__ == "__main__":
    main()
