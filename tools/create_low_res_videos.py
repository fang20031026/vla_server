#!/usr/bin/env python3
"""
Create low-resolution video copies for faster data loading.

This tool uses ffmpeg to resize videos in parallel, matching LeRobot's encoding parameters.

Usage:
    # Process from config file (recommended, with auto-detected parallelism)
    python tools/create_low_res_videos.py --config configs/train/example.yaml --height 224 --width 224

    # Process single dataset
    python tools/create_low_res_videos.py --dataset_path /path/to/dataset --height 224 --width 224

    # Custom parallel settings (8 workers × 4 threads = 32 total threads)
    python tools/create_low_res_videos.py --config configs/train/example.yaml \
        --height 224 --width 224 --workers 8 --ffmpeg_threads 4

    # Using shell script (with optional parallel settings)
    bash scripts/tools/create_low_res_videos.sh <config_name> [height] [width] [workers] [ffmpeg_threads]
    bash scripts/tools/create_low_res_videos.sh pi0_playblock_cfg 224 224
    bash scripts/tools/create_low_res_videos.sh pi0_playblock_cfg 224 224 8 4

Performance:
    - Uses ProcessPoolExecutor for parallel video processing
    - Auto-detects CPU cores: workers = CPU_count / ffmpeg_threads
    - Default: 2 threads per ffmpeg process to avoid over-subscription
    - Example: 32-core CPU → 16 workers × 2 threads = full utilization

Encoding Parameters (matches LeRobot):
    - Codec: libx264
    - Pixel format: yuv420p
    - CRF: 30 (balanced quality/size)
    - GOP size: 2 (fast random access)
    - No preset (ffmpeg default)
"""

import argparse
import json
import subprocess
import yaml
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

def get_video_info(video_path):
    """Get video resolution and FPS using ffprobe (fast, only for display purposes)."""
    try:
        # Get video stream info
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,r_frame_rate',
            '-of', 'json',
            str(video_path)
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        info = json.loads(result.stdout)

        stream = info['streams'][0]
        width = int(stream['width'])
        height = int(stream['height'])

        # Parse frame rate (format: "30/1")
        fps_parts = stream['r_frame_rate'].split('/')
        fps = float(fps_parts[0]) / float(fps_parts[1])

        return width, height, fps

    except subprocess.CalledProcessError as e:
        raise ValueError(f"Failed to get video info with ffprobe: {video_path}\n{e.stderr}")
    except (KeyError, ValueError, json.JSONDecodeError) as e:
        raise ValueError(f"Failed to parse video info: {video_path}\n{e}")


def resize_video(input_path, output_path, target_width, target_height, maintain_aspect=True, threads=2):
    """Resize video to target resolution using ffmpeg.

    Args:
        input_path: Input video file path
        output_path: Output video file path
        target_width: Target width
        target_height: Target height
        maintain_aspect: Whether to maintain aspect ratio with padding
        threads: Number of threads for ffmpeg encoding (default: 2)
    """
    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        if maintain_aspect:
            # Use ffmpeg to scale with aspect ratio preservation and padding
            # scale: resize to fit within target dimensions while maintaining aspect ratio
            # pad: add black bars to reach exact target dimensions, centered
            vf_filter = (
                f"scale={target_width}:{target_height}:force_original_aspect_ratio=decrease,"
                f"pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2"
            )
        else:
            # Direct resize (may distort)
            vf_filter = f"scale={target_width}:{target_height}"

        # Build ffmpeg command
        # Match LeRobot's original encoding parameters (video_utils.py::encode_video_frames)
        cmd = [
            'ffmpeg',
            '-loglevel', 'error',     # Only show errors, reduce output
            '-threads', str(threads),  # Limit threads to avoid over-subscription
            '-i', str(input_path),
            '-map', '0:v:0',          # Only map video stream (no audio)
            '-vf', vf_filter,
            '-c:v', 'libx264',        # H.264 codec (matches original)
            '-pix_fmt', 'yuv420p',    # Pixel format (matches original)
            '-preset', 'veryfast',  # Encoding speed
            '-g', '30',                # GOP size = 30 
            '-crf', '25',             # CRF = 25
            '-an',                    # Disable audio explicitly
            '-y',                     # Overwrite output file if exists
            str(output_path)
        ]
        # Note: No -preset parameter (LeRobot doesn't use it by default)

        # Run ffmpeg
        # Use subprocess.DEVNULL for stdout to avoid unnecessary buffering
        # Only capture stderr for error reporting
        subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=True
        )

    except subprocess.CalledProcessError as e:
        raise ValueError(
            f"Failed to resize video with ffmpeg: {input_path} -> {output_path}\n"
            f"Error: {e.stderr}"
        )


def process_single_video(args):
    """Process a single video (wrapper for parallel execution).

    Args:
        args: Tuple of (video_path, output_path, target_width, target_height, maintain_aspect, threads)

    Returns:
        Tuple of (success: bool, video_path, error_msg)
    """
    video_path, output_path, target_width, target_height, maintain_aspect, threads = args

    try:
        # Skip if already exists
        if output_path.exists():
            return (True, video_path, "skipped (exists)")

        # Resize video
        resize_video(video_path, output_path, target_width, target_height, maintain_aspect, threads)
        return (True, video_path, None)

    except Exception as e:
        return (False, video_path, str(e))


def update_info_json(dataset_path, suffix="_224"):
    """Update info.json to add low-resolution video path (新增，不替换)."""
    info_path = dataset_path / "meta" / "info.json"

    if not info_path.exists():
        print(f"Warning: info.json not found at {info_path}")
        return False

    try:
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


def process_datasets_from_config(config_path, target_width=224, target_height=224, maintain_aspect=True, suffix=None,
                                  max_workers=None, ffmpeg_threads=2):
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
                suffix=suffix,
                max_workers=max_workers,
                ffmpeg_threads=ffmpeg_threads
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


def process_dataset(dataset_path, target_width=224, target_height=224, maintain_aspect=True, suffix=None,
                    max_workers=None, ffmpeg_threads=2):
    """Process all videos in a LeRobot dataset with parallel execution.

    Args:
        dataset_path: Path to dataset root
        target_width: Target video width
        target_height: Target video height
        maintain_aspect: Whether to maintain aspect ratio with padding
        suffix: Output directory suffix (auto-generated if None)
        max_workers: Number of parallel workers (default: CPU count)
        ffmpeg_threads: Number of threads per ffmpeg process (default: 2)
    """
    import os

    dataset_path = Path(dataset_path)
    videos_dir = dataset_path / "videos"

    if not videos_dir.exists():
        raise ValueError(f"Videos directory not found: {videos_dir}")

    # Auto-generate suffix if not provided
    if suffix is None:
        suffix = f"_{target_width}_{target_height}"

    # Auto-detect max_workers if not provided
    if max_workers is None:
        cpu_count = os.cpu_count() or 4
        # Use CPU count / ffmpeg_threads to avoid over-subscription
        max_workers = max(1, cpu_count // ffmpeg_threads)

    # Find all video files
    video_files = list(videos_dir.rglob("*.mp4"))

    if not video_files:
        print(f"No video files found in {videos_dir}")
        return

    print(f"Found {len(video_files)} video files")
    print(f"Parallel workers: {max_workers}, FFmpeg threads per worker: {ffmpeg_threads}")

    # Get first video info
    if video_files:
        w, h, fps = get_video_info(video_files[0])
        print(f"Original resolution: {w}x{h}, FPS: {fps}")

    # Prepare tasks
    tasks = []
    for video_path in video_files:
        # Calculate output path
        relative_path = video_path.relative_to(videos_dir)
        output_path = dataset_path / f"videos{suffix}" / relative_path
        tasks.append((video_path, output_path, target_width, target_height, maintain_aspect, ffmpeg_threads))

    # Process videos in parallel
    successful = 0
    skipped = 0
    failed = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        futures = {executor.submit(process_single_video, task): task for task in tasks}

        # Progress bar
        with tqdm(total=len(tasks), desc="Converting videos") as pbar:
            for future in as_completed(futures):
                task = futures[future]
                video_path = task[0]

                try:
                    success, _, error_msg = future.result()
                    if success:
                        if error_msg == "skipped (exists)":
                            skipped += 1
                        else:
                            successful += 1
                    else:
                        failed += 1
                        tqdm.write(f"✗ Failed: {video_path.name}: {error_msg}")

                except Exception as e:
                    failed += 1
                    tqdm.write(f"✗ Exception: {video_path.name}: {e}")

                pbar.update(1)

    print(f"\nCompleted: {successful} successful, {skipped} skipped, {failed} failed")
    print(f"Output directory: {dataset_path / f'videos{suffix}'}")

    # Update info.json to add new video path
    # Important: Update even if all videos were skipped (idempotency fix)
    # This handles the case where videos exist but info.json wasn't updated previously
    if successful > 0 or skipped > 0:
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
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel workers (default: auto-detect based on CPU)"
    )
    parser.add_argument(
        "--ffmpeg_threads",
        type=int,
        default=2,
        help="Number of threads per ffmpeg process (default: 2)"
    )

    args = parser.parse_args()

    # Process based on input mode
    if args.config:
        # Process from config file
        process_datasets_from_config(
            args.config,
            target_width=args.width,
            target_height=args.height,
            maintain_aspect=not args.no_aspect,
            max_workers=args.workers,
            ffmpeg_threads=args.ffmpeg_threads
        )
    else:
        # Process single dataset
        process_dataset(
            args.dataset_path,
            target_width=args.width,
            target_height=args.height,
            maintain_aspect=not args.no_aspect,
            max_workers=args.workers,
            ffmpeg_threads=args.ffmpeg_threads
        )


if __name__ == "__main__":
    main()
