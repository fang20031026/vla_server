#!/usr/bin/env python3
"""
Create low-resolution video copies for faster data loading.

This tool uses ffmpeg to resize videos in parallel, matching LeRobot's encoding parameters.

Usage:
    # Process from config file (recommended, with auto-detected parallelism)
    python tools/create_low_res_videos.py --config configs/train/example.yaml --height 224 --width 224

    # Process single dataset
    python tools/create_low_res_videos.py --dataset_path /path/to/dataset --height 224 --width 224

    # Custom parallel settings (8 workers x 4 threads = 32 total threads)
    python tools/create_low_res_videos.py --config configs/train/example.yaml \
        --height 224 --width 224 --workers 8 --ffmpeg_threads 4

    # Using shell script (with optional parallel settings)
    bash scripts/tools/create_low_res_videos.sh -c <config_path> [-H height] [-W width]

Performance:
    - Uses ProcessPoolExecutor for parallel video processing
    - Auto-detects CPU cores: workers = CPU_count / ffmpeg_threads
    - Default: 2 threads per ffmpeg process to avoid over-subscription

Encoding Parameters (matches LeRobot):
    - Codec: libx264
    - Pixel format: yuv420p
    - CRF: 22 (balanced quality/size)
    - GOP size: 2 (fast random access)
"""

import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml
from tqdm import tqdm

# FFmpeg encoding parameters (matches LeRobot's video_utils.py)
FFMPEG_CODEC = "libx264"
FFMPEG_PIX_FMT = "yuv420p"
FFMPEG_CRF = "22"
FFMPEG_GOP = "2"


def get_video_info(video_path: Path) -> tuple[int, int, float]:
    """Get video resolution and FPS using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-of", "json",
        str(video_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    stream = json.loads(result.stdout)["streams"][0]

    fps_num, fps_den = map(float, stream["r_frame_rate"].split("/"))
    return int(stream["width"]), int(stream["height"]), fps_num / fps_den


def resize_video(
    input_path: Path,
    output_path: Path,
    target_width: int,
    target_height: int,
    maintain_aspect: bool = True,
    threads: int = 2
) -> None:
    """Resize video to target resolution using ffmpeg."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if maintain_aspect:
        vf_filter = (
            f"scale={target_width}:{target_height}:force_original_aspect_ratio=decrease,"
            f"pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2"
        )
    else:
        vf_filter = f"scale={target_width}:{target_height}"

    cmd = [
        "ffmpeg", "-loglevel", "error",
        "-threads", str(threads),
        "-i", str(input_path),
        "-map", "0:v:0",
        "-vf", vf_filter,
        "-c:v", FFMPEG_CODEC,
        "-pix_fmt", FFMPEG_PIX_FMT,
        "-g", FFMPEG_GOP,
        "-crf", FFMPEG_CRF,
        "-an", "-y",
        str(output_path)
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=True)


def process_single_video(args: tuple) -> tuple[bool, Path, str | None]:
    """Process a single video (wrapper for parallel execution)."""
    video_path, output_path, target_width, target_height, maintain_aspect, threads = args

    if output_path.exists():
        return True, video_path, "skipped (exists)"

    try:
        resize_video(video_path, output_path, target_width, target_height, maintain_aspect, threads)
        return True, video_path, None
    except Exception as e:
        return False, video_path, str(e)


def update_info_json(dataset_path: Path, suffix: str) -> bool:
    """Update info.json to add low-resolution video path."""
    info_path = dataset_path / "meta" / "info.json"

    if not info_path.exists():
        print(f"Warning: info.json not found at {info_path}")
        return False

    with open(info_path, "r") as f:
        info = json.load(f)

    if "video_path" not in info:
        print("Warning: 'video_path' key not found in info.json")
        return False

    new_key = f"video{suffix}_path"
    if new_key in info:
        print(f"Note: '{new_key}' already exists in info.json, skipping update")
        return True

    original_video_path = info["video_path"]
    info[new_key] = original_video_path.replace("videos/", f"videos{suffix}/")

    with open(info_path, "w") as f:
        json.dump(info, f, indent=4)

    print(f"\nUpdated {info_path}")
    print(f"  Added: '{new_key}' = '{info[new_key]}'")
    print(f"  Original 'video_path' remains: '{original_video_path}'")
    return True


def check_dataset_processed(dataset_path: Path, suffix: str) -> bool:
    """Check if dataset has already been processed."""
    videos_dir = dataset_path / f"videos{suffix}"
    info_path = dataset_path / "meta" / "info.json"

    if not videos_dir.exists() or not info_path.exists():
        return False

    try:
        with open(info_path, "r") as f:
            info = json.load(f)
        return f"video{suffix}_path" in info
    except Exception:
        return False


def load_datasets_from_config(config_path: Path) -> list[Path]:
    """Load dataset paths from training config file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    robot_datasets = config.get("robot_datasets", [])
    if not robot_datasets:
        raise ValueError("No 'robot_datasets' found in config")

    dataset_paths = []
    for dataset_config in robot_datasets:
        dataset_root = Path(dataset_config.get("dataset_root", ""))
        for repo_id_entry in dataset_config.get("repo_id_list", []):
            dataset_paths.append(dataset_root / repo_id_entry[0])

    return dataset_paths


def generate_suffix(width: int, height: int) -> str:
    """Generate suffix string from dimensions."""
    return f"_{width}_{height}"


def process_dataset(
    dataset_path: Path,
    target_width: int = 224,
    target_height: int = 224,
    maintain_aspect: bool = True,
    suffix: str | None = None,
    max_workers: int | None = None,
    ffmpeg_threads: int = 2
) -> None:
    """Process all videos in a LeRobot dataset with parallel execution."""
    dataset_path = Path(dataset_path)
    videos_dir = dataset_path / "videos"

    if not videos_dir.exists():
        raise ValueError(f"Videos directory not found: {videos_dir}")

    suffix = suffix or generate_suffix(target_width, target_height)

    if max_workers is None:
        cpu_count = os.cpu_count() or 4
        max_workers = max(1, cpu_count // ffmpeg_threads)

    video_files = list(videos_dir.rglob("*.mp4"))
    if not video_files:
        print(f"No video files found in {videos_dir}")
        return

    print(f"Found {len(video_files)} video files")
    print(f"Parallel workers: {max_workers}, FFmpeg threads per worker: {ffmpeg_threads}")

    w, h, fps = get_video_info(video_files[0])
    print(f"Original resolution: {w}x{h}, FPS: {fps}")

    tasks = [
        (
            video_path,
            dataset_path / f"videos{suffix}" / video_path.relative_to(videos_dir),
            target_width, target_height, maintain_aspect, ffmpeg_threads
        )
        for video_path in video_files
    ]

    successful, skipped, failed = 0, 0, 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_video, task): task[0] for task in tasks}

        with tqdm(total=len(tasks), desc="Converting videos") as pbar:
            for future in as_completed(futures):
                video_path = futures[future]
                try:
                    success, _, error_msg = future.result()
                    if success:
                        if error_msg == "skipped (exists)":
                            skipped += 1
                        else:
                            successful += 1
                    else:
                        failed += 1
                        tqdm.write(f"Failed: {video_path.name}: {error_msg}")
                except Exception as e:
                    failed += 1
                    tqdm.write(f"Exception: {video_path.name}: {e}")
                pbar.update(1)

    print(f"\nCompleted: {successful} successful, {skipped} skipped, {failed} failed")
    print(f"Output directory: {dataset_path / f'videos{suffix}'}")

    if successful > 0 or skipped > 0:
        update_info_json(dataset_path, suffix)


def process_datasets_from_config(
    config_path: str | Path,
    target_width: int = 224,
    target_height: int = 224,
    maintain_aspect: bool = True,
    max_workers: int | None = None,
    ffmpeg_threads: int = 2
) -> None:
    """Process all datasets from a training config file."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    suffix = generate_suffix(target_width, target_height)

    print(f"Loading datasets from config: {config_path}")
    dataset_paths = load_datasets_from_config(config_path)
    print(f"Found {len(dataset_paths)} datasets to process\n")

    processed, skipped, failed = 0, 0, 0

    for dataset_path in dataset_paths:
        print(f"\n{'=' * 80}")
        print(f"Processing dataset: {dataset_path}")
        print(f"{'=' * 80}")

        if not dataset_path.exists():
            print(f"Dataset path does not exist, skipping: {dataset_path}")
            failed += 1
            continue

        if check_dataset_processed(dataset_path, suffix):
            print(f"Dataset already processed (videos{suffix}/ exists and info.json has key), skipping")
            skipped += 1
            continue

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
            print(f"Failed to process dataset: {e}")
            failed += 1

    print(f"\n{'=' * 80}")
    print("Processing Summary:")
    print(f"  Total datasets: {len(dataset_paths)}")
    print(f"  Processed: {processed}")
    print(f"  Skipped (already processed): {skipped}")
    print(f"  Failed: {failed}")
    print(f"{'=' * 80}")


def main() -> None:
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(description="Create low-resolution video copies")

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--config", type=str, help="Path to training config file")
    input_group.add_argument("--dataset_path", type=str, help="Path to single LeRobot dataset")

    parser.add_argument("--height", type=int, default=224, help="Target height (default: 224)")
    parser.add_argument("--width", type=int, default=224, help="Target width (default: 224)")
    parser.add_argument("--no_aspect", action="store_true", help="Disable aspect ratio preservation")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel workers")
    parser.add_argument("--ffmpeg_threads", type=int, default=2, help="Threads per ffmpeg process")

    args = parser.parse_args()

    common_kwargs = {
        "target_width": args.width,
        "target_height": args.height,
        "maintain_aspect": not args.no_aspect,
        "max_workers": args.workers,
        "ffmpeg_threads": args.ffmpeg_threads
    }

    if args.config:
        process_datasets_from_config(args.config, **common_kwargs)
    else:
        process_dataset(args.dataset_path, **common_kwargs)


if __name__ == "__main__":
    main()
