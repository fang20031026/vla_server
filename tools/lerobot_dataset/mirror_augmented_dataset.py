#!/usr/bin/env python3
"""
Mirror Augmented Dataset Generator

This script creates a mirrored (horizontally flipped) version of a LeRobot dataset
for data augmentation. It performs:
1. Copy the entire dataset to a new directory with '_flip' suffix
2. Horizontally flip all video frames
3. Swap left/right hand videos
4. Mirror action and state vectors (flip coordinates and swap left/right arms)

Usage:
    python tools/lerobot_dataset/mirror_augmented_dataset.py \
        --input-dir /path/to/dataset \
        --output-dir /path/to/output (optional, defaults to input_dir_flip)
"""

import argparse
import copy
import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.logging import setup_logging


@dataclass
class FlipConfig:
    """Configuration for mirror augmentation."""
    input_dir: Path              # Input dataset root directory
    output_dir: Path             # Output directory (defaults to input_dir_flip)
    repo_id: str                 # LeRobot dataset repo_id (e.g., lerobot_so3_data_30hz)
    max_workers: int = 4         # Number of parallel workers for video processing


# Mirror sign array for action/state transformation
# Flips y-axis positions and certain rotation components
MIRROR_SIGN = np.array(
    [1, -1, 1, 1, -1, 1, -1, 1, 1] +   # torso (9D)
    [1, -1, 1, -1, 1, 1, 1, -1, -1] + [1] +  # left arm (9D) + gripper (1D)
    [1, -1, 1, -1, 1, 1, 1, -1, -1] + [1] +  # right arm (9D) + gripper (1D)
    [-1, 1, 1, 1, 1]  # head (2D) + chassis (3D)
)


def copy_folder(source_folder: Path, target_folder: Path) -> None:
    """Copy entire folder and its contents to target path.

    Args:
        source_folder: Source folder path
        target_folder: Target folder path
    """
    logger = logging.getLogger(__name__)
    try:
        if target_folder.exists():
            shutil.rmtree(target_folder)
            logger.info(f"Target folder {target_folder} exists, deleted.")

        shutil.copytree(source_folder, target_folder)
        logger.info(f"Folder {source_folder} copied to {target_folder}.")
    except FileNotFoundError:
        logger.error(f"Source folder {source_folder} not found.")
    except PermissionError:
        logger.error(f"Permission denied for folder {source_folder}.")
    except Exception as e:
        logger.error(f"Error copying folder: {e}")


def get_video_keys_from_info(info_path: Path) -> Dict[str, List[str]]:
    """Read video feature keys from info.json.

    Args:
        info_path: Path to info.json

    Returns:
        Dict with 'left', 'right', 'other' video keys
    """
    with open(info_path, 'r') as f:
        info = json.load(f)

    features = info.get('features', {})
    video_keys = {
        'left': [],
        'right': [],
        'other': []
    }

    for key, value in features.items():
        if value.get('dtype') == 'video':
            # Classify video keys by left/right/other
            key_lower = key.lower()
            if 'left' in key_lower:
                video_keys['left'].append(key)
            elif 'right' in key_lower:
                video_keys['right'].append(key)
            else:
                video_keys['other'].append(key)

    return video_keys


def get_episode_video_paths(
    data_folder: Path,
    video_keys: Dict[str, List[str]]
) -> Tuple[List[Path], Dict[str, List[Path]]]:
    """Get parquet paths and corresponding video paths for each episode.

    Args:
        data_folder: Path to the data folder
        video_keys: Dict with 'left', 'right', 'other' video keys

    Returns:
        Tuple of (parquet_list, video_paths_dict)
        video_paths_dict maps video_key to list of video paths
    """
    p_list = []
    video_paths = {key: [] for keys in video_keys.values() for key in keys}

    for root, dirs, files in os.walk(data_folder):
        files = sorted(files)
        root_path = Path(root)
        # Get chunk directory name (e.g., chunk-000)
        chunk_dir = root_path.name

        for file in files:
            if file.endswith('.parquet'):
                p_list.append(root_path / file)
                episode_name = file.replace('.parquet', '.mp4')

                # Build video paths for each video key
                for video_key in video_paths.keys():
                    # videos/chunk-000/{video_key}/episode_000000.mp4
                    video_dir = data_folder.parent / 'videos' / chunk_dir / video_key
                    video_paths[video_key].append(video_dir / episode_name)

    return p_list, video_paths


class FlipServer:
    """Server for creating mirrored (flipped) dataset."""

    def __init__(self, config: FlipConfig):
        """Initialize FlipServer with configuration.

        Args:
            config: FlipConfig with input/output directories and settings
        """
        self.config = config
        self.logger = logging.getLogger(__name__)

        self.input_path = config.input_dir / config.repo_id
        self.output_path = config.output_dir / config.repo_id

        self.sign = MIRROR_SIGN

    def flip(self, action: np.ndarray) -> np.ndarray:
        """Mirror action/state vector by flipping coordinates and swapping arms.

        Args:
            action: Original action vector (34D)

        Returns:
            Mirrored action vector with left/right arms swapped
        """
        r_action = copy.deepcopy(action)
        r_action = r_action * self.sign

        # Swap left arm [9:19] and right arm [19:29]
        new_action = np.concatenate([
            r_action[:9],      # torso
            r_action[19:29],   # right arm -> left arm position
            r_action[9:19],    # left arm -> right arm position
            r_action[29:]      # head + chassis
        ])

        return new_action

    def flip_data(self, parquet_path: Path) -> None:
        """Flip action and state data in parquet file.

        Args:
            parquet_path: Path to the parquet file
        """
        df = pd.read_parquet(parquet_path, engine='pyarrow')

        name_list = [
            'cartesian_so3_dict.cartesian_pose_command',
            'cartesian_so3_dict.cartesian_pose_state',
        ]

        for df_name in name_list:
            if df_name in df.columns:
                df[df_name] = df[df_name].apply(self.flip)

        df.to_parquet(parquet_path, engine='pyarrow')

    def flip_videos(self, input_video_path: Path, output_video_path: Path) -> None:
        """Horizontally flip video frames.

        Args:
            input_video_path: Path to input video
            output_video_path: Path to output video
        """
        cap = cv2.VideoCapture(str(input_video_path))

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            flipped_frame = cv2.flip(frame, 1)  # 1 = horizontal flip
            out.write(flipped_frame)

        cap.release()
        out.release()

    def create_flip(self) -> None:
        """Create mirrored dataset by copying and flipping data."""
        self.logger.info("=" * 60)
        self.logger.info("Mirror Augmented Dataset Generator")
        self.logger.info("=" * 60)
        self.logger.info(f"Input path: {self.input_path}")
        self.logger.info(f"Output path: {self.output_path}")

        # Clean and create output directory
        if self.output_path.exists():
            shutil.rmtree(self.output_path)
            self.logger.info(f"Deleted existing output folder: {self.output_path}")

        self.output_path.mkdir(parents=True, exist_ok=True)

        # Copy meta, data, and videos folders
        self.logger.info("Copying dataset folders...")
        copy_folder(self.input_path / 'meta', self.output_path / 'meta')
        copy_folder(self.input_path / 'data', self.output_path / 'data')
        copy_folder(self.input_path / 'videos', self.output_path / 'videos')

        # Read video keys from info.json
        info_path = self.input_path / 'meta' / 'info.json'
        video_keys = get_video_keys_from_info(info_path)
        self.logger.info(f"Video keys - left: {video_keys['left']}, right: {video_keys['right']}, other: {video_keys['other']}")

        # Get episode paths
        p_list, video_paths = get_episode_video_paths(self.input_path / 'data', video_keys)
        self.logger.info(f"Found {len(p_list)} episodes to process")

        # Process each episode with progress bar
        for i, ori_p in enumerate(tqdm(p_list, desc="Processing episodes")):
            new_p = Path(str(ori_p).replace(str(self.input_path), str(self.output_path)))

            # Flip and swap left/right videos
            for left_key in video_keys['left']:
                for right_key in video_keys['right']:
                    ori_l = video_paths[left_key][i]
                    ori_r = video_paths[right_key][i]
                    new_l = Path(str(ori_l).replace(str(self.input_path), str(self.output_path)))
                    new_r = Path(str(ori_r).replace(str(self.input_path), str(self.output_path)))

                    # Swap left and right: left -> right position, right -> left position
                    if ori_l.exists() and ori_r.exists():
                        self.flip_videos(ori_l, new_r)  # left video -> right position (flipped)
                        self.flip_videos(ori_r, new_l)  # right video -> left position (flipped)

            # Flip other videos (head, etc.) without swapping
            for other_key in video_keys['other']:
                ori_other = video_paths[other_key][i]
                new_other = Path(str(ori_other).replace(str(self.input_path), str(self.output_path)))
                if ori_other.exists():
                    self.flip_videos(ori_other, new_other)

            # Flip parquet data
            self.flip_data(new_p)

        self.logger.info("=" * 60)
        self.logger.info("Mirror augmentation completed!")
        self.logger.info("=" * 60)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate mirrored version of LeRobot dataset for data augmentation"
    )
    parser.add_argument(
        "--input-dir", type=Path, required=True,
        help="Input dataset directory (parent of repo_id folder)"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory (defaults to input_dir_flip)"
    )
    parser.add_argument(
        "--repo-id", type=str, default="lerobot_so3_data_30hz",
        help="LeRobot dataset repo_id (subdirectory name)"
    )
    parser.add_argument(
        "--max-workers", type=int, default=4,
        help="Number of parallel workers for video processing"
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    setup_logging(level="info")
    args = parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir or Path(str(input_dir) + "_flip")

    config = FlipConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        repo_id=args.repo_id,
        max_workers=args.max_workers,
    )

    server = FlipServer(config)
    server.create_flip()


if __name__ == "__main__":
    main()
