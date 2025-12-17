#!/usr/bin/env python3
"""
Convert old Galaxea LeRobot format to v2.0 format

This script converts datasets from the old format (observation.state.* and action.*)
to the new v2.0 format (images_dict.* and joints_dict.*).

Usage:
    python convert_old_lerobot_to_v20.py \\
        --input-path /path/to/old/dataset \\
        --output-path /path/to/output \\
        --dataset-name new_dataset_name \\
        --fps 15
"""

import os
import sys
import json
import shutil
import argparse
import logging
import traceback
import torch
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm
from dataclasses import dataclass
import pandas as pd

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from third_parts.lerobot.lerobot.common.datasets.lerobot_dataset import LeRobotDataset


@dataclass
class ConverterConfig:
    """Configuration for converter"""
    input_path: Path
    output_path: Path
    dataset_name: str
    fps: int = 15
    robot_type: str = "Galaxea-R1"
    # image_size is not needed - videos are copied as-is (720x1280)
    max_episodes: Optional[int] = None


def define_v20_features(image_size: tuple = (720, 1280)):
    """Define v2.0 LeRobot features for Galaxea R1 robot

    Note: Using original video size from old format (720x1280)
    """
    features = {}

    height, width = image_size

    # RGB cameras in v2.0 format - keep original size from old format
    camera_names = ["head", "left_wrist", "right_wrist"]
    for cam in camera_names:
        features[f"images_dict.{cam}.rgb"] = {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channel"],
            "info": {
                "video.height": height,
                "video.width": width,
                "video.codec": "av1",  # Keep original codec
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": 15,
                "video.channels": 3,
                "has_audio": False,
            }
        }

    # Joint positions state (25 dimensions)
    # 6 (left arm) + 1 (left gripper) + 6 (right arm) + 1 (right gripper) + 4 (torso) + 3 (chassis) + 4 (padding)
    features["joints_dict.joints_position_state"] = {
        "dtype": "float64",
        "shape": (25,),
        "names": [
            f"left_arm_state_{i}" for i in range(6)
        ] + [
            "left_gripper_state_0"
        ] + [
            f"right_arm_state_{i}" for i in range(6)
        ] + [
            "right_gripper_state_0"
        ] + [
            f"torso_state_{i}" for i in range(4)
        ] + [
            f"chassis_state_{i}" for i in range(3)
        ] + [
            f"padding_{i}" for i in range(4)
        ],
    }

    # Joint positions command (actions)
    features["joints_dict.joints_position_command"] = {
        "dtype": "float64",
        "shape": (25,),
        "names": [
            f"left_arm_action_{i}" for i in range(6)
        ] + [
            "left_gripper_action_0"
        ] + [
            f"right_arm_action_{i}" for i in range(6)
        ] + [
            "right_gripper_action_0"
        ] + [
            f"torso_action_{i}" for i in range(4)
        ] + [
            f"chassis_action_{i}" for i in range(3)
        ] + [
            f"padding_{i}" for i in range(4)
        ],
    }

    # Cartesian SO3 state (34 dimensions) - all padding (not available in old format)
    features["cartesian_so3_dict.cartesian_pose_state"] = {
        "dtype": "float64",
        "shape": (34,),
        "names": [
            f"torso_state_padding_{i}" for i in range(9)
        ] + [
            f"left_arm_state_padding_{i}" for i in range(9)
        ] + [
            "left_gripper_state_padding_0"
        ] + [
            f"right_arm_state_padding_{i}" for i in range(9)
        ] + [
            "right_gripper_state_padding_0"
        ] + [
            "head_state_yaw_padding",
            "head_state_pitch_padding"
        ] + [
            f"chassis_state_padding_{i}" for i in range(3)
        ],
    }

    # Cartesian SO3 command (34 dimensions) - all padding (not available in old format)
    features["cartesian_so3_dict.cartesian_pose_command"] = {
        "dtype": "float64",
        "shape": (34,),
        "names": [
            f"torso_action_padding_{i}" for i in range(9)
        ] + [
            f"left_arm_action_padding_{i}" for i in range(9)
        ] + [
            "left_gripper_action_padding_0"
        ] + [
            f"right_arm_action_padding_{i}" for i in range(9)
        ] + [
            "right_gripper_action_padding_0"
        ] + [
            "head_action_yaw_padding",
            "head_action_pitch_padding"
        ] + [
            f"chassis_action_padding_{i}" for i in range(3)
        ],
    }

    return features


def load_old_dataset_info(input_path: Path) -> Dict:
    """Load info from old format dataset"""
    info_path = input_path / "meta" / "info.json"
    with open(info_path, 'r') as f:
        return json.load(f)


def load_old_episode_metadata(input_path: Path) -> List[Dict]:
    """Load episode metadata from old format"""
    episodes_path = input_path / "meta" / "episodes.jsonl"
    episodes = []
    with open(episodes_path, 'r') as f:
        for line in f:
            episodes.append(json.loads(line))
    return episodes


def load_old_tasks(input_path: Path) -> Dict[int, str]:
    """Load task mapping from old format

    Extracts only English part from bilingual tasks (format: "中文@English")
    """
    tasks_path = input_path / "meta" / "tasks.jsonl"
    tasks = {}
    with open(tasks_path, 'r') as f:
        for line in f:
            task_data = json.loads(line)
            task_text = task_data['task']

            # Extract English part if bilingual format is used
            if '@' in task_text:
                # Format: "中文@English" - take only English part
                parts = task_text.split('@')
                if len(parts) == 2:
                    task_text = parts[1].strip()

            tasks[task_data['task_index']] = task_text
    return tasks


def convert_old_frame_to_v20(old_row: pd.Series) -> Dict:
    """Convert a single frame from old format to v2.0 format

    Args:
        old_row: Row from old parquet file

    Returns:
        Frame dictionary in v2.0 format (without images, they'll be in videos)
    """
    frame = {}

    # Images are NOT included in frame dict - they'll be copied as video files directly
    # LeRobot will load them from video files based on video_path in metadata

    # State: concatenate joint states
    # Old format: observation.state.left_arm, right_arm, left_gripper, right_gripper, torso, chassis
    left_arm = np.array(old_row['observation.state.left_arm'], dtype=np.float32)  # (6,)
    right_arm = np.array(old_row['observation.state.right_arm'], dtype=np.float32)  # (6,)
    left_gripper = np.array([old_row['observation.state.left_gripper']], dtype=np.float32)  # (1,)
    right_gripper = np.array([old_row['observation.state.right_gripper']], dtype=np.float32)  # (1,)
    torso = np.array(old_row['observation.state.torso'], dtype=np.float32)  # (4,)
    chassis = np.array(old_row['observation.state.chassis'][:3], dtype=np.float32)  # Take first 3 of chassis

    # Concatenate: 6 + 1 + 6 + 1 + 4 + 3 + 4 = 25
    state = np.concatenate([
        left_arm,
        left_gripper,
        right_arm,
        right_gripper,
        torso,
        chassis,
        np.zeros(4, dtype=np.float32)  # Padding
    ])

    assert state.shape == (25,), f"State shape mismatch: {state.shape}"
    frame['joints_dict.joints_position_state'] = torch.from_numpy(state).to(torch.float64)

    # Action: concatenate joint actions
    # Old format: action.left_arm, right_arm, left_gripper, right_gripper, torso.velocities, chassis.velocities
    action_left_arm = np.array(old_row['action.left_arm'], dtype=np.float32)  # (6,)
    action_right_arm = np.array(old_row['action.right_arm'], dtype=np.float32)  # (6,)
    action_left_gripper = np.array([old_row['action.left_gripper']], dtype=np.float32)  # (1,)
    action_right_gripper = np.array([old_row['action.right_gripper']], dtype=np.float32)  # (1,)
    action_torso = np.array(old_row['action.torso.velocities'][:4], dtype=np.float32)  # Take first 4
    action_chassis = np.array(old_row['action.chassis.velocities'], dtype=np.float32)  # (3,)

    action = np.concatenate([
        action_left_arm,
        action_left_gripper,
        action_right_arm,
        action_right_gripper,
        action_torso,
        action_chassis,
        np.zeros(4, dtype=np.float32)  # Padding
    ])

    assert action.shape == (25,), f"Action shape mismatch: {action.shape}"
    frame['joints_dict.joints_position_command'] = torch.from_numpy(action).to(torch.float64)

    # Cartesian SO3 state (34D) - all padding (not available in old format)
    frame['cartesian_so3_dict.cartesian_pose_state'] = torch.zeros(34, dtype=torch.float64)

    # Cartesian SO3 command (34D) - all padding (not available in old format)
    frame['cartesian_so3_dict.cartesian_pose_command'] = torch.zeros(34, dtype=torch.float64)

    # Timestamp
    frame['timestamp'] = old_row['timestamp']

    return frame


def load_video_frames(video_path: Path, image_size: tuple) -> np.ndarray:
    """Load and resize all frames from a video file

    Returns:
        Array of shape (num_frames, height, width, 3)
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Resize
        frame_resized = cv2.resize(frame_rgb, (image_size[1], image_size[0]),
                                   interpolation=cv2.INTER_LINEAR)
        frames.append(frame_resized)

    cap.release()
    return np.array(frames, dtype=np.uint8)


class OldToV20Converter:
    def __init__(self, config: ConverterConfig):
        self.config = config
        self.logger = self.setup_logging()

    def setup_logging(self):
        """Setup logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - [%(levelname)s] - %(message)s',
            handlers=[
                logging.StreamHandler()
            ]
        )
        return logging.getLogger(__name__)

    def run(self):
        """Main conversion workflow"""
        self.logger.info("=" * 60)
        self.logger.info("Old LeRobot Format to v2.0 Converter")
        self.logger.info("=" * 60)
        self.logger.info(f"Input Path: {self.config.input_path}")
        self.logger.info(f"Output Path: {self.config.output_path}")
        self.logger.info(f"Dataset: {self.config.dataset_name}")
        self.logger.info("=" * 60)

        try:
            self.convert_dataset()
        except Exception as e:
            self.logger.error(f"Conversion failed: {e}")
            traceback.print_exc()
            sys.exit(1)

    def convert_dataset(self):
        """Convert entire dataset"""

        # Load old dataset metadata
        self.logger.info("Loading old dataset metadata...")
        old_info = load_old_dataset_info(self.config.input_path)
        old_episodes = load_old_episode_metadata(self.config.input_path)
        old_tasks = load_old_tasks(self.config.input_path)

        self.logger.info(f"Found {len(old_episodes)} episodes")
        self.logger.info(f"Found {len(old_tasks)} tasks")

        # Define v2.0 features - use original video size (720x1280)
        features = define_v20_features((720, 1280))

        # Create new dataset
        self.logger.info("Creating v2.0 dataset...")
        output_dataset_path = self.config.output_path / self.config.dataset_name

        # Check if output already exists
        if output_dataset_path.exists():
            self.logger.warning(f"Output dataset already exists: {output_dataset_path}")
            user_input = input("Delete existing dataset? (y/n): ")
            if user_input.lower() == 'y':
                self.logger.info("Deleting existing dataset...")
                shutil.rmtree(output_dataset_path)
            else:
                self.logger.error("Conversion aborted by user")
                sys.exit(1)

        dataset = LeRobotDataset.create(
            repo_id=self.config.dataset_name,
            fps=self.config.fps,
            root=self.config.output_path,
            robot_type=self.config.robot_type,
            features=features,
        )

        # Convert episodes
        self.logger.info("Converting episodes...")
        num_episodes = len(old_episodes)
        if self.config.max_episodes:
            num_episodes = min(num_episodes, self.config.max_episodes)

        for ep_idx in tqdm(range(num_episodes), desc="Converting episodes"):
            try:
                self.convert_episode(ep_idx, old_episodes[ep_idx], old_tasks, dataset)
            except Exception as e:
                self.logger.error(f"Failed to convert episode {ep_idx}: {e}")
                traceback.print_exc()
                continue

        # Consolidate
        self.logger.info("Consolidating dataset...")
        dataset.consolidate(run_compute_stats=False)

        self.logger.info("✓ Conversion completed!")

    def convert_episode(self, ep_idx: int, episode_meta: Dict, tasks: Dict, dataset: LeRobotDataset):
        """Convert a single episode"""

        # Load old parquet file
        old_data_path = self.config.input_path / "data" / f"chunk-{ep_idx // 1000:03d}" / f"episode_{ep_idx:06d}.parquet"
        df = pd.read_parquet(old_data_path)

        # Get task from first row
        coarse_task_idx = df.iloc[0]['coarse_task_index']
        coarse_task = tasks.get(coarse_task_idx, "unknown_task")

        # Convert each frame (without loading videos - we'll copy them directly)
        for _, row in df.iterrows():
            frame = convert_old_frame_to_v20(row)

            # Get fine task
            task_idx = row['task_index']
            task = tasks.get(task_idx, "unknown_task")

            # Add frame
            dataset.add_frame_no_save(frame, [task], coarse_task=coarse_task)

        # Save episode WITHOUT encoding videos (we'll copy them separately)
        dataset.save_episode_no_save(task=coarse_task, encode_videos=False)

        # Copy video files directly
        self.copy_video_files(ep_idx, dataset)

    def copy_video_files(self, ep_idx: int, dataset: LeRobotDataset):
        """Copy video files from old format to new format"""

        # Map old video keys to new ones
        video_key_mapping = {
            "observation.images.head_rgb": "images_dict.head.rgb",
            "observation.images.left_wrist_rgb": "images_dict.left_wrist.rgb",
            "observation.images.right_wrist_rgb": "images_dict.right_wrist.rgb",
        }

        old_video_dir = self.config.input_path / "videos" / f"chunk-{ep_idx // 1000:03d}"
        new_video_dir = dataset.root / "videos" / f"chunk-{ep_idx // 1000:03d}"

        for old_key, new_key in video_key_mapping.items():
            old_video_path = old_video_dir / old_key / f"episode_{ep_idx:06d}.mp4"
            new_video_path = new_video_dir / new_key / f"episode_{ep_idx:06d}.mp4"

            if old_video_path.exists():
                # Create directory if needed
                new_video_path.parent.mkdir(parents=True, exist_ok=True)

                # Copy video file
                shutil.copy2(old_video_path, new_video_path)
                self.logger.debug(f"Copied video: {old_key} -> {new_key}")
            else:
                self.logger.warning(f"Video not found: {old_video_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert old LeRobot format to v2.0")
    parser.add_argument("--input-path", type=Path, required=True,
                       help="Path to input dataset (old format)")
    parser.add_argument("--output-path", type=Path, required=True,
                       help="Path to output directory")
    parser.add_argument("--dataset-name", type=str, required=True,
                       help="Name for the new dataset")
    parser.add_argument("--fps", type=int, default=15,
                       help="Frame rate (default: 15)")
    parser.add_argument("--robot-type", type=str, default="Galaxea-R1",
                       help="Robot type identifier (default: Galaxea-R1)")
    # image-size is not needed - videos are copied as-is with original resolution
    parser.add_argument("--max-episodes", type=int, default=None,
                       help="Maximum number of episodes to convert (for testing)")

    return parser.parse_args()


def main():
    args = parse_args()

    config = ConverterConfig(
        input_path=args.input_path,
        output_path=args.output_path,
        dataset_name=args.dataset_name,
        fps=args.fps,
        robot_type=args.robot_type,
        max_episodes=args.max_episodes,
    )

    converter = OldToV20Converter(config)
    converter.run()


if __name__ == '__main__':
    main()
