#!/usr/bin/env python3
"""
RLDS (Galaxea Open World Dataset) to LeRobot Converter

Converts TFRecord-based RLDS format to LeRobot dataset format.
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
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
from dataclasses import dataclass

# Import TensorFlow for reading TFRecord
try:
    import tensorflow as tf
    import tensorflow_datasets as tfds
except ImportError:
    print("Error: TensorFlow is required for reading RLDS data.")
    print("Install with: pip install tensorflow tensorflow-datasets")
    sys.exit(1)

# Import LeRobotDataset
try:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    print("Error: Cannot import LeRobotDataset. Make sure lerobot is installed.")
    sys.exit(1)


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class ConverterConfig:
    rlds_path: Path  # Path to RLDS dataset (e.g., .../sample_r1_lite/1.0.0)
    output_path: Path  # Output directory for LeRobot dataset
    dataset_name: str  # Name of the output dataset
    fps: int = 30  # Assuming 30Hz for Galaxea robot
    robot_type: str = "Galaxea-R1"
    video_encoding: bool = True
    nproc: int = 2
    nthreads: int = 2
    max_episodes: Optional[int] = None  # Limit number of episodes (for testing)


# ============================================================================
# Feature Definitions for Galaxea R1
# ============================================================================

# RLDS action dimensions:
# 26 = 6 (left arm) + 1 (left gripper) + 6 (right arm) + 1 (right gripper) + 4 (torso) + 3 (base) + 6 (base_full, unused)
# Note: The last 6 dimensions are for base full control which we'll ignore

def define_galaxea_features():
    """Define LeRobot features for Galaxea R1 robot"""
    features = {}

    # RGB cameras - use actual RLDS image dimensions (HWC format: 224x224x3)
    # Note: Original RLDS images are 720x1280, but using 224x224 for model compatibility
    features["images_dict.head.rgb"] = {
        "dtype": "video",
        "shape": (224, 224, 3),
        "names": ["height", "width", "channel"],
        "info": {
            "video.height": 224,
            "video.width": 224,
            "video.codec": "libx264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 15,
            "video.channels": 3,
            "has_audio": False,
        }
    }

    features["images_dict.left_wrist.rgb"] = {
        "dtype": "video",
        "shape": (224, 224, 3),
        "names": ["height", "width", "channel"],
        "info": {
            "video.height": 224,
            "video.width": 224,
            "video.codec": "libx264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 15,
            "video.channels": 3,
            "has_audio": False,
        }
    }

    features["images_dict.right_wrist.rgb"] = {
        "dtype": "video",
        "shape": (224, 224, 3),
        "names": ["height", "width", "channel"],
        "info": {
            "video.height": 224,
            "video.width": 224,
            "video.codec": "libx264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 15,
            "video.channels": 3,
            "has_audio": False,
        }
    }

    # Joint positions state (26 dimensions total)
    # 6 (left arm) + 1 (left gripper) + 6 (right arm) + 1 (right gripper) + 4 (torso) + 3 (base) + 5 (padding)
    features["joints_dict.joints_position_state"] = {
        "dtype": "float32",
        "shape": (26,),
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
            f"base_state_{i}" for i in range(3)
        ] + [
            f"padding_{i}" for i in range(5)  # Last 5 dimensions padding
        ],
    }

    # Joint positions command (actions)
    features["joints_dict.joints_position_command"] = {
        "dtype": "float32",
        "shape": (26,),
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
            f"base_action_{i}" for i in range(3)
        ] + [
            f"padding_{i}" for i in range(5)  # Last 5 dimensions padding
        ],
    }

    return features


# ============================================================================
# RLDS Data Loading
# ============================================================================

def load_rlds_dataset(rlds_path: Path, max_episodes: Optional[int] = None):
    """Load RLDS dataset from TFRecord files

    Args:
        rlds_path: Path to RLDS dataset version directory (e.g., .../1.0.0/)
        max_episodes: Maximum number of episodes to load (for testing)

    Returns:
        TensorFlow dataset iterator
    """
    # Find all tfrecord files
    tfrecord_pattern = str(rlds_path / "merged_dataset_large_r1_lite-train.tfrecord-*")
    tfrecord_files = sorted(tf.io.gfile.glob(tfrecord_pattern))

    if not tfrecord_files:
        raise ValueError(f"No TFRecord files found at {rlds_path}")

    logging.info(f"Found {len(tfrecord_files)} TFRecord files")

    # Load dataset info
    dataset_info_path = rlds_path / "dataset_info.json"
    with open(dataset_info_path, 'r') as f:
        dataset_info = json.load(f)

    # Create dataset from TFRecord files
    dataset = tf.data.TFRecordDataset(tfrecord_files, compression_type='')

    # Parse function for RLDS format
    def parse_example(serialized):
        """Parse TFRecord example"""
        feature_description = {
            'steps': tf.io.FixedLenFeature([], tf.string),
        }

        parsed = tf.io.parse_single_example(serialized, feature_description)

        # Decode the nested 'steps' field
        steps_bytes = parsed['steps']

        # Note: The actual parsing depends on the exact serialization format
        # This is a simplified version and may need adjustment
        return parsed

    # For RLDS format, we use tfds.builder to properly load the data
    # However, since we don't have the builder code, we'll use a workaround

    logging.info("Loading RLDS dataset...")

    return dataset, dataset_info


def parse_rlds_episode(episode_data):
    """Parse a single RLDS episode

    Args:
        episode_data: Raw episode data from TFRecord

    Returns:
        Dictionary containing parsed episode data
    """
    # This function needs to be implemented based on the actual RLDS serialization format
    # The structure provided shows nested fields, so we need proper deserialization

    # Placeholder implementation
    steps = []

    # Extract steps from episode
    for step in episode_data['steps']:
        step_dict = {
            'observation': {
                'image_camera_head': step['observation']['image_camera_head'].numpy(),
                'image_camera_wrist_left': step['observation']['image_camera_wrist_left'].numpy(),
                'image_camera_wrist_right': step['observation']['image_camera_wrist_right'].numpy(),
                'joint_position_arm_left': step['observation']['joint_position_arm_left'].numpy(),
                'joint_position_arm_right': step['observation']['joint_position_arm_right'].numpy(),
                'joint_position_torso': step['observation']['joint_position_torso'].numpy(),
                'gripper_state_left': step['observation']['gripper_state_left'].numpy(),
                'gripper_state_right': step['observation']['gripper_state_right'].numpy(),
                'base_velocity': step['observation']['base_velocity'].numpy(),
            },
            'action': step['action'].numpy(),
            'language_instruction': step['language_instruction'].numpy().decode('utf-8'),
            'is_first': step['is_first'].numpy(),
            'is_last': step['is_last'].numpy(),
        }
        steps.append(step_dict)

    return steps


# ============================================================================
# Conversion Functions
# ============================================================================

def convert_rlds_to_lerobot_frame(rlds_step: Dict, features: Dict) -> Dict:
    """Convert a single RLDS step to LeRobot frame format

    Args:
        rlds_step: Single step from RLDS dataset
        features: LeRobot feature definitions

    Returns:
        Frame dictionary for LeRobot
    """
    frame = {}

    # Images (RGB) - keep as HWC format for LeRobot
    # RLDS images are (720, 1280, 3) uint8, LeRobot expects HWC (height, width, channel)
    obs = rlds_step['observation']

    # Head camera - keep as HWC
    head_img = obs['image_camera_head']  # (720, 1280, 3) uint8
    print(head_img.shape)
    frame['images_dict.head.rgb'] = head_img

    # Left wrist camera
    left_img = obs['image_camera_wrist_left']
    frame['images_dict.left_wrist.rgb'] = left_img

    # Right wrist camera
    right_img = obs['image_camera_wrist_right']
    frame['images_dict.right_wrist.rgb'] = right_img

    # Joint positions state
    # Concatenate: left_arm(6) + left_gripper(1) + right_arm(6) + right_gripper(1) + torso(4) + base(3) + padding(5)
    # Note: RLDS base_velocity is velocity, we need position. For now use last_action's base component
    # Total should be 26 dimensions to match action
    # Ensure all arrays are proper numpy arrays with float32 dtype
    left_arm = np.array(obs['joint_position_arm_left'], dtype=np.float32).reshape(6)
    left_gripper = np.array(obs['gripper_state_left'], dtype=np.float32).reshape(1)
    right_arm = np.array(obs['joint_position_arm_right'], dtype=np.float32).reshape(6)
    right_gripper = np.array(obs['gripper_state_right'], dtype=np.float32).reshape(1)
    torso = np.array(obs['joint_position_torso'], dtype=np.float32).reshape(4)

    # Use last_action for base state (since RLDS only has base_velocity in observation)
    last_action = obs.get('last_action', np.zeros(26, dtype=np.float32))
    last_action = np.array(last_action, dtype=np.float32).reshape(26)
    base_from_last_action = last_action[14:17]  # Extract base part from last action

    # Create state vector with explicit dtype - adjust padding to get exactly 26 dimensions
    # Current: 6+1+6+1+4+3 = 21, need 26, so padding = 5
    state = np.concatenate([
        left_arm,
        left_gripper,
        right_arm,
        right_gripper,
        torso,
        base_from_last_action,
        np.zeros(5, dtype=np.float32)  # Padding (5 instead of 6 to get 26 total)
    ]).astype(np.float32)

    # Verify shape
    assert state.shape == (26,), f"State shape mismatch: expected (26,), got {state.shape}"
    frame['joints_dict.joints_position_state'] = torch.from_numpy(state)

    # Action - ensure proper numpy array with fixed shape
    action = np.array(rlds_step['action'], dtype=np.float32).reshape(26)
    assert action.shape == (26,), f"Action shape mismatch: expected (26,), got {action.shape}"
    frame['joints_dict.joints_position_command'] = torch.from_numpy(action)

    return frame


def extract_language_instruction(rlds_step: Dict) -> Tuple[str, str]:
    """Extract language instructions from RLDS step

    RLDS format: "high level"@"low level chinese"@"low level english"

    Returns:
        (coarse_task, fine_task) tuple
    """
    lang_inst = rlds_step['language_instruction']

    # Split by '@'
    parts = lang_inst.split('@')

    if len(parts) >= 3:
        high_level = parts[0].strip()
        low_level_en = parts[2].strip()  # Use English low-level instruction
        return high_level, low_level_en
    elif len(parts) >= 1:
        high_level = parts[0].strip()
        return high_level, high_level
    else:
        return "Complete the task", "Complete the task"


# ============================================================================
# Main Converter Class
# ============================================================================

class RLDSToLeRobotConverter:
    """Convert RLDS dataset to LeRobot format"""

    def __init__(self, config: ConverterConfig):
        self.config = config
        self.setup_logging()

    def setup_logging(self):
        """Setup logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - [%(levelname)s] - %(message)s',
            handlers=[
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def run(self):
        """Run conversion pipeline"""
        self.logger.info("=" * 60)
        self.logger.info("RLDS to LeRobot Converter")
        self.logger.info("=" * 60)
        self.logger.info(f"RLDS Path: {self.config.rlds_path}")
        self.logger.info(f"Output Path: {self.config.output_path}")
        self.logger.info(f"Dataset: {self.config.dataset_name}")
        self.logger.info("=" * 60)

        # Load RLDS dataset
        self.logger.info("Loading RLDS dataset...")

        # Since TFRecord parsing is complex, we'll use tensorflow_datasets if available
        # Otherwise, we need to implement custom TFRecord parsing

        try:
            self.convert_dataset()
        except Exception as e:
            self.logger.error(f"Conversion failed: {e}")
            traceback.print_exc()
            raise

        self.logger.info("=" * 60)
        self.logger.info("✓ Conversion Completed Successfully!")
        self.logger.info("=" * 60)

    def convert_dataset(self):
        """Convert RLDS dataset to LeRobot format"""
        # Define features
        features = define_galaxea_features()

        # Create LeRobot dataset
        output_dir = self.config.output_path / self.config.dataset_name
        if output_dir.exists():
            shutil.rmtree(output_dir)

        dataset = LeRobotDataset.create(
            root=output_dir,
            repo_id=self.config.dataset_name,
            fps=self.config.fps,
            robot_type=self.config.robot_type,
            features=features,
            image_writer_threads=self.config.nthreads,
            image_writer_processes=self.config.nproc,
        )

        # Load RLDS data using tfds builder approach
        # This requires the RLDS dataset to be registered with tfds
        # For now, we'll provide a placeholder that users need to adapt

        self.logger.warning("=" * 60)
        self.logger.warning("IMPORTANT: This converter is a template!")
        self.logger.warning("You need to implement actual RLDS data loading.")
        self.logger.warning("See load_rlds_episodes() function below.")
        self.logger.warning("=" * 60)

        # Placeholder: Load episodes
        episodes = self.load_rlds_episodes()

        self.logger.info(f"Found {len(episodes)} episodes")

        # Process episodes
        for idx, episode_steps in enumerate(tqdm(episodes, desc="Converting episodes")):
            if self.config.max_episodes and idx >= self.config.max_episodes:
                break

            try:
                self.logger.info(f"Processing episode {idx+1}/{len(episodes)}")

                # Extract coarse task from first step
                coarse_task, _ = extract_language_instruction(episode_steps[0])

                # Convert each step to LeRobot frame
                for step in episode_steps:
                    frame = convert_rlds_to_lerobot_frame(step, features)
                    _, fine_task = extract_language_instruction(step)

                    # Add frame (task is a list for compatibility)
                    dataset.add_frame_no_save(frame, [fine_task], coarse_task=coarse_task)

                # Save episode
                dataset.save_episode_no_save(task=coarse_task, encode_videos=self.config.video_encoding)

            except Exception as e:
                self.logger.error(f"Failed to process episode {idx}: {e}")
                traceback.print_exc()
                # Reset episode buffer if save failed to avoid KeyError in next episode
                try:
                    dataset.reset_episode_buffer()
                except Exception as reset_error:
                    self.logger.warning(f"Failed to reset episode buffer: {reset_error}")

        # Consolidate dataset
        self.logger.info("Consolidating dataset...")
        dataset.consolidate(run_compute_stats=False)

        self.logger.info("✓ Conversion completed!")

    def load_rlds_episodes(self) -> List[List[Dict]]:
        """Load RLDS episodes from TFRecord files using tensorflow_datasets

        Returns:
            List of episodes, where each episode is a list of steps
        """
        import tensorflow_datasets as tfds

        self.logger.info("Loading RLDS dataset with tensorflow_datasets...")

        # The RLDS path structure is: .../sample_r1_lite/1.0.0/
        # We need to extract the dataset name from the path
        dataset_name = self.config.rlds_path.parent.name  # e.g., "sample_r1_lite"
        data_dir = str(self.config.rlds_path.parent.parent)  # e.g., ".../rlds"

        self.logger.info(f"Dataset name: {dataset_name}")
        self.logger.info(f"Data directory: {data_dir}")

        try:
            # Load dataset using tfds
            ds = tfds.load(dataset_name, split='train', data_dir=data_dir)
            self.logger.info("✓ Successfully loaded RLDS dataset")
        except Exception as e:
            self.logger.error(f"Failed to load RLDS dataset: {e}")
            self.logger.error("Make sure tensorflow-datasets is installed and the dataset is properly formatted")
            raise

        # Convert TensorFlow dataset to list of episodes
        episodes = []
        episode_count = 0

        self.logger.info("Converting episodes...")

        for episode in tqdm(ds, desc="Loading episodes"):
            steps = []

            # Extract each step in the episode
            for step in episode['steps']:
                step_dict = {
                    'observation': {
                        'image_camera_head': step['observation']['image_camera_head'].numpy(),
                        'image_camera_wrist_left': step['observation']['image_camera_wrist_left'].numpy(),
                        'image_camera_wrist_right': step['observation']['image_camera_wrist_right'].numpy(),
                        'joint_position_arm_left': step['observation']['joint_position_arm_left'].numpy(),
                        'joint_position_arm_right': step['observation']['joint_position_arm_right'].numpy(),
                        'joint_position_torso': step['observation']['joint_position_torso'].numpy(),
                        'gripper_state_left': step['observation']['gripper_state_left'].numpy(),
                        'gripper_state_right': step['observation']['gripper_state_right'].numpy(),
                        'base_velocity': step['observation']['base_velocity'].numpy(),
                        'last_action': step['observation']['last_action'].numpy(),
                    },
                    'action': step['action'].numpy(),
                    'language_instruction': step['language_instruction'].numpy().decode('utf-8'),
                    'is_first': step['is_first'].numpy(),
                    'is_last': step['is_last'].numpy(),
                }
                steps.append(step_dict)

            episodes.append(steps)
            episode_count += 1

            # Limit number of episodes if specified
            if self.config.max_episodes and episode_count >= self.config.max_episodes:
                self.logger.info(f"Reached max episodes limit: {self.config.max_episodes}")
                break

        self.logger.info(f"Loaded {len(episodes)} episodes")
        return episodes


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="RLDS to LeRobot converter")

    parser.add_argument("--rlds-path", type=Path, required=True,
                       help="Path to RLDS dataset version directory (e.g., .../sample_r1_lite/1.0.0)")
    parser.add_argument("--output-path", type=Path, required=True,
                       help="Output directory for LeRobot dataset")
    parser.add_argument("--dataset-name", type=str, required=True,
                       help="Name of the output LeRobot dataset")
    parser.add_argument("--fps", type=int, default=30,
                       help="Frame rate (default: 30)")
    parser.add_argument("--robot-type", type=str, default="Galaxea-R1",
                       help="Robot type identifier (default: Galaxea-R1)")
    parser.add_argument("--video-encoding", action="store_true", default=True,
                       help="Enable video encoding (default: True)")
    parser.add_argument("--no-video-encoding", dest="video_encoding", action="store_false",
                       help="Disable video encoding")
    parser.add_argument("--nproc", type=int, default=2,
                       help="Number of processes for video encoding (default: 2)")
    parser.add_argument("--nthreads", type=int, default=2,
                       help="Number of threads for video encoding (default: 2)")
    parser.add_argument("--max-episodes", type=int, default=None,
                       help="Maximum number of episodes to convert (for testing)")

    return parser.parse_args()


def main():
    args = parse_args()

    config = ConverterConfig(
        rlds_path=args.rlds_path,
        output_path=args.output_path,
        dataset_name=args.dataset_name,
        fps=args.fps,
        robot_type=args.robot_type,
        video_encoding=args.video_encoding,
        nproc=args.nproc,
        nthreads=args.nthreads,
        max_episodes=args.max_episodes,
    )

    converter = RLDSToLeRobotConverter(config)
    converter.run()


if __name__ == "__main__":
    main()
