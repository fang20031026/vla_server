#!/usr/bin/env python3
"""
Complete Standalone HDF5 to LeRobot Converter

This single script handles the entire conversion pipeline:
1. Read JSON annotations
2. Add prompts to HDF5 files
3. Convert HDF5 to LeRobot dataset format

No dependencies on third_parts except the LeRobotDataset class itself.
"""

import argparse
import json
import logging
import os
import shutil
import tempfile
import time
import traceback
from dataclasses import dataclass
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import h5py
import numpy as np
import torch
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from src.utils.logging import setup_logging


# ============================================================================
# Utility Functions
# ============================================================================

def xyz_quat_to_so3(xyz_quat: np.ndarray) -> np.ndarray:
    """Convert xyz + quaternion (7D) to xyz + SO(3) (9D)"""
    x, y, z, qx, qy, qz, qw = xyz_quat

    # Quaternion to rotation matrix
    rotation = R.from_quat([qx, qy, qz, qw])
    rot_matrix = rotation.as_matrix()

    # Extract first two rows
    so3 = rot_matrix[:2].flatten()

    return np.hstack([xyz_quat[:3], so3])


def extract_compress_file(mp4_data: h5py.Dataset) -> np.ndarray:
    """Extract frames from compressed MP4 data in HDF5"""
    frame_list = []
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
        temp_path = temp_video.name
        temp_video.write(mp4_data[:])
        temp_video.flush()

    try:
        cap = cv2.VideoCapture(temp_path)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_list.append(frame)
        cap.release()
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return np.array(frame_list)


def extract_jpeg_frames(rgb_data: np.ndarray, rgb_size: np.ndarray) -> List[np.ndarray]:
    """Extract frames from JPEG sequence data in HDF5.

    Args:
        rgb_data: 1D uint8 array containing concatenated JPEG bytes
        rgb_size: 1D array containing the byte size of each JPEG frame

    Returns:
        List of decoded frames (H, W, C) in BGR format
    """
    frame_list = []
    offset = 0
    rgb_size = rgb_size.astype(int)

    for i in range(len(rgb_size)):
        jpeg_bytes = rgb_data[offset:offset + rgb_size[i]]
        frame = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            frame_list.append(frame)
        else:
            logging.warning(f"Failed to decode JPEG frame {i}")
            # Create a placeholder black frame if decode fails
            frame_list.append(np.zeros((720, 1280, 3), dtype=np.uint8))
        offset += rgb_size[i]

    return frame_list


def get_jpeg_frame_resolution(rgb_data: np.ndarray, rgb_size: np.ndarray) -> Tuple[int, int]:
    """Get resolution (height, width) from the first JPEG frame.

    Args:
        rgb_data: 1D uint8 array containing concatenated JPEG bytes
        rgb_size: 1D array containing the byte size of each JPEG frame

    Returns:
        Tuple of (height, width)
    """
    first_frame_size = int(rgb_size[0])
    jpeg_bytes = rgb_data[:first_frame_size]
    frame = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if frame is not None:
        return frame.shape[0], frame.shape[1]
    else:
        raise ValueError("Failed to decode first JPEG frame to get resolution")


def get_episode_success_flag(episode_path: Path) -> int:
    """Get the episode success flag from HDF5 file.

    Checks 'traj_success_flag' first, then 'success_flag'.
    Returns 1 if the last frame's flag is > 0, otherwise 0.
    Default to 1 (success) if no flag is found.

    Args:
        episode_path: Path to the HDF5 episode file

    Returns:
        1 if episode is successful, 0 otherwise
    """
    with h5py.File(episode_path, 'r') as f:
        # Try traj_success_flag first (trajectory-level success)
        if 'traj_success_flag' in f:
            flag = f['traj_success_flag'][-1]
            if hasattr(flag, '__len__'):
                flag = flag[0]
            return 1 if float(flag) > 0 else 0

        # Try success_flag (frame-level, use last frame)
        if 'success_flag' in f:
            flag = f['success_flag'][-1]
            if hasattr(flag, '__len__'):
                flag = flag[0]
            return 1 if float(flag) > 0 else 0

    # Default to success if no flag found
    return 1


def resize_image_with_padding(image: np.ndarray, target_size: int) -> np.ndarray:
    """Resize image to target size with aspect ratio preservation and padding

    Args:
        image: Input image (H, W, C) in RGB format
        target_size: Target size (square)

    Returns:
        Resized image (target_size, target_size, C) with black padding
    """
    h, w = image.shape[:2]

    # Calculate scaling to fit within target size
    scale = min(target_size / h, target_size / w)
    new_h, new_w = int(h * scale), int(w * scale)

    # Resize image
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Create black canvas
    canvas = np.zeros((target_size, target_size, image.shape[2]), dtype=image.dtype)

    # Calculate padding to center the image
    pad_top = (target_size - new_h) // 2
    pad_left = (target_size - new_w) // 2

    # Place resized image on canvas
    canvas[pad_top:pad_top+new_h, pad_left:pad_left+new_w] = resized

    return canvas


# ============================================================================
# Feature Definitions
# ============================================================================

class JointDim:
    CHASSIS = 3
    TORSO = 4
    LEFT_ARM = 7
    LEFT_GRIPPER = 1
    RIGHT_ARM = 7
    RIGHT_GRIPPER = 1
    HEAD = ["yaw", "pitch"]


class CartesianDim:
    TORSO = 9
    LEFT_ARM = 9
    LEFT_GRIPPER = 1
    RIGHT_ARM = 9
    RIGHT_GRIPPER = 1
    HEAD = ["yaw", "pitch"]
    CHASSIS = 3


ASTRIBOT_FEATURES = {
    "joints_dict.joints_position_state":
        [f"chassis_state_{i}" for i in range(JointDim.CHASSIS)]
        + [f"torso_state_{i}" for i in range(JointDim.TORSO)]
        + [f"left_arm_state_{i}" for i in range(JointDim.LEFT_ARM)]
        + [f"left_gripper_state_{i}" for i in range(JointDim.LEFT_GRIPPER)]
        + [f"right_arm_state_{i}" for i in range(JointDim.RIGHT_ARM)]
        + [f"right_gripper_state_{i}" for i in range(JointDim.RIGHT_GRIPPER)]
        + [f"head_state_{i}" for i in JointDim.HEAD],

    "cartesian_so3_dict.cartesian_pose_state":
        [f"torso_state_{i}" for i in range(CartesianDim.TORSO)]
        + [f"left_arm_state_{i}" for i in range(CartesianDim.LEFT_ARM)]
        + [f"left_gripper_state_{i}" for i in range(CartesianDim.LEFT_GRIPPER)]
        + [f"right_arm_state_{i}" for i in range(CartesianDim.RIGHT_ARM)]
        + [f"right_gripper_state_{i}" for i in range(CartesianDim.RIGHT_GRIPPER)]
        + [f"head_state_{i}" for i in CartesianDim.HEAD]
        + [f"chassis_state_{i}" for i in range(CartesianDim.CHASSIS)],

    "joints_dict.joints_position_command":
        [f"chassis_action_{i}" for i in range(JointDim.CHASSIS)]
        + [f"torso_action_{i}" for i in range(JointDim.TORSO)]
        + [f"left_arm_action_{i}" for i in range(JointDim.LEFT_ARM)]
        + [f"left_gripper_action_{i}" for i in range(JointDim.LEFT_GRIPPER)]
        + [f"right_arm_action_{i}" for i in range(JointDim.RIGHT_ARM)]
        + [f"right_gripper_action_{i}" for i in range(JointDim.RIGHT_GRIPPER)]
        + [f"head_action_{i}" for i in JointDim.HEAD],

    "cartesian_so3_dict.cartesian_pose_command":
        [f"torso_action_{i}" for i in range(CartesianDim.TORSO)]
        + [f"left_arm_action_{i}" for i in range(CartesianDim.LEFT_ARM)]
        + [f"left_gripper_action_{i}" for i in range(CartesianDim.LEFT_GRIPPER)]
        + [f"right_arm_action_{i}" for i in range(CartesianDim.RIGHT_ARM)]
        + [f"right_gripper_action_{i}" for i in range(CartesianDim.RIGHT_GRIPPER)]
        + [f"head_action_{i}" for i in CartesianDim.HEAD]
        + [f"chassis_action_{i}" for i in range(CartesianDim.CHASSIS)],
}


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class ConverterConfig:
    raw_path: Path
    output_path: Path
    dataset_name: str
    fps: int = 30
    robot_type: str = "S1-stationary"
    hdf5_compressed: bool = True
    video_encoding: bool = True
    small_image_size: int = 224  # Size for low-resolution videos
    nproc: int = 2
    nthreads: int = 2
    num_workers: int = 4
    coarse_prompt: Optional[str] = None  # Custom coarse prompt to override JSON extraction
    replace_state_with_action: bool = False  # Replace state with previous action (except frame 0)



# Action mappings
ACTION_DICT = {
    "grab": "pick up the {}",
    "grasp": "pick up the {}",
    "open": "open the {}",
    "close": "close the {}",
    "fold": "fold the {}",
    "fold_down": "fold down the {}",
    "wipe_up": "wipe up the {}",
    "release": "release the {}",
    "put_down": "put down the {}",
    "place": "place the {}",
    "press": "press the {}",
    "press_and_hold": "press and hold the {}",
    "pour": "pour the {}",
    "exchange": "pass {} to the other hand",
    "fold_to_the_left": "fold {} to the left",
    "fold_to_the_right": "fold {} to the right",
    "back_home": "back to home",
}

OBJECT_DICT = {
    "the_fruits_on_the_plate": "the food on the plate",
}


# ============================================================================
# Step 1: JSON Annotation Processing
# ============================================================================

def preprocess_object(obj: str) -> str:
    """Preprocess object names"""
    return OBJECT_DICT.get(obj, obj.replace("_", " "))

# ============================================================================
# Optimized Unified Prompt Processing  
# ============================================================================

def write_prompts_to_hdf5(hdf5_path, fine_prompts, coarse_prompts, max_retries=3):
    """Unified prompt writer for HDF5 (List[str] version)."""
    if not hdf5_path.exists():
        logging.error(f"HDF5 file not found: {hdf5_path}")
        return False
    for attempt in range(max_retries):
        try:
            with h5py.File(hdf5_path, 'r+') as f:
                dt = h5py.string_dtype(encoding="utf-8")
                if 'fine_prompt' in f: del f['fine_prompt']
                f.create_dataset('fine_prompt', data=fine_prompts, dtype=dt)
                if 'coarse_prompt' in f: del f['coarse_prompt']
                f.create_dataset('coarse_prompt', data=coarse_prompts, dtype=dt)
            return True
        except OSError as e:
            if 'unable to lock file' in str(e) and attempt < max_retries - 1:
                time.sleep(0.5)
                continue
            logging.error(f"Failed to write prompts: {e}")
            return False
    return False


def process_all_prompts(hdf5_dir, json_dir=None, custom_coarse_prompt=None, fps=30):
    """Process prompts for all HDF5 files."""
    hdf5_files = list(hdf5_dir.glob("*.hdf5"))
    if not hdf5_files:
        return 0
    
    # Case: no JSON annotations.
    if not json_dir or not json_dir.exists():
        if not custom_coarse_prompt:
            logging.error("No JSON and no custom_coarse_prompt")
            return 0
        logging.info(f"Using custom prompt: {custom_coarse_prompt}")
        success_count = 0
        for hdf5_path in tqdm(hdf5_files, desc="Adding prompts"):
            with h5py.File(hdf5_path, 'r') as f:
                num_frames = f['joints_dict/joints_position_command'].shape[0]
            prompts = [custom_coarse_prompt] * num_frames
            if write_prompts_to_hdf5(hdf5_path, prompts, prompts):
                success_count += 1
        return success_count
    
    # Case: with JSON annotations.
    json_files = list(json_dir.rglob('*.json'))
    if not json_files:
        if not custom_coarse_prompt:
            return 0
        success_count = 0
        for hdf5_path in tqdm(hdf5_files, desc="Adding prompts"):
            with h5py.File(hdf5_path, 'r') as f:
                num_frames = f['joints_dict/joints_position_command'].shape[0]
            prompts = [custom_coarse_prompt] * num_frames
            if write_prompts_to_hdf5(hdf5_path, prompts, prompts):
                success_count += 1
        return success_count
    
    logging.info(f"Found {len(json_files)} JSON files")
    success_count = 0
    for json_path in tqdm(json_files, desc="Processing JSON"):
        try:
            with open(json_path, 'r') as f:
                annotations = json.load(f)   # list of labels items
        except Exception as e:
            logging.warning(f"Failed to load {json_path}: {e}")
            continue

        if not isinstance(annotations, list) or len(annotations) == 0:
            continue

        for labels in annotations:
            # 1) Use each item's own fileName (do not only take [0]).
            video_name = labels.get("fileName", "")
            if not video_name:
                continue

            hdf5_name = video_name.replace(".mp4", ".hdf5").replace("label_video_", "")
            hdf5_path = hdf5_dir / hdf5_name
            if not hdf5_path.exists():
                continue

            result = labels.get("result", {})
            if isinstance(result, str):
                try:
                    result = json.loads(result)
                except:
                    result = {}

            result_annotations = result.get("annotations", [])

            # coarse
            coarse_prompt = custom_coarse_prompt if custom_coarse_prompt else "Complete the task"
            if not custom_coarse_prompt:
                for ann in result_annotations:
                    if ann.get("toolName") == "textTool":
                        value = ann.get("result", [{}])[0].get("value", {})
                        if "coarse_prompt" in value:
                            coarse_prompt = value["coarse_prompt"].replace("_", " ")
                            break
            # fine
            fine_list = []
            for ann in result_annotations:
                if ann.get("toolName") == "videoFrameTool":
                    for label in ann.get("result", []):
                        frame_idx = int(label.get("time", 0) * fps)
                        if "attributes" not in label or label["attributes"].get("Data_Validity", ["valid_data"])[0] == "invalid_data":
                            fine_list.append({"frame": frame_idx, "prompt": "None", "valid": False})
                            continue

                        attrs = label["attributes"]
                        arm = attrs.get("Arm", [""])
                        while isinstance(arm, list) and arm: arm = arm[0]
                        obj = attrs.get("Object", [""])
                        while isinstance(obj, list) and obj: obj = obj[0]
                        action = attrs.get("Action", [""])
                        while isinstance(action, list) and action: action = action[0]

                        try:
                            if action in ACTION_DICT:
                                prompt = ACTION_DICT[action].format(preprocess_object(obj)) if "{}" in ACTION_DICT[action] else ACTION_DICT[action]
                            else:
                                prompt = f"{action} {preprocess_object(obj)}" if obj else action
                            if arm:
                                prompt = f"the {arm.replace('_', ' ')} {prompt}"
                            fine_list.append({"frame": frame_idx, "prompt": prompt.replace("_", " "), "valid": True})
                        except:
                            fine_list.append({"frame": frame_idx, "prompt": "None", "valid": False})
                    break

            if not fine_list:
                continue

            # 3) Expand to num_frames using the legacy-compatible padding strategy.
            with h5py.File(hdf5_path, "r") as f:
                num_frames = f["joints_dict/joints_position_command"].shape[0]

            coarse_list = []
            for item in fine_list:
                if item.get("valid", False):
                    coarse_list.append({"frame": int(item["frame"]), "prompt": coarse_prompt, "valid": True})
                else:
                    coarse_list.append({"frame": int(item["frame"]), "prompt": "None", "valid": False})

            fine_full = expand_labels_to_prompts(fine_list, num_frames)
            coarse_full = expand_labels_to_prompts(coarse_list, num_frames)

            if write_prompts_to_hdf5(hdf5_path, fine_full, coarse_full):
                success_count += 1    
    return success_count

def define_features_from_hdf5(hdf5_path: Path, hdf5_compressed: bool, video_encoding: bool, small_image_size: int = 224) -> Dict:
    """Extract feature definitions from HDF5 file

    Args:
        hdf5_path: Path to HDF5 file
        hdf5_compressed: Whether HDF5 contains compressed images
        video_encoding: Whether to use video encoding
        small_image_size: Size for small resolution videos (default: 224)
    """
    topics = []
    features = {}

    # Cameras to skip during conversion
    SKIP_CAMERAS = ["torso"]

    with h5py.File(hdf5_path, "r") as f:
        f.visititems(lambda name, obj: topics.append(name) if isinstance(obj, h5py.Dataset) else None)

        for topic in topics:
            # Check if this is an RGB topic (e.g., images_dict/head/rgb)
            topic_parts = topic.split("/")
            if "rgb" in topic_parts and topic.endswith("/rgb"):
                # Skip specified cameras
                if any(cam in topic for cam in SKIP_CAMERAS):
                    logging.info(f"Skipping camera: {topic}")
                    continue

                sample = f[topic]

                # Try to get resolution from attributes first
                if "height" in sample.attrs and "width" in sample.attrs:
                    height = int(sample.attrs["height"])
                    width = int(sample.attrs["width"])
                else:
                    # For JPEG sequence format: get resolution from rgb_size and decode first frame
                    rgb_size_key = topic.replace("/rgb", "/rgb_size")
                    if rgb_size_key in f:
                        # JPEG sequence format
                        rgb_data = sample[:]
                        rgb_size = f[rgb_size_key][:]
                        try:
                            height, width = get_jpeg_frame_resolution(rgb_data, rgb_size)
                            logging.info(f"Detected JPEG sequence for {topic}: {width}x{height}")
                        except ValueError as e:
                            logging.warning(f"Failed to get resolution for {topic}: {e}")
                            continue
                    else:
                        logging.warning(f"Skipping {topic}: no height/width attrs and no rgb_size found")
                        continue

                # Add original resolution feature
                features[topic.replace("/", ".")] = {
                    "dtype": "video" if video_encoding else "image",
                    "shape": (3, height, width),
                    "names": ["channel", "height", "width"],
                }

                # Add small resolution feature (only if small_image_size is specified and > 0)
                if small_image_size is not None and small_image_size > 0:
                    small_key = topic.replace("/", ".") + f"_{small_image_size}"
                    features[small_key] = {
                        "dtype": "video" if video_encoding else "image",
                        "shape": (3, small_image_size, small_image_size),
                        "names": ["channel", "height", "width"],
                    }

            elif "compress_len" in topic_parts or "timestamp" in topic or "rgb_size" in topic:
                continue

            elif "joints_dict" in topic.split("/"):
                topic_key = topic.replace("/", ".")
                if topic_key not in ASTRIBOT_FEATURES:
                    continue

                features[topic_key] = {
                    "dtype": str(f[topic][0].dtype),
                    "shape": f[topic][0].shape,
                    "names": ASTRIBOT_FEATURES[topic_key],
                }

            # elif topic == "poses_dict/merge_pose":
            elif "poses_dict" in topic.split("/"):
                features["cartesian_so3_dict.cartesian_pose_state"] = {
                    "dtype": str(f[topic][0].dtype),
                    "shape": (34,),
                    "names": ASTRIBOT_FEATURES["cartesian_so3_dict.cartesian_pose_state"],
                }

            # elif topic == "command_poses_dict/merge_pose":
            elif "command_poses_dict" in topic.split("/"):
                features["cartesian_so3_dict.cartesian_pose_command"] = {
                    "dtype": str(f[topic][0].dtype),
                    "shape": (34,),
                    "names": ASTRIBOT_FEATURES["cartesian_so3_dict.cartesian_pose_command"],
                }


    return features


def extract_episode_frames(
    episode_path: Path,
    features: Dict,
    hdf5_compressed: bool,
    small_image_size: int = 224,
    replace_state_with_action: bool = False
):
    """Extract frames from a single HDF5 episode (generator version - streaming).

    Args:
        episode_path: Path to episode HDF5 file
        features: Feature definitions (includes both original and small resolution features)
        hdf5_compressed: Whether HDF5 contains compressed images (MP4) or JPEG sequence
        small_image_size: Size for small resolution images (default: 224)
        replace_state_with_action: Replace state with previous action (except frame 0)

    Yields:
        Tuple[Dict, List[str], str]: (frame, tasks, coarse_task) for each frame
    """

    with h5py.File(episode_path, "r") as file:
        # Extract images (only for original resolution features)
        # Optimization: if small_image_size is None/0, skip decoding all frames for resize.
        total_frames = {}
        for feature_id in features:
            # Skip small resolution features here - they'll be generated from originals
            if small_image_size and f"_{small_image_size}" in feature_id:
                continue

            feature_name_hd5 = feature_id.replace(".", "/")
            if feature_name_hd5.endswith("/rgb"):
                # Check if this is JPEG sequence format (has rgb_size)
                rgb_size_key = feature_name_hd5.replace("/rgb", "/rgb_size")
                if rgb_size_key in file:
                    # JPEG sequence format
                    rgb_data = file[feature_name_hd5][:]
                    rgb_size = file[rgb_size_key][:]
                    frames = extract_jpeg_frames(rgb_data, rgb_size)
                    total_frames[feature_name_hd5] = frames
                elif hdf5_compressed:
                    # MP4 compressed format
                    mp4_frames = extract_compress_file(file[feature_name_hd5])
                    total_frames[feature_name_hd5] = mp4_frames
                else:
                    # Raw numpy array format (H, W, C) per frame
                    mp4_frames = np.array(file[feature_name_hd5])
                    total_frames[feature_name_hd5] = mp4_frames

        num_frames = file["/joints_dict/joints_position_command"].shape[0]

        # Stream frames one by one.
        for frame_idx in range(num_frames):
            frame = {}

            for feature_id in features:
                feature_name_hd5 = feature_id.replace(".", "/")

                # Handle RGB images
                if feature_name_hd5.endswith("/rgb") or (small_image_size and f"_{small_image_size}" in feature_id):
                    # Check if this is a small resolution feature
                    if small_image_size and f"_{small_image_size}" in feature_id:
                        # Get the original feature name
                        original_feature_id = feature_id.replace(f"_{small_image_size}", "")
                        original_feature_hd5 = original_feature_id.replace(".", "/")

                        # Get original image and resize
                        original_image = total_frames[original_feature_hd5][frame_idx]
                        # BGR to RGB first
                        rgb_image = original_image[..., ::-1]
                        # Resize with padding
                        resized_image = resize_image_with_padding(rgb_image, small_image_size)
                        frame[feature_id] = resized_image
                    else:
                        # Original resolution image
                        image = total_frames[feature_name_hd5][frame_idx]
                        # BGR to RGB
                        frame[feature_id] = image[..., ::-1]

                elif 'prompt' in feature_id:
                    if feature_name_hd5 in file.keys():
                        text = file[feature_name_hd5][frame_idx].decode('utf-8')
                        text_list = [ord(char) for char in text]
                        text_list += [32] * (128 - len(text_list))
                        frame[feature_id] = torch.from_numpy(np.array(text_list))

                elif feature_id == 'cartesian_so3_dict.cartesian_pose_command':
                    torso = xyz_quat_to_so3(file['command_poses_dict/astribot_torso'][frame_idx])
                    left_hand = xyz_quat_to_so3(file['command_poses_dict/astribot_arm_left'][frame_idx])
                    left_g = file['command_poses_dict/astribot_gripper_left'][frame_idx]
                    right_hand = xyz_quat_to_so3(file['command_poses_dict/astribot_arm_right'][frame_idx])
                    right_g = file['command_poses_dict/astribot_gripper_right'][frame_idx]
                    head = file['joints_dict/joints_position_command'][frame_idx][-2:]
                    chassis = file['joints_dict/joints_position_command'][frame_idx][:3]

                    merge = np.concatenate([torso, left_hand, left_g, right_hand, right_g, head, chassis])
                    frame[feature_id] = torch.from_numpy(merge)

                elif feature_id == 'cartesian_so3_dict.cartesian_pose_state':
                    if replace_state_with_action and frame_idx > 0:
                        # Use previous frame's action as current state
                        prev_torso = xyz_quat_to_so3(file['command_poses_dict/astribot_torso'][frame_idx - 1])
                        prev_left_hand = xyz_quat_to_so3(file['command_poses_dict/astribot_arm_left'][frame_idx - 1])
                        prev_left_g = file['command_poses_dict/astribot_gripper_left'][frame_idx - 1]
                        prev_right_hand = xyz_quat_to_so3(file['command_poses_dict/astribot_arm_right'][frame_idx - 1])
                        prev_right_g = file['command_poses_dict/astribot_gripper_right'][frame_idx - 1]
                        prev_head = file['joints_dict/joints_position_command'][frame_idx - 1][-2:]
                        prev_chassis = file['joints_dict/joints_position_command'][frame_idx - 1][:3]

                        merge = np.concatenate([prev_torso, prev_left_hand, prev_left_g, prev_right_hand, prev_right_g, prev_head, prev_chassis])
                        frame[feature_id] = torch.from_numpy(merge)
                    else:
                        # Use actual state
                        torso = xyz_quat_to_so3(file['poses_dict/astribot_torso'][frame_idx])
                        left_hand = xyz_quat_to_so3(file['poses_dict/astribot_arm_left'][frame_idx])
                        left_g = file['poses_dict/astribot_gripper_left'][frame_idx]
                        right_hand = xyz_quat_to_so3(file['poses_dict/astribot_arm_right'][frame_idx])
                        right_g = file['poses_dict/astribot_gripper_right'][frame_idx]
                        head = file['joints_dict/joints_position_state'][frame_idx][-2:]
                        chassis = file['joints_dict/joints_position_state'][frame_idx][:3]

                        merge = np.concatenate([torso, left_hand, left_g, right_hand, right_g, head, chassis])
                        frame[feature_id] = torch.from_numpy(merge)

                elif feature_name_hd5 in file.keys():
                    frame[feature_id] = torch.from_numpy(file[feature_name_hd5][frame_idx])

            # Read fine_prompt for detailed frame-level instructions
            if 'fine_prompt' in file.keys():
                tasks = [file['fine_prompt'][frame_idx].decode('utf-8')]
            else:
                tasks = ['None']

            # Read coarse_prompt for coarse frame-level instructions
            if 'coarse_prompt' in file.keys():
                coarse_task = file['coarse_prompt'][frame_idx].decode('utf-8')
            else:
                coarse_task = 'None'

            # Yield frames lazily instead of appending to a list.
            yield frame, tasks, coarse_task


# ============================================================================
# Main Converter Class
# ============================================================================

class CompleteHDF5Converter:
    """Complete standalone converter"""

    def __init__(self, config: ConverterConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)

    def process_json_annotations(self):
        """Step 1: Process JSON annotations (optimized)."""
        self.logger.info(f"\n{'='*60}\nStep 1: Processing JSON Annotations\n{'='*60}")
        hdf5_dir = self.config.raw_path / 'hdf5'
        json_dir = self.config.raw_path / 'Labels' if (self.config.raw_path / 'Labels').exists() else None
        success_count = process_all_prompts(hdf5_dir, json_dir, self.config.coarse_prompt, self.config.fps)
        self.logger.info(f"Successfully processed {success_count} HDF5 files")

    def convert_to_lerobot(self):
        """Step 2: Convert HDF5 to LeRobot format"""
        self.logger.info("=" * 60)
        self.logger.info("Step 2: Converting to LeRobot Format")
        self.logger.info("=" * 60)

        hdf5_dir = self.config.raw_path / 'hdf5'
        episode_list = list(hdf5_dir.glob("*.hdf5"))

        if not episode_list:
            self.logger.error("No HDF5 files found!")
            return

        self.logger.info(f"Found {len(episode_list)} episodes")

        # Define features from first episode
        features = define_features_from_hdf5(
            episode_list[0],
            self.config.hdf5_compressed,
            self.config.video_encoding,
            self.config.small_image_size
        )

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

        # Process episodes
        for idx, episode_path in enumerate(tqdm(episode_list, desc="Converting episodes")):
            try:
                self.logger.info(f"Processing {idx+1}/{len(episode_list)}: {episode_path.name}")

                # Get episode success flag from HDF5
                is_episode_success = get_episode_success_flag(episode_path)

                # Streaming: read from the generator and write directly (avoid building a full frames list).
                coarse_task = "None"
                valid_frame_num = 0

                for frame, tasks, coarse_task_frame in extract_episode_frames(
                    episode_path,
                    features,
                    self.config.hdf5_compressed,
                    self.config.small_image_size,
                    self.config.replace_state_with_action
                ):
                    if tasks[0] == 'None':
                        continue
                    coarse_task = coarse_task_frame
                    valid_frame_num += 1
                    dataset.add_frame_no_save(frame, tasks, coarse_task=coarse_task_frame)

                if valid_frame_num == 0:
                    self.logger.warning(f"Episode {episode_path.name} has no valid frames")
                    continue

                dataset.save_episode_no_save(task=coarse_task, encode_videos=True, is_episode_success=is_episode_success)

            except Exception as e:
                self.logger.error(f"Failed to process {episode_path}: {e}")
                traceback.print_exc()
                # Reset episode buffer on failure to allow next episode to process
                dataset.episode_buffer = dataset.create_episode_buffer()

        # Consolidate dataset
        dataset.consolidate(run_compute_stats=False)

        # Reorganize 224x224 videos into separate directory and update info.json
        self.reorganize_small_videos(dataset, self.config.small_image_size)

        self.logger.info("✓ Conversion completed!")

    def reorganize_small_videos(self, dataset, small_image_size: int = 224):
        """Reorganize small resolution videos into separate directory structure

        Moves videos for features ending with _{small_image_size} from videos/ to videos_{small_image_size}_{small_image_size}/
        and updates info.json to include video_{small_image_size}_{small_image_size}_path
        """
        self.logger.info(f"Reorganizing {small_image_size}×{small_image_size} videos...")

        # Create target directory
        output_dir = self.config.output_path / self.config.dataset_name
        videos_dir = output_dir / "videos"
        small_videos_dir = output_dir / f"videos_{small_image_size}_{small_image_size}"

        # Find features with small resolution suffix
        small_features = [key for key in dataset.meta.features if f"_{small_image_size}" in key and dataset.meta.features[key]["dtype"] == "video"]

        if not small_features:
            self.logger.info("No small resolution video features found")
            return

        self.logger.info(f"Found {len(small_features)} small resolution video features: {small_features}")

        # Move videos for each small feature
        for feature_key in small_features:
            # Source: videos/chunk-XXX/{feature_key}/...  (e.g., images_dict.head.rgb_224)
            # Target: videos_224_224/chunk-XXX/{original_key}/...  (e.g., images_dict.head.rgb)

            # Remove the _224 suffix to get the original feature name
            original_feature_key = feature_key.replace(f"_{small_image_size}", "")

            feature_videos = list(videos_dir.rglob(f"*/{feature_key}/*.mp4"))
            if not feature_videos:
                self.logger.warning(f"No videos found for feature {feature_key}")
                continue

            self.logger.info(f"Moving {len(feature_videos)} videos for {feature_key} -> {original_feature_key}")

            for video_path in feature_videos:
                # Calculate relative path from videos/
                rel_path = video_path.relative_to(videos_dir)

                # Replace the feature_key with original_feature_key in the path
                rel_path_str = str(rel_path).replace(feature_key, original_feature_key)
                target_path = small_videos_dir / rel_path_str

                # Create target directory
                target_path.parent.mkdir(parents=True, exist_ok=True)

                # Move video
                shutil.move(str(video_path), str(target_path))

            # Remove empty source directories for this feature
            feature_dirs = list(videos_dir.rglob(f"*/{feature_key}"))
            for feature_dir in feature_dirs:
                if feature_dir.is_dir() and not list(feature_dir.iterdir()):
                    feature_dir.rmdir()

        # Update info.json to add video_{small_image_size}_{small_image_size}_path
        info_path = output_dir / "meta" / "info.json"
        with open(info_path, 'r') as f:
            info = json.load(f)

        # Add new video path key
        new_video_path_key = f"video_{small_image_size}_{small_image_size}_path"
        new_video_path = f"videos_{small_image_size}_{small_image_size}/chunk-{{episode_chunk:03d}}/{{video_key}}/episode_{{episode_index:06d}}.mp4"

        info[new_video_path_key] = new_video_path

        # Remove the _224 suffix features from the features dict
        # since the videos in videos_224_224/ use the original feature names
        features_to_remove = []
        for feature_key in info["features"]:
            if f"_{small_image_size}" in feature_key and info["features"][feature_key].get("dtype") == "video":
                features_to_remove.append(feature_key)

        for feature_key in features_to_remove:
            del info["features"][feature_key]
            self.logger.info(f"Removed feature {feature_key} from info.json (videos use original names in videos_{small_image_size}_{small_image_size}/)")

        # Write back
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=4)

        self.logger.info(f"✓ Added {new_video_path_key} to info.json")
        self.logger.info(f"✓ {small_image_size}×{small_image_size} videos reorganized to {small_videos_dir}")
        self.logger.info(f"✓ Videos use original feature names (without _{small_image_size} suffix)")

    def run(self):
        """Run complete conversion pipeline"""
        self.logger.info("=" * 60)
        self.logger.info("Complete HDF5 to LeRobot Converter")
        self.logger.info("=" * 60)
        self.logger.info(f"Raw Path: {self.config.raw_path}")
        self.logger.info(f"Output Path: {self.config.output_path}")
        self.logger.info(f"Dataset: {self.config.dataset_name}")
        if self.config.coarse_prompt is not None:
            self.logger.info(f"Custom Coarse Prompt: {self.config.coarse_prompt}")
        self.logger.info("=" * 60)

        # Step 1: Process annotations
        self.process_json_annotations()

        # Step 2: Convert to LeRobot
        self.convert_to_lerobot()

        self.logger.info("=" * 60)
        self.logger.info("✓ Pipeline Completed Successfully!")
        self.logger.info("=" * 60)


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Complete HDF5 to LeRobot converter")

    parser.add_argument("--raw_dir", type=Path, required=True, dest="raw_path")
    parser.add_argument("--output_dir", type=Path, required=True, dest="output_path")
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--robot_type", type=str, default="S1-stationary")
    parser.add_argument("--hdf5_compressed", action="store_true", default=True)
    parser.add_argument("--video_encoding", action="store_true", default=True)
    parser.add_argument("--small_image_size", type=int, default=0, help="Size for low-resolution videos (default: 224)")
    parser.add_argument("--nproc", type=int, default=2)
    parser.add_argument("--nthreads", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--coarse_prompt", type=str, default=None, help="Custom coarse prompt to override JSON extraction")
    parser.add_argument("--replace_state_with_action", action="store_true", default=False, help="Replace state with previous action (except frame 0)")

    return parser.parse_args()


def main():
    setup_logging(level="info")
    args = parse_args()

    if args.num_workers is None:
        args.num_workers = max(1, cpu_count() - 1)

    # Optimization: treat small_image_size=0 as None to skip low-resolution processing.
    if args.small_image_size == 0:
        args.small_image_size = None
        logging.info("small_image_size=0 detected, skipping small resolution processing for faster conversion")

    config = ConverterConfig(
        raw_path=args.raw_path,
        output_path=args.output_path,
        dataset_name=args.dataset_name,
        fps=args.fps,
        robot_type=args.robot_type,
        hdf5_compressed=args.hdf5_compressed,
        video_encoding=args.video_encoding,
        small_image_size=args.small_image_size,
        nproc=args.nproc,
        nthreads=args.nthreads,
        num_workers=args.num_workers,
        coarse_prompt=args.coarse_prompt,
        replace_state_with_action=args.replace_state_with_action
    )

    converter = CompleteHDF5Converter(config)
    converter.run()


if __name__ == "__main__":
    main()
