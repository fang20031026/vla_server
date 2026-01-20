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
from multiprocessing import cpu_count
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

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
    """Convert xyz + quaternion (7D) to xyz + SO(3) (9D)."""
    rotation = R.from_quat(xyz_quat[3:7])
    so3 = rotation.as_matrix()[:2].flatten()
    return np.hstack([xyz_quat[:3], so3])


def extract_compress_file(mp4_data: h5py.Dataset) -> np.ndarray:
    """Extract frames from compressed MP4 data in HDF5."""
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

    for i, size in enumerate(rgb_size):
        jpeg_bytes = rgb_data[offset:offset + size]
        frame = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            frame_list.append(frame)
        else:
            logging.warning(f"Failed to decode JPEG frame {i}")
            frame_list.append(np.zeros((720, 1280, 3), dtype=np.uint8))
        offset += size

    return frame_list


def get_jpeg_frame_resolution(rgb_data: np.ndarray, rgb_size: np.ndarray) -> Tuple[int, int]:
    """Get resolution (height, width) from the first JPEG frame."""
    first_frame_size = int(rgb_size[0])
    jpeg_bytes = rgb_data[:first_frame_size]
    frame = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Failed to decode first JPEG frame to get resolution")
    return frame.shape[0], frame.shape[1]


def get_episode_success_flag(episode_path: Path) -> int:
    """Get the episode success flag from HDF5 file.

    Checks 'traj_success_flag' first, then 'success_flag'.
    Returns 1 if the last frame's flag is > 0, otherwise 0.
    Default to 1 (success) if no flag is found.
    """
    with h5py.File(episode_path, 'r') as f:
        for flag_key in ('traj_success_flag', 'success_flag'):
            if flag_key in f:
                flag = f[flag_key][-1]
                if hasattr(flag, '__len__'):
                    flag = flag[0]
                return 1 if float(flag) > 0 else 0
    return 1


def resize_image_with_padding(image: np.ndarray, target_size: int) -> np.ndarray:
    """Resize image to target size with aspect ratio preservation and padding.

    Args:
        image: Input image (H, W, C) in RGB format
        target_size: Target size (square)

    Returns:
        Resized image (target_size, target_size, C) with black padding
    """
    h, w = image.shape[:2]
    scale = min(target_size / h, target_size / w)
    new_h, new_w = int(h * scale), int(w * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((target_size, target_size, image.shape[2]), dtype=image.dtype)

    pad_top = (target_size - new_h) // 2
    pad_left = (target_size - new_w) // 2
    canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized

    return canvas


def extract_first_value(data) -> str:
    """Extract first string value from nested list or return string directly."""
    while isinstance(data, list) and data:
        data = data[0]
    return data if isinstance(data, str) else ""


def expand_labels_to_prompts(labels: List[Dict], length: int) -> List[str]:
    """Expand labels to a list of prompts for each frame.

    Args:
        labels: List of dicts with keys: frame(int), prompt(str), valid(bool)
        length: Total number of frames

    Returns:
        List of prompts, one per frame
    """
    prompts: List[str] = []
    last_frame = 0

    labels = sorted(labels, key=lambda x: int(x.get("frame", 0)))

    for label in labels:
        frame = max(0, min(int(label.get("frame", 0)), length))
        prompt = label.get("prompt", "None")
        valid = bool(label.get("valid", False))
        prompt = prompt if valid else "None"

        if frame > last_frame:
            prompts += [prompt] * (frame - last_frame)
            last_frame = frame

    if last_frame < length:
        prompts += ["None"] * (length - last_frame)

    if not prompts:
        prompts = ["None"] * length

    return prompts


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
    small_image_size: Optional[int] = 224
    nproc: int = 2
    nthreads: int = 2
    num_workers: int = 4
    coarse_prompt: Optional[str] = None
    replace_state_with_action: bool = False
    ros_version: int = 1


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
# Prompt Processing
# ============================================================================


def preprocess_object(obj: str) -> str:
    """Preprocess object names."""
    return OBJECT_DICT.get(obj, obj.replace("_", " "))


def write_prompts_to_hdf5(
    hdf5_path: Path,
    fine_prompts: List[str],
    coarse_prompts: List[str],
    max_retries: int = 3
) -> bool:
    """Write prompts to HDF5 file."""
    if not hdf5_path.exists():
        logging.error(f"HDF5 file not found: {hdf5_path}")
        return False

    for attempt in range(max_retries):
        try:
            with h5py.File(hdf5_path, 'r+') as f:
                dt = h5py.string_dtype(encoding="utf-8")
                for key, data in [('fine_prompt', fine_prompts), ('coarse_prompt', coarse_prompts)]:
                    if key in f:
                        del f[key]
                    f.create_dataset(key, data=data, dtype=dt)
            return True
        except OSError as e:
            if 'unable to lock file' in str(e) and attempt < max_retries - 1:
                time.sleep(0.5)
                continue
            logging.error(f"Failed to write prompts: {e}")
            return False
    return False


def apply_custom_prompt_to_files(hdf5_files: List[Path], prompt: str) -> int:
    """Apply custom prompt to all HDF5 files."""
    success_count = 0
    for hdf5_path in tqdm(hdf5_files, desc="Adding prompts"):
        with h5py.File(hdf5_path, 'r') as f:
            num_frames = f['joints_dict/joints_position_command'].shape[0]
        prompts = [prompt] * num_frames
        if write_prompts_to_hdf5(hdf5_path, prompts, prompts):
            success_count += 1
    return success_count


def build_fine_prompt(attrs: Dict) -> str:
    """Build fine-grained prompt from annotation attributes."""
    arm = extract_first_value(attrs.get("Arm", ""))
    obj = extract_first_value(attrs.get("Object", ""))
    action = extract_first_value(attrs.get("Action", ""))

    if action in ACTION_DICT:
        template = ACTION_DICT[action]
        prompt = template.format(preprocess_object(obj)) if "{}" in template else template
    else:
        prompt = f"{action} {preprocess_object(obj)}" if obj else action

    if arm:
        prompt = f"the {arm.replace('_', ' ')} {prompt}"

    return prompt.replace("_", " ")


def process_all_prompts(
    hdf5_dir: Path,
    json_dir: Optional[Path] = None,
    custom_coarse_prompt: Optional[str] = None,
    fps: int = 30
) -> int:
    """Process prompts for all HDF5 files."""
    hdf5_files = list(hdf5_dir.glob("*.hdf5"))
    if not hdf5_files:
        return 0

    json_files = list(json_dir.rglob('*.json')) if json_dir and json_dir.exists() else []

    if not json_files:
        if not custom_coarse_prompt:
            logging.error("No JSON and no custom_coarse_prompt")
            return 0
        logging.info(f"Using custom prompt: {custom_coarse_prompt}")
        return apply_custom_prompt_to_files(hdf5_files, custom_coarse_prompt)

    logging.info(f"Found {len(json_files)} JSON files")
    success_count = 0

    for json_path in tqdm(json_files, desc="Processing JSON"):
        try:
            with open(json_path, 'r') as f:
                annotations = json.load(f)
        except Exception as e:
            logging.warning(f"Failed to load {json_path}: {e}")
            continue

        if not isinstance(annotations, list) or not annotations:
            continue

        for labels in annotations:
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
                except json.JSONDecodeError:
                    result = {}

            result_annotations = result.get("annotations", [])

            # Extract coarse prompt
            coarse_prompt = custom_coarse_prompt or "Complete the task"
            if not custom_coarse_prompt:
                for ann in result_annotations:
                    if ann.get("toolName") == "textTool":
                        value = ann.get("result", [{}])[0].get("value", {})
                        if "coarse_prompt" in value:
                            coarse_prompt = value["coarse_prompt"].replace("_", " ")
                            break

            # Extract fine prompts
            fine_list = []
            for ann in result_annotations:
                if ann.get("toolName") != "videoFrameTool":
                    continue

                for label in ann.get("result", []):
                    frame_idx = int(label.get("time", 0) * fps)
                    attrs = label.get("attributes", {})

                    if not attrs or attrs.get("Data_Validity", ["valid_data"])[0] == "invalid_data":
                        fine_list.append({"frame": frame_idx, "prompt": "None", "valid": False})
                        continue

                    try:
                        prompt = build_fine_prompt(attrs)
                        fine_list.append({"frame": frame_idx, "prompt": prompt, "valid": True})
                    except Exception:
                        fine_list.append({"frame": frame_idx, "prompt": "None", "valid": False})
                break

            if not fine_list:
                continue

            with h5py.File(hdf5_path, "r") as f:
                num_frames = f["joints_dict/joints_position_command"].shape[0]

            coarse_list = [
                {"frame": int(item["frame"]), "prompt": coarse_prompt if item.get("valid") else "None", "valid": item.get("valid", False)}
                for item in fine_list
            ]

            fine_full = expand_labels_to_prompts(fine_list, num_frames)
            coarse_full = expand_labels_to_prompts(coarse_list, num_frames)

            if write_prompts_to_hdf5(hdf5_path, fine_full, coarse_full):
                success_count += 1

    return success_count


# ============================================================================
# Feature Extraction
# ============================================================================


def define_features_from_hdf5(
    hdf5_path: Path,
    _hdf5_compressed: bool,
    video_encoding: bool,
    small_image_size: Optional[int] = 224
) -> Dict:
    """Extract feature definitions from HDF5 file."""
    topics = []
    features = {}
    skip_cameras = ["torso"]

    with h5py.File(hdf5_path, "r") as f:
        f.visititems(lambda name, obj: topics.append(name) if isinstance(obj, h5py.Dataset) else None)

        for topic in topics:
            topic_parts = topic.split("/")

            if "rgb" in topic_parts and topic.endswith("/rgb"):
                if any(cam in topic for cam in skip_cameras):
                    logging.info(f"Skipping camera: {topic}")
                    continue

                sample = f[topic]
                height, width = _get_image_dimensions(f, topic, sample)
                if height is None:
                    continue

                feature_key = topic.replace("/", ".")
                features[feature_key] = {
                    "dtype": "video" if video_encoding else "image",
                    "shape": (3, height, width),
                    "names": ["channel", "height", "width"],
                }

                if small_image_size:
                    features[f"{feature_key}_{small_image_size}"] = {
                        "dtype": "video" if video_encoding else "image",
                        "shape": (3, small_image_size, small_image_size),
                        "names": ["channel", "height", "width"],
                    }

            elif "compress_len" in topic_parts or "timestamp" in topic or "rgb_size" in topic:
                continue

            elif "joints_dict" in topic_parts:
                topic_key = topic.replace("/", ".")
                if topic_key in ASTRIBOT_FEATURES:
                    features[topic_key] = {
                        "dtype": str(f[topic][0].dtype),
                        "shape": f[topic][0].shape,
                        "names": ASTRIBOT_FEATURES[topic_key],
                    }

            elif "poses_dict" in topic_parts:
                features["cartesian_so3_dict.cartesian_pose_state"] = {
                    "dtype": str(f[topic][0].dtype),
                    "shape": (34,),
                    "names": ASTRIBOT_FEATURES["cartesian_so3_dict.cartesian_pose_state"],
                }

            elif "command_poses_dict" in topic_parts:
                features["cartesian_so3_dict.cartesian_pose_command"] = {
                    "dtype": str(f[topic][0].dtype),
                    "shape": (34,),
                    "names": ASTRIBOT_FEATURES["cartesian_so3_dict.cartesian_pose_command"],
                }

    return features


def _get_image_dimensions(
    f: h5py.File,
    topic: str,
    sample: h5py.Dataset
) -> Tuple[Optional[int], Optional[int]]:
    """Get image dimensions from HDF5 dataset."""
    if "height" in sample.attrs and "width" in sample.attrs:
        return int(sample.attrs["height"]), int(sample.attrs["width"])

    rgb_size_key = topic.replace("/rgb", "/rgb_size")
    if rgb_size_key in f:
        try:
            height, width = get_jpeg_frame_resolution(sample[:], f[rgb_size_key][:])
            logging.info(f"Detected JPEG sequence for {topic}: {width}x{height}")
            return height, width
        except ValueError as e:
            logging.warning(f"Failed to get resolution for {topic}: {e}")
            return None, None

    logging.warning(f"Skipping {topic}: no height/width attrs and no rgb_size found")
    return None, None


# ============================================================================
# Cartesian Pose Extraction (ROS1 and ROS2)
# ============================================================================


def _extract_cartesian_pose_ros1(file: h5py.File, frame_idx: int, is_command: bool) -> np.ndarray:
    """Extract cartesian pose from HDF5 file using ROS1 format."""
    prefix = 'command_poses_dict' if is_command else 'poses_dict'
    joint_key = 'joints_position_command' if is_command else 'joints_position_state'

    torso = xyz_quat_to_so3(file[f'{prefix}/astribot_torso'][frame_idx])
    left_hand = xyz_quat_to_so3(file[f'{prefix}/astribot_arm_left'][frame_idx])
    left_g = file[f'{prefix}/astribot_gripper_left'][frame_idx]
    right_hand = xyz_quat_to_so3(file[f'{prefix}/astribot_arm_right'][frame_idx])
    right_g = file[f'{prefix}/astribot_gripper_right'][frame_idx]
    head = file[f'joints_dict/{joint_key}'][frame_idx][-2:]
    chassis = file[f'joints_dict/{joint_key}'][frame_idx][:3]

    return np.concatenate([torso, left_hand, left_g, right_hand, right_g, head, chassis])


def _extract_cartesian_pose_ros2(file: h5py.File, frame_idx: int, is_command: bool) -> np.ndarray:
    """Extract cartesian pose from HDF5 file using ROS2 format."""
    prefix = 'command_poses_dict' if is_command else 'poses_dict'
    joint_key = 'joints_position_command' if is_command else 'joints_position_state'

    merge_pose = file[f'{prefix}/merge_pose'][frame_idx]
    joint_pose = file[f'joints_dict/{joint_key}'][frame_idx]

    torso = xyz_quat_to_so3(merge_pose[7:14])
    left_hand = xyz_quat_to_so3(merge_pose[14:21])
    left_g = np.atleast_1d(joint_pose[14])
    right_hand = xyz_quat_to_so3(merge_pose[21:28])
    right_g = np.atleast_1d(joint_pose[22])
    head = joint_pose[-2:]
    chassis = joint_pose[:3]

    return np.concatenate([torso, left_hand, left_g, right_hand, right_g, head, chassis])


# ============================================================================
# Frame Extraction
# ============================================================================


def _load_all_frames(
    file: h5py.File,
    features: Dict,
    hdf5_compressed: bool,
    small_image_size: Optional[int]
) -> Dict[str, List[np.ndarray]]:
    """Load all image frames from HDF5 file."""
    total_frames = {}

    for feature_id in features:
        if small_image_size and f"_{small_image_size}" in feature_id:
            continue

        feature_name_hd5 = feature_id.replace(".", "/")
        if not feature_name_hd5.endswith("/rgb"):
            continue

        rgb_size_key = feature_name_hd5.replace("/rgb", "/rgb_size")
        if rgb_size_key in file:
            rgb_data = file[feature_name_hd5][:]
            rgb_size = file[rgb_size_key][:]
            total_frames[feature_name_hd5] = extract_jpeg_frames(rgb_data, rgb_size)
        elif hdf5_compressed:
            total_frames[feature_name_hd5] = extract_compress_file(file[feature_name_hd5])
        else:
            total_frames[feature_name_hd5] = np.array(file[feature_name_hd5])

    return total_frames


def _extract_single_frame(
    file: h5py.File,
    frame_idx: int,
    features: Dict,
    total_frames: Dict[str, List[np.ndarray]],
    small_image_size: Optional[int],
    replace_state_with_action: bool,
    extract_pose_fn
) -> Dict:
    """Extract a single frame's data."""
    frame = {}

    for feature_id in features:
        feature_name_hd5 = feature_id.replace(".", "/")

        if feature_name_hd5.endswith("/rgb") or (small_image_size and f"_{small_image_size}" in feature_id):
            if small_image_size and f"_{small_image_size}" in feature_id:
                original_feature_hd5 = feature_id.replace(f"_{small_image_size}", "").replace(".", "/")
                original_image = total_frames[original_feature_hd5][frame_idx]
                rgb_image = original_image[..., ::-1]
                frame[feature_id] = resize_image_with_padding(rgb_image, small_image_size)
            else:
                image = total_frames[feature_name_hd5][frame_idx]
                frame[feature_id] = image[..., ::-1]

        elif 'prompt' in feature_id:
            if feature_name_hd5 in file:
                text = file[feature_name_hd5][frame_idx].decode('utf-8')
                text_list = [ord(char) for char in text] + [32] * max(0, 128 - len(text))
                frame[feature_id] = torch.from_numpy(np.array(text_list[:128]))

        elif feature_id == 'cartesian_so3_dict.cartesian_pose_command':
            frame[feature_id] = torch.from_numpy(extract_pose_fn(file, frame_idx, is_command=True))

        elif feature_id == 'cartesian_so3_dict.cartesian_pose_state':
            if replace_state_with_action and frame_idx > 0:
                frame[feature_id] = torch.from_numpy(extract_pose_fn(file, frame_idx - 1, is_command=True))
            else:
                frame[feature_id] = torch.from_numpy(extract_pose_fn(file, frame_idx, is_command=False))

        elif feature_name_hd5 in file:
            frame[feature_id] = torch.from_numpy(file[feature_name_hd5][frame_idx])

    return frame


def extract_episode_frames(
    episode_path: Path,
    features: Dict,
    hdf5_compressed: bool,
    small_image_size: Optional[int] = 224,
    replace_state_with_action: bool = False,
    ros_version: int = 1
) -> Generator[Tuple[Dict, List[str], str], None, None]:
    """Extract frames from a single HDF5 episode (generator version - streaming).

    Args:
        episode_path: Path to episode HDF5 file
        features: Feature definitions
        hdf5_compressed: Whether HDF5 contains compressed images
        small_image_size: Size for small resolution images
        replace_state_with_action: Replace state with previous action
        ros_version: ROS version (1 or 2)

    Yields:
        Tuple[Dict, List[str], str]: (frame, tasks, coarse_task) for each frame
    """
    extract_pose_fn = _extract_cartesian_pose_ros1 if ros_version == 1 else _extract_cartesian_pose_ros2

    with h5py.File(episode_path, "r") as file:
        total_frames = _load_all_frames(file, features, hdf5_compressed, small_image_size)
        num_frames = file["/joints_dict/joints_position_command"].shape[0]

        for frame_idx in range(num_frames):
            frame = _extract_single_frame(
                file, frame_idx, features, total_frames,
                small_image_size, replace_state_with_action, extract_pose_fn
            )

            tasks = [file['fine_prompt'][frame_idx].decode('utf-8')] if 'fine_prompt' in file else ['None']
            coarse_task = file['coarse_prompt'][frame_idx].decode('utf-8') if 'coarse_prompt' in file else 'None'

            yield frame, tasks, coarse_task


# ============================================================================
# Main Converter Class
# ============================================================================


class CompleteHDF5Converter:
    """Complete standalone converter."""

    def __init__(self, config: ConverterConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)

    def process_json_annotations(self) -> None:
        """Step 1: Process JSON annotations."""
        self.logger.info(f"\n{'=' * 60}\nStep 1: Processing JSON Annotations\n{'=' * 60}")
        hdf5_dir = self.config.raw_path / 'hdf5'
        json_dir = self.config.raw_path / 'Labels' if (self.config.raw_path / 'Labels').exists() else None
        success_count = process_all_prompts(hdf5_dir, json_dir, self.config.coarse_prompt, self.config.fps)
        self.logger.info(f"Successfully processed {success_count} HDF5 files")

    def convert_to_lerobot(self) -> None:
        """Step 2: Convert HDF5 to LeRobot format."""
        self.logger.info("=" * 60)
        self.logger.info("Step 2: Converting to LeRobot Format")
        self.logger.info("=" * 60)

        hdf5_dir = self.config.raw_path / 'hdf5'
        episode_list = list(hdf5_dir.glob("*.hdf5"))

        if not episode_list:
            self.logger.error("No HDF5 files found!")
            return

        self.logger.info(f"Found {len(episode_list)} episodes")

        features = define_features_from_hdf5(
            episode_list[0],
            self.config.hdf5_compressed,
            self.config.video_encoding,
            self.config.small_image_size
        )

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

        for idx, episode_path in enumerate(tqdm(episode_list, desc="Converting episodes")):
            self._process_episode(dataset, episode_path, features, idx, len(episode_list))

        dataset.consolidate(run_compute_stats=False)

        if self.config.small_image_size:
            self._reorganize_small_videos(dataset)

        self.logger.info("Conversion completed!")

    def _process_episode(
        self,
        dataset: LeRobotDataset,
        episode_path: Path,
        features: Dict,
        idx: int,
        total: int
    ) -> None:
        """Process a single episode."""
        try:
            self.logger.info(f"Processing {idx + 1}/{total}: {episode_path.name}")
            is_episode_success = get_episode_success_flag(episode_path)

            coarse_task = "None"
            valid_frame_num = 0

            for frame, tasks, coarse_task_frame in extract_episode_frames(
                episode_path,
                features,
                self.config.hdf5_compressed,
                self.config.small_image_size,
                self.config.replace_state_with_action,
                self.config.ros_version
            ):
                if tasks[0] == 'None':
                    continue
                coarse_task = coarse_task_frame
                valid_frame_num += 1
                dataset.add_frame_no_save(frame, tasks, coarse_task=coarse_task_frame)

            if valid_frame_num == 0:
                self.logger.warning(f"Episode {episode_path.name} has no valid frames")
                return

            dataset.save_episode_no_save(task=coarse_task, encode_videos=True, is_episode_success=is_episode_success)

        except Exception as e:
            self.logger.error(f"Failed to process {episode_path}: {e}")
            traceback.print_exc()
            dataset.episode_buffer = dataset.create_episode_buffer()

    def _reorganize_small_videos(self, dataset: LeRobotDataset) -> None:
        """Reorganize small resolution videos into separate directory structure."""
        small_size = self.config.small_image_size
        self.logger.info(f"Reorganizing {small_size}x{small_size} videos...")

        output_dir = self.config.output_path / self.config.dataset_name
        videos_dir = output_dir / "videos"
        small_videos_dir = output_dir / f"videos_{small_size}_{small_size}"

        small_features = [
            key for key in dataset.meta.features
            if f"_{small_size}" in key and dataset.meta.features[key]["dtype"] == "video"
        ]

        if not small_features:
            self.logger.info("No small resolution video features found")
            return

        self.logger.info(f"Found {len(small_features)} small resolution video features: {small_features}")

        for feature_key in small_features:
            original_feature_key = feature_key.replace(f"_{small_size}", "")
            feature_videos = list(videos_dir.rglob(f"*/{feature_key}/*.mp4"))

            if not feature_videos:
                self.logger.warning(f"No videos found for feature {feature_key}")
                continue

            self.logger.info(f"Moving {len(feature_videos)} videos for {feature_key} -> {original_feature_key}")

            for video_path in feature_videos:
                rel_path = video_path.relative_to(videos_dir)
                rel_path_str = str(rel_path).replace(feature_key, original_feature_key)
                target_path = small_videos_dir / rel_path_str
                target_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(video_path), str(target_path))

            for feature_dir in videos_dir.rglob(f"*/{feature_key}"):
                if feature_dir.is_dir() and not list(feature_dir.iterdir()):
                    feature_dir.rmdir()

        self._update_info_json(output_dir, small_size)

    def _update_info_json(self, output_dir: Path, small_size: int) -> None:
        """Update info.json with small video path."""
        info_path = output_dir / "meta" / "info.json"
        with open(info_path, 'r') as f:
            info = json.load(f)

        info[f"video_{small_size}_{small_size}_path"] = (
            f"videos_{small_size}_{small_size}/chunk-{{episode_chunk:03d}}/{{video_key}}/episode_{{episode_index:06d}}.mp4"
        )

        features_to_remove = [
            key for key in info["features"]
            if f"_{small_size}" in key and info["features"][key].get("dtype") == "video"
        ]

        for feature_key in features_to_remove:
            del info["features"][feature_key]
            self.logger.info(f"Removed feature {feature_key} from info.json")

        with open(info_path, 'w') as f:
            json.dump(info, f, indent=4)

        self.logger.info(f"Added video_{small_size}_{small_size}_path to info.json")

    def run(self) -> None:
        """Run complete conversion pipeline."""
        self.logger.info("=" * 60)
        self.logger.info("Complete HDF5 to LeRobot Converter")
        self.logger.info("=" * 60)
        self.logger.info(f"Raw Path: {self.config.raw_path}")
        self.logger.info(f"Output Path: {self.config.output_path}")
        self.logger.info(f"Dataset: {self.config.dataset_name}")
        self.logger.info(f"ROS Version: {self.config.ros_version}")
        if self.config.coarse_prompt:
            self.logger.info(f"Custom Coarse Prompt: {self.config.coarse_prompt}")
        self.logger.info("=" * 60)

        self.process_json_annotations()
        self.convert_to_lerobot()

        self.logger.info("=" * 60)
        self.logger.info("Pipeline Completed Successfully!")
        self.logger.info("=" * 60)


# ============================================================================
# CLI
# ============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Complete HDF5 to LeRobot converter")

    parser.add_argument("--raw_dir", type=Path, required=True, dest="raw_path")
    parser.add_argument("--output_dir", type=Path, required=True, dest="output_path")
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--robot_type", type=str, default="S1-stationary")
    parser.add_argument("--hdf5_compressed", action="store_true", default=True)
    parser.add_argument("--video_encoding", action="store_true", default=True)
    parser.add_argument("--small_image_size", type=int, default=0, help="Size for low-resolution videos")
    parser.add_argument("--nproc", type=int, default=2)
    parser.add_argument("--nthreads", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--coarse_prompt", type=str, default=None, help="Custom coarse prompt")
    parser.add_argument("--replace_state_with_action", action="store_true", default=False)
    parser.add_argument("--ros_version", type=int, default=1, choices=[1, 2], help="ROS version (1 or 2)")

    return parser.parse_args()


def main() -> None:
    setup_logging(level="info")
    args = parse_args()

    if args.num_workers is None:
        args.num_workers = max(1, cpu_count() - 1)

    small_image_size = args.small_image_size if args.small_image_size > 0 else None
    if small_image_size is None:
        logging.info("small_image_size=0 detected, skipping small resolution processing")

    config = ConverterConfig(
        raw_path=args.raw_path,
        output_path=args.output_path,
        dataset_name=args.dataset_name,
        fps=args.fps,
        robot_type=args.robot_type,
        hdf5_compressed=args.hdf5_compressed,
        video_encoding=args.video_encoding,
        small_image_size=small_image_size,
        nproc=args.nproc,
        nthreads=args.nthreads,
        num_workers=args.num_workers,
        coarse_prompt=args.coarse_prompt,
        replace_state_with_action=args.replace_state_with_action,
        ros_version=args.ros_version
    )

    converter = CompleteHDF5Converter(config)
    converter.run()


if __name__ == "__main__":
    main()
