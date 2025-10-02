# ruff: noqa
"""
Script courtesy of Raziel90 https://github.com/huggingface/lerobot/pull/586/files

Example usage
python scripts/aloha_hd5.py --raw-path ~/data/ --dataset-repo-id <hf-username>/<dataset-name> --robot-type <aloha-stationary|aloha-mobile> --fps 50 --video-encoding=false --push=false

The data will be saved locally the value of the LEROBOT_HOME environment variable. By default this is set to ~/.cache/huggingface/lerobot
If you wish to submit the dataset to the hub, you can do so by setting up the hf cli https://huggingface.co/docs/huggingface_hub/en/guides/cli and setting --push=true
"""

import argparse
import logging
import os
import json
import shutil
import traceback
import numpy as np
import time
import cv2
import h5py
import torch
import torch.nn.functional as F
import pandas as pd
import pyarrow as pa
from pathlib import Path
from lerobot.common.datasets.lerobot_dataset import LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from scipy.spatial.transform import Rotation as R

def decode_mp4_generator(video_path: str):
    """Efficiently load and decode MP4 file as a generator.

    Parameters:
    - video_path (str): Path to the MP4 file.

    Yields:
    - frame (np.ndarray): One frame at a time.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield frame
    finally:
        cap.release()

def rotate_quaternion(q):
    q = np.asarray(q)
    # rotation_q = np.array([-0.5, -0.5, 0.5, 0.5])
    rotation_q = np.array([-0.707, 0.0, 0.0, 0.707])

    x1, y1, z1, w1 = q[:,0], q[:,1], q[:,2], q[:,3]
    x2, y2, z2, w2 = rotation_q

    x = x1 * w2 + w1 * x2 + y1 * z2 - z1 * y2 # x
    y = y1 * w2 + w1 * y2 + z1 * x2 - x1 * z2 # y
    z = z1 * w2 + w1 * z2 + x1 * y2 - y1 * x2 # z
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2 # w

    return np.stack([x, y, z, w], axis=1)

def quat_to_so3(quaternions):
    """
    将四元数转换为 SO(3) 表示（旋转矩阵的前两行）
    :param quaternions: (n, 4) 的四元数数组，格式为 [qx, qy, qz, qw]
    :return: (n, 6) 的 SO(3) 表示数组，每行包含旋转矩阵的前两行
    """
    # 创建 Rotation 对象
    rotation = R.from_quat(quaternions)
    # 将四元数转换为旋转矩阵
    rotation_matrices = rotation.as_matrix()
    # 提取旋转矩阵的前两行
    so3 = rotation_matrices[:, :2, :].reshape(rotation_matrices.shape[0], -1)
    return so3

def T44_to_so3(T44: np.ndarray) -> np.ndarray:
    """
    Convert a 4x4 transformation matrix to a so3 pose.
    """
    position = T44[:, :3, 3]

    # 对齐astribot
    matrix = T44[:, :3, :3]
    quaternion = R.from_matrix(matrix).as_quat()
    quaternion = rotate_quaternion(quaternion)
    so3 = quat_to_so3(quaternion)
    xyz_so3 = np.hstack([position, so3])
    return xyz_so3
    # print("xyz_so3", xyz_so3.shape)

    # mat23 = T44[:, :2, :3]
    
    # return np.concatenate([position, mat23.reshape(-1, 6)], axis=-1)

def extract_episode_frames(
    episode_path: str | Path, features: dict[str, dict], image_compressed: bool
) -> list[list[dict[str, torch.Tensor]]] | None:
    """
    Extract frames from an episode stored in an HDF5 file.
    Parameters
    ----------
    episode_path : str or Path
        Path to the HDF5 file containing the episode data.
    features : dict of str to dict
        Dictionary where keys are feature identifiers and values are dictionaries with feature details.
    image_compressed : bool
        Flag indicating whether the images are stored in a compressed format.
    Returns
    -------
    list of dict of str to torch.Tensor
        List of frames, where each frame is a dictionary mapping feature identifiers to tensors.
    """

    groups = []
    
    path = episode_path.parent
    if not (path / "write_complete.flag").exists():
        print(f"'write_complete.flag' not found in {path}")
        return
    
    # 载入npy数据
    data_dict = {}
    npy_dict = {}
    npy_files = path.rglob('*.npy')
    for file in npy_files:
        key_name = file.stem
        npy_dict[key_name] = np.load(file)
    
    num_frames_state = npy_dict['left-joint_pos'].shape[0]
    
    # 对齐到0-100
    npy_dict['left-gripper_pos'] = npy_dict['left-gripper_pos'] * 100
    npy_dict['right-gripper_pos'] = npy_dict['right-gripper_pos'] * 100
    npy_dict['action-left-pos'][:, 6:7] = npy_dict['action-left-pos'][:, 6:7] * 100
    npy_dict['action-right-pos'][:, 6:7] = npy_dict['action-right-pos'][:, 6:7] * 100

    data_dict['joints_dict.joints_position_state'] = np.concatenate((np.zeros((num_frames_state, 7)), npy_dict['left-joint_pos'], np.zeros((num_frames_state, 1)),
                                                                    npy_dict['left-gripper_pos'], npy_dict['right-joint_pos'], np.zeros((num_frames_state, 1)),
                                                                    npy_dict['right-gripper_pos'], np.zeros((num_frames_state, 2))), axis=1)
    data_dict['joints_dict.joints_position_command'] = np.concatenate((np.zeros((num_frames_state, 7)), npy_dict['action-left-pos'][:, 0:6], np.zeros((num_frames_state, 1)), npy_dict['action-left-pos'][:, 6:7],
                                                                    npy_dict['action-right-pos'][:, 0:6], np.zeros((num_frames_state, 1)), npy_dict['action-right-pos'][:, 6:7], np.zeros((num_frames_state, 2))), axis=1)
    data_dict['cartesian_so3_dict.cartesian_pose_command'] = np.concatenate((np.zeros((num_frames_state, 9)), T44_to_so3(npy_dict['action-left-pose']), npy_dict['action-left-pos'][:, 6:7], T44_to_so3(npy_dict['action-right-pose']), npy_dict['action-right-pos'][:, 6:7], np.zeros((num_frames_state, 5))), axis=1)
    data_dict['cartesian_so3_dict.cartesian_pose_state'] = np.concatenate((np.zeros((num_frames_state, 9)), T44_to_so3(npy_dict['left-joint_pose']), npy_dict['left-gripper_pos'], T44_to_so3(npy_dict['right-joint_pose']), npy_dict['right-gripper_pos'], np.zeros((num_frames_state, 5))), axis=1)
    # 载入MP4数据
    mp4_files = path.rglob('*.mp4')
    for file in mp4_files:
        if '._' in str(file):
            continue
        key_name = file.stem.split("_")[0]
        key_name = 'head' if key_name == "top" else key_name
        image = torch.from_numpy(np.array(list(decode_mp4_generator(file))))
        if image.shape[1] != 480:
            image = image.permute(0, 3, 1, 2)
            resized_data = F.interpolate(image, size=(480, 640), mode='bilinear', align_corners=False)
            image = resized_data.permute(0, 2, 3, 1)  # 形状变为 (n, 480, 640, 3)
        
        data_dict[f'images_dict.{key_name}.rgb'] = image
        
    # 处理annotation中的prompt和split_list
    with open(episode_path, "r") as f:
        data = json.load(f)
    annotations = data["annotations"]
    for annotation in annotations:
        # 处理prompt
        text = annotation["label"]
        text_list = [ord(char) for char in text]
        text_list = text_list + [32]*(128-len(text_list))
        encode_prompt = torch.from_numpy(np.array(text_list))
        frames = []
        if annotation["type"] == "segment":
            for frame_idx in range(annotation["from_frame"], annotation["to_frame"]):
                result_dict = {
                    'prompt': encode_prompt
                }
                for key in data_dict.keys():
                    result_dict[key] = data_dict[key][frame_idx]
                
                # 将处理好的result_dict加入frames
                frames.append(result_dict)
        
        groups.append(frames)
    return groups

def define_features(encode_as_video: bool = True) -> dict[str, dict]:
    """
    Define features from an HDF5 file.
    Parameters
    ----------
    hdf5_file_path : Path
        The path to the HDF5 file.
    image_compressed : bool, optional
        Whether the images are compressed, by default True.
    encode_as_video : bool, optional
        Whether to encode images as video or as images, by default True.
    Returns
    -------
    dict[str, dict]
        A dictionary where keys are topic names and values are dictionaries
        containing feature information such as dtype, shape, and names.
    """

    # Initialize lists to store topics and features
    features = {}
    
    features["images_dict.head.rgb"] = {
        "dtype": "video" if encode_as_video else "image",
        "shape": [
            3,
            480,
            640
        ],
        "names": [
            "channel",
            "height",
            "width",
        ],
    }
    features["images_dict.left.rgb"] = {
        "dtype": "video" if encode_as_video else "image",
        "shape": [
            3,
            480,
            640
        ],
        "names": [
            "channel",
            "height",
            "width",
        ],
    }
    features["images_dict.right.rgb"] = {
        "dtype": "video" if encode_as_video else "image",
        "shape": [
            3,
            480,
            640
        ],
        "names": [
            "channel",
            "height",
            "width",
        ],
    }
    features["joints_dict.joints_position_state"] = {
        "dtype": "float64",
        "shape": [
            25
        ],
        "names": [
            "chassis_padding_0",
            "chassis_padding_1",
            "chassis_padding_2",
            "torso_padding_0",
            "torso_padding_1",
            "torso_padding_2",
            "torso_padding_3",
            "left_arm_state_0",
            "left_arm_state_1",
            "left_arm_state_2",
            "left_arm_state_3",
            "left_arm_state_4",
            "left_arm_state_5",
            "left_arm_padding_6",
            "left_gripper_state_0",
            "right_arm_state_0",
            "right_arm_state_1",
            "right_arm_state_2",
            "right_arm_state_3",
            "right_arm_state_4",
            "right_arm_state_5",
            "right_arm_padding_6",
            "right_gripper_state_0",
            "head_padding_yaw",
            "head_padding_pitch",
        ]
    }
    features["joints_dict.joints_position_command"] = {
        "dtype": "float64",
        "shape": [
            25
        ],
        "names": [
            "chassis_padding_0",
            "chassis_padding_1",
            "chassis_padding_2",
            "torso_padding_0",
            "torso_padding_1",
            "torso_padding_2",
            "torso_padding_3",
            "left_arm_action_0",
            "left_arm_action_1",
            "left_arm_action_2",
            "left_arm_action_3",
            "left_arm_action_4",
            "left_arm_action_5",
            "left_arm_padding_6",
            "left_gripper_action_0",
            "right_arm_action_0",
            "right_arm_action_1",
            "right_arm_action_2",
            "right_arm_action_3",
            "right_arm_action_4",
            "right_arm_action_5",
            "right_arm_padding_6",
            "right_gripper_action_0",
            "head_padding_yaw",
            "head_padding_pitch",
        ]
    }
    features["cartesian_so3_dict.cartesian_pose_command"] = {
        "dtype": "float64",
        "shape": [
            34
        ],
        "names": [
            "torso_padding_0",
            "torso_padding_1",
            "torso_padding_2",
            "torso_padding_3",
            "torso_padding_4",
            "torso_padding_5",
            "torso_padding_6",
            "torso_padding_7",
            "torso_padding_8",
            "left_arm_action_0",
            "left_arm_action_1",
            "left_arm_action_2",
            "left_arm_action_3",
            "left_arm_action_4",
            "left_arm_action_5",
            "left_arm_action_6",
            "left_arm_action_7",
            "left_arm_action_8",
            "left_gripper_action_0",
            "right_arm_action_0",
            "right_arm_action_1",
            "right_arm_action_2",
            "right_arm_action_3",
            "right_arm_action_4",
            "right_arm_action_5",
            "right_arm_action_6",
            "right_arm_action_7",
            "right_arm_action_8",
            "right_gripper_action_0",
            "head_padding_yaw",
            "head_padding_pitch",
            "chassis_padding_x",
            "chassis_padding_y",
            "chassis_padding_yaw",
        ]
    }
    features["cartesian_so3_dict.cartesian_pose_state"] = {
        "dtype": "float64",
        "shape": [
            34
        ],
        "names": [
            "torso_padding_0",
            "torso_padding_1",
            "torso_padding_2",
            "torso_padding_3",
            "torso_padding_4",
            "torso_padding_5",
            "torso_padding_6",
            "torso_padding_7",
            "torso_padding_8",
            "left_arm_state_0",
            "left_arm_state_1",
            "left_arm_state_2",
            "left_arm_state_3",
            "left_arm_state_4",
            "left_arm_state_5",
            "left_arm_state_6",
            "left_arm_state_7",
            "left_arm_state_8",
            "left_gripper_state_0",
            "right_arm_state_0",
            "right_arm_state_1",
            "right_arm_state_2",
            "right_arm_state_3",
            "right_arm_state_4",
            "right_arm_state_5",
            "right_arm_state_6",
            "right_arm_state_7",
            "right_arm_state_8",
            "right_gripper_state_0",
            "head_padding_yaw",
            "head_padding_pitch",
            "chassis_padding_x",
            "chassis_padding_y",
            "chassis_padding_yaw",
        ]
    }
    return features


class DatasetConverter:
    """
    A class to convert datasets to Lerobot format.
    Parameters
    ----------
    raw_path : Path or str
        The path to the raw dataset.
    dataset_repo_id : str
        The repository ID where the dataset will be stored.
    fps : int
        Frames per second for the dataset.
    robot_type : str, optional
        The type of robot, by default "".
    encode_as_videos : bool, optional
        Whether to encode images as videos, by default True.
    image_compressed : bool, optional
        Whether the images are compressed, by default True.
    image_writer_processes : int, optional
        Number of processes for writing images, by default 0.
    image_writer_threads : int, optional
        Number of threads for writing images, by default 0.
    Methods
    -------
    extract_episode(episode_path, task_description='')
        Extracts frames from a single episode and saves it with a description.
    extract_episodes(episode_description='')
        Extracts frames from all episodes and saves them with a description.
    push_dataset_to_hub(dataset_tags=None, private=False, push_videos=True, license="apache-2.0")
        Pushes the dataset to the Hugging Face Hub.
    init_lerobot_dataset()
        Initializes the Lerobot dataset.
    """

    def __init__(
        self,
        raw_path: Path | str,
        root_path: Path | str,
        dataset_repo_id: str,
        prompt_path: str,
        fps: int,
        epoch_num: int = -1,
        robot_type: str = "",
        encode_as_videos: bool = True,
        image_compressed: bool = True,
        image_writer_processes: int = 0,
        image_writer_threads: int = 0,
    ):
        self.raw_path = raw_path if isinstance(raw_path, Path) else Path(raw_path)
        self.root_path = root_path if isinstance(root_path, Path) else Path(root_path)
        self.dataset_repo_id = dataset_repo_id
        self.prompt_path = prompt_path
        self.fps = fps
        self.robot_type = robot_type
        self.image_compressed = image_compressed
        self.image_writer_threads = image_writer_threads
        self.image_writer_processes = image_writer_processes
        self.encode_as_videos = encode_as_videos

        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(logging.INFO)

        # Add console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s - [%(name)s] - %(message)s")
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        self.logger.info(f"{'-'*10} Aloha HD5 -> Lerobot Converter {'-'*10}")
        self.logger.info(f"Processing Aloha HD5 dataset from {self.raw_path}")
        self.logger.info(f"Dataset will be stored in {self.dataset_repo_id}")
        self.logger.info(f"FPS: {self.fps}")
        self.logger.info(f"Robot type: {self.robot_type}")
        self.logger.info(f"Image compressed: {self.image_compressed}")
        self.logger.info(f"Encoding images as videos: {self.encode_as_videos}")
        self.logger.info(f"#writer processes: {self.image_writer_processes}")
        self.logger.info(f"#writer threads: {self.image_writer_threads}")

        self.episode_list = sorted(list(self.raw_path.rglob("*/top_camera-images-rgb_annotation.json")))
        if epoch_num <= 0:
            epoch_num = len(self.episode_list)
            print(f'epoch num: {epoch_num}')
        else:
            epoch_num = min(epoch_num, len(self.episode_list))
            self.episode_list = self.episode_list[:epoch_num]
        self.epoch_num = epoch_num

        self.features = define_features(encode_as_video=self.encode_as_videos)

    def extract_episodes(self, episode_description: str = ""):
        for idx, episode_path in enumerate(self.episode_list):
            try:
                self.logger.info(f"Processing episode: {idx+1}/{self.epoch_num} => {episode_path.name}")
                groups = extract_episode_frames(episode_path, self.features, self.image_compressed)
                for group in groups:
                    for frame in group:
                        task_description = frame.get("prompt")
                        string = ''.join(chr(num) for num in task_description)
                        task_description = string.split('\0')[0].strip()
                        frame.pop("prompt")
                        self.dataset.add_frame_no_save(frame, tasks=[task_description], coarse_task=episode_description)
                self.logger.info(f"Description: {episode_description} ...")
                self.dataset.save_episode_no_save(task=episode_description)
            except Exception as e:
                self.logger.error(f"[Error] {episode_path} => {e}")
                traceback.print_exc()
        self.dataset.consolidate(run_compute_stats=False)
        
    def init_lerobot_dataset(self, resume: bool = False):
        """
        Initializes the LeRobot dataset.
        This method cleans the cache if the dataset already exists and then creates a new LeRobot dataset.
        Returns
        -------
        LeRobotDataset
            The initialized LeRobot dataset.
        """

        # Clean the cache if the dataset already exists
        if os.path.exists(self.root_path / self.dataset_repo_id):
            if resume:
                self.dataset = LeRobotDataset(
                    root=self.root_path/ self.dataset_repo_id,
                    repo_id=self.dataset_repo_id,
                    local_files_only=True
                )
            else:
                shutil.rmtree(self.root_path / self.dataset_repo_id)
                
        self.dataset = LeRobotDataset.create(
            root=self.root_path/ self.dataset_repo_id,
            repo_id=self.dataset_repo_id,
            fps=self.fps,
            robot_type=self.robot_type,
            features=self.features,
            image_writer_threads=self.image_writer_threads,
            image_writer_processes=self.image_writer_processes,
        )

        return self.dataset


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("yes", "true", "t", "y", "1"):
        return True
    if value in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def main():
    """
    Convert Aloha HD5 dataset and push to Hugging Face hub.
    This script processes raw HDF5 files from the Aloha dataset, converts them into a specified format,
    and optionally uploads the dataset to the Hugging Face hub.
    Parameters
    ----------
    --raw-path : Path
        Directory containing the raw HDF5 files.
    --dataset-repo-id : str
        Repository ID where the dataset will be stored.
    --fps : int
        Frames per second for the dataset.
    --robot-type : str, optional
        Type of robot, either "aloha-stationary" or "aloha-mobile". Default is "aloha-stationary".
    --private : bool, optional
        Set to True to make the dataset private. Default is False.
    --push-videos : bool, optional
        Set to True to push videos to the hub. Default is True.
    --license : str, optional
        License for the dataset. Default is "apache-2.0".
    --image-compressed : bool, optional
        Set to True if the images are compressed. Default is True.
    --video-encoding : bool, optional
        Set to True to encode images as videos. Default is True.
    --nproc : int, optional
        Number of image writer processes. Default is 10.
    --nthreads : int, optional
        Number of image writer threads. Default is 5.
    """

    parser = argparse.ArgumentParser(description="Convert Aloha HD5 dataset and push to Hugging Face hub.")
    parser.add_argument("--raw-path", type=Path, required=False,
                        default=Path("/home/xavierzeng/workspace/mnt/nas_data/astribot_dataset/xdof/xdof_dataset"), help="Directory containing the raw hdf5 files.")
    parser.add_argument("--task_dir", type=str, required=False, default='bus_table_placing_dishes_into_a_plastic_bin_up_to_10', help="Task id for the dataset.")
    parser.add_argument("--root-path", type=Path, required=False, default='/home/xavierzeng/workspace/mnt/data/xdof', help="Root path for the dataset.")
    parser.add_argument("--epoch_num", type=int, required=False, default=-1, help="Number of episodes to process.")
    parser.add_argument(
        "--dataset-repo-id", type=str, required=False, default='lerobot_so3_data_30hz',
        help="Repository ID where the dataset will be stored."
    )
    parser.add_argument("--prompt_path", type=str, required=False, default="instruction.csv",help="Prompt for the dataset.")
    parser.add_argument("--fps", type=int, required=False, default=30,
        help="Frames per second for the dataset.")
    parser.add_argument(
        "--description", type=str, help="Description of the dataset.", default="S1 pick the obj and place it into the box."
    )

    parser.add_argument(
        "--robot-type",
        type=str,
        choices=["S1-stationary", "S1-mobile", "ARX R5"],
        default="ARX R5",
        help="Type of robot.",
    )
    parser.add_argument("--private", type=str2bool, default=True, help="Set to True to make the dataset private.")
    parser.add_argument("--push", type=str2bool, default=False,
                        help="Set to True to push videos to the hub.")
    parser.add_argument("--license", type=str, default="apache-2.0", help="License for the dataset.")
    parser.add_argument(
        "--image-compressed", type=str2bool, default=False, help="Set to True if the images are compressed."
    )
    parser.add_argument("--video-encoding", type=str2bool, default=True, help="Set to True to encode images as videos.")
    parser.add_argument("--nproc", type=int, default=4, help="Number of image writer processes.")
    parser.add_argument("--nthreads", type=int, default=2, help="Number of image writer threads.")
    parser.add_argument("--coarse_task", type=str, default="Transport and organize tableware (glasses and dishes) into the plastic storage bin, then arrange the bin's position.", help="Coarse task for the dataset.")
    parser.add_argument("--resume", action='store_true', help='')
    args = parser.parse_args()
    print(
        args.video_encoding,
        "-------------------------------------------------------------------------------------------------------",
    )
    raw_path = args.raw_path / args.task_dir
    print(f"data file path: {raw_path}")
    if args.root_path is None:
        root_path = Path(*raw_path.parts[:-3])
    else:
        root_path = args.root_path / Path(args.task_dir)
    

    print(f"data save path: {root_path}")
    
    if args.dataset_repo_id is None:
        dataset_repo_id = f"{raw_path.parts[-3]}/{raw_path.parts[-2]}/lerobot_{raw_path.parts[-1]}"
    else:
        dataset_repo_id = args.dataset_repo_id

    converter = DatasetConverter(
        raw_path=raw_path,
        root_path=root_path,
        epoch_num=args.epoch_num,
        prompt_path = None,
        dataset_repo_id=dataset_repo_id,
        fps=args.fps,
        robot_type=args.robot_type,
        image_compressed=args.image_compressed,
        encode_as_videos=args.video_encoding,
        image_writer_processes=args.nproc,
        image_writer_threads=args.nthreads,
    )
    converter.init_lerobot_dataset(args.resume)
    converter.extract_episodes(episode_description=args.coarse_task)


if __name__ == "__main__":
    t = time.time()
    main()
    print(f'time cost: {time.time() - t}')