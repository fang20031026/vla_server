"""
For all datasets in the RLDS format.

"""

import argparse
import re
import shutil
from functools import partial
from pathlib import Path
from tkinter import N

import numpy as np
import random
import tensorflow as tf
import tensorflow_datasets as tfds

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

from oxe_utils.configs import OXE_DATASET_CONFIGS
from oxe_utils.feature_utils import OXE_DATASET_FEATURES
from oxe_utils.transforms import OXE_STANDARDIZATION_TRANSFORMS

# 全局配置
PADDING_CONFIG = {
    "single": {
        "joints": {"prefix": 7, "suffix": 10},  # chassis 3 + torso 4, right arm 7 + right gripper 1 + head 2
        "cartesian": {"prefix": 9, "suffix": 12},  # torso 9, right hand 9 + right gripper 1 + head 2
    },
    "bimanual": {
        "joints": {"prefix": 7, "suffix": 2},  # chassis 3 + torso 4, head 2
        "cartesian": {"prefix": 9, "suffix": 2},  # torso 9, head 2
    }
}


class RLDFExtractor:
    def __init__(self,
        raw_path: Path | str, 
        root_path: Path | str, 
        dataset_repo_id: str,
        use_videos: bool = True,
        image_writer_processes: int = 0,
        image_writer_threads: int = 0,
        debug: bool = False,
        resume: bool = False,
    ):
        self.raw_path = Path(raw_path)
        self.root_path = Path(root_path)
        self.dataset_repo_id = dataset_repo_id
        self.use_videos = use_videos
        self.image_writer_processes = image_writer_processes
        self.image_writer_threads = image_writer_threads
        self.debug = debug
        self.resume = resume

        last_part = self.raw_path.name
        if re.match(r"^\d+\.\d+\.\d+$", last_part):
            self.version = last_part
            self.dataset_name = self.raw_path.parent.name
            self.data_dir = self.raw_path.parent.parent
        else:
            self.version = ""
            self.dataset_name = last_part
            self.data_dir = self.raw_path.parent

        self.builder = tfds.builder(self.dataset_name, data_dir=self.data_dir, version=self.version)

        self.config = OXE_DATASET_CONFIGS[self.dataset_name]
        self.fps = self.config["control_frequency"]
        self.robot_type = self.config["robot_type"].lower().replace(" ", "_").replace("-", "_")
        self.arm_type = self.config["arm_type"]
        print(f"the robot type is {self.robot_type} and the arm type is {self.arm_type}")

        assert self.root_path is not None, "local_dir is required"
        self.root_path /= f"{self.dataset_name}_{self.version}_lerobot"
        if self.root_path.exists():
            shutil.rmtree(self.root_path)

        self.features_config = OXE_DATASET_FEATURES[self.dataset_name]
        

    def pad_array(self, array, array_type):
        """统一的padding函数"""
        config = PADDING_CONFIG[self.arm_type][array_type]
        batch_size = array.shape[0]
        array_dtype = array.dtype
        
        return np.concatenate(
            (
                np.zeros((batch_size, config["prefix"]), dtype=array_dtype),
                array,
                np.zeros((batch_size, config["suffix"]), dtype=array_dtype)
            ),
            axis=1,
        )

    def process_and_pad_array(self, traj, array_key, output_key, array_type):
        """处理array并进行padding，同时pop原始数据"""
        if array_key in traj:
            traj[output_key] = self.pad_array(
                traj.pop(array_key), array_type
            )

    def transform_raw_dataset(self, episode):
        traj = next(iter(episode["steps"].batch(episode["steps"].cardinality())))
        episode["steps"] = traj
        return episode

    def generate_features(self):
        features = {}

        # state and action
        if "joint_state_names" in self.features_config:
            features["joints_dict.joints_position_state"] = {
                "dtype": "float64",
                "shape": (25,),
                "names": self.features_config["joint_state_names"],
            }
        if "cartesian_state_names" in self.features_config:
            features["cartesian_so3_dict.cartesian_pose_state"] = {
                "dtype": "float64",
                "shape": (31,),
                "names": self.features_config["cartesian_state_names"],
            }
        if "joint_action_names" in self.features_config:
            features["joints_dict.joints_position_command"] = {
                "dtype": "float64",
                "shape": (25,),
                "names": self.features_config["joint_action_names"],
            }
        if "cartesian_action_names" in self.features_config:
            features["cartesian_so3_dict.cartesian_pose_command"] = {
                "dtype": "float64",
                "shape": (31,),
                "names": self.features_config["cartesian_action_names"],
            }

        # images
        obs = self.builder.info.features["steps"]["observation"]
        image_obs_keys = self.features_config["image_obs_keys"]
        image_features = {
            f"images_dict.{key}": {
                "dtype": "video" if self.use_videos else "image",
                "shape": (value.shape[-1], value.shape[0], value.shape[1]),    # (H, W, C) ->(C, H, W)
                "names": ["channel", "height", "width"],
                **({"video_info": {
                    "video.fps": self.fps,
                    "video.height": value.shape[0],
                    "video.width": value.shape[1],
                    "video.channels": value.shape[-1],
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False
                }} if self.use_videos else {})
            }
            for key, value in obs.items()
            if "depth" not in key and any(x in key for x in ["image", "rgb"])
        }
        for key, value in image_obs_keys.items():
            image_features[f"images_dict.{key}"] = image_features[f"images_dict.{value}"]
            del image_features[f"images_dict.{value}"]

        features.update(image_features)
        
        # task_extended_indexs
        if "task_extended_indexs" in self.features_config:
            features["task_extended_indexs"] = {
                "dtype": "int64",
                "shape": (len(self.features_config["task_extended_indexs"]),),
                "names": self.features_config["task_extended_indexs"],
            }

        return features

    def transform_raw_traj(self, traj):
        traj = OXE_STANDARDIZATION_TRANSFORMS[self.dataset_name](traj)
        # 处理状态和动作数据
        array_configs = [
            # (原始key, 输出key, array_type, 使用条件)
            ("joints_position_state_ori", "joints_position_state", "joints", "joint_state_names" in self.features_config),
            ("cartesian_pose_state_ori", "cartesian_pose_state", "cartesian", "cartesian_state_names" in self.features_config),
            ("joints_position_command_ori", "joints_position_command", "joints", "joint_action_names" in self.features_config),
            ("cartesian_pose_command_ori", "cartesian_pose_command", "cartesian", "cartesian_action_names" in self.features_config),
        ]
        
        for array_key, output_key, array_type, condition in array_configs:
            if condition:
                self.process_and_pad_array(traj, array_key, output_key, array_type)
    
        return traj

    def extract_dataset_to_lerobot(self, debug: bool = False):
        features = self.generate_features()
        if self.resume:
            print(f"Resuming dataset {self.dataset_repo_id} from {self.root_path / self.dataset_repo_id}")
            lerobot_dataset = LeRobotDataset(
                repo_id=self.dataset_repo_id,
                root=self.root_path / self.dataset_repo_id,
            )
        else:
            lerobot_dataset = LeRobotDataset.create(
                repo_id=self.dataset_repo_id,
                robot_type=self.robot_type + "_" + self.arm_type,
                root=self.root_path / self.dataset_repo_id,
                fps=int(self.fps),
                use_videos=self.use_videos,
                features=features,
                image_writer_threads=self.image_writer_threads,
                image_writer_processes=self.image_writer_processes,
            )

        filter_fn = lambda e: e["success"] if self.dataset_name == "kuka" else True
        raw_dataset = (
            self.builder.as_dataset(split="train")
            .filter(filter_fn)
            .map(partial(self.transform_raw_dataset))
        )

        if self.debug:
            raw_dataset = raw_dataset.take(2)
            print(lerobot_dataset)
            exit(0)

        for idx, episode in enumerate(raw_dataset.as_numpy_iterator()):
            traj = self.transform_raw_traj(episode["steps"])
            
            task = traj["prompts_dict"]["prompt_1"][0].decode()
            if task == "":
                print(f"Skipping Episode {idx} with Description: {task} ...")
                continue

            for i in range(traj["prompts_dict"]["prompt_1"].shape[0]):
                image_dict = {
                    f"images_dict.{key}": value[i]
                    for key, value in traj["images_dict"].items()
                }

                state_dict = {}
                if "joints_position_state" in traj:
                    state_dict["joints_dict.joints_position_state"] = traj["joints_position_state"][i]
                if "cartesian_pose_state" in traj:
                    state_dict["cartesian_so3_dict.cartesian_pose_state"] = traj["cartesian_pose_state"][i]

                action_dict = {}
                if "joints_position_command" in traj:
                    action_dict["joints_dict.joints_position_command"] = traj["joints_position_command"][i]
                if "cartesian_pose_command" in traj:
                    action_dict["cartesian_so3_dict.cartesian_pose_command"] = traj["cartesian_pose_command"][i]
                
                if len(traj["prompts_dict"]) > 1:
                    tasks_dict = {}
                    tasks_dict['task_extended_indexs'] = []
                    for prompt_key, prompt_value in traj["prompts_dict"].items():
                        tasks_dict['task_extended_indexs'].append(prompt_value[i].decode())

                lerobot_dataset.add_frame(
                    {
                        **image_dict,
                        **state_dict,
                        **action_dict,
                        **tasks_dict,
                    },
                    tasks=[task],
                    coarse_task=task,
                )

            print(f"Saving Episode {idx} with Description: {task} ...")
            lerobot_dataset.save_episode(task=task)
        lerobot_dataset.consolidate(run_compute_stats=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-path", type=Path, required=True, help="Path to the raw dataset (e.g. `path/to/dataset` or `path/to/dataset/version).")
    parser.add_argument("--root-path", type=Path, required=True, help="When provided, writes the dataset converted to LeRobotDataset format in this directory  (e.g. `data/lerobot/aloha_mobile_chair`).")
    parser.add_argument("--dataset-repo-id", type=str, required=True, help="Repositery identifier on Hugging Face: a community or a user name `/` the name of the dataset, required when push-to-hub is True")
    parser.add_argument("--use-videos", action="store_true", default=None, help="Convert each episode of the raw dataset to an mp4 video. This option allows 60 times lower disk space consumption and 25 faster loading time during training.")
    parser.add_argument("--image-writer-processes", type=int, default=10)
    parser.add_argument("--image-writer-threads", type=int, default=10)
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--resume", action="store_true", default=False)
    args = parser.parse_args()

    extractor = RLDFExtractor(**vars(args))
    extractor.extract_dataset_to_lerobot()


if __name__ == "__main__":
    main()