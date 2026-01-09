#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import h5py
import numpy as np
from glob import glob
from pathlib import Path
from tqdm import tqdm
from scipy.spatial import cKDTree
import re

data_dir = "/media/xavierzeng/TSD302/data/hdf5_output_RL_20260108_191153_fold_clothes_pi05"
out_dir = os.path.join(data_dir, "hdf5_output_RL_20260108_191153_fold_clothes_pi05/hdf5")
os.makedirs(out_dir, exist_ok=True)

def extract_index(path):
    filename = os.path.basename(path)
    # 提取文件末尾的数字，如 episode_000123.hdf5 → 123
    match = re.search(r"(\d+)(?=\.hdf5$)", filename)
    return int(match.group(1)) if match else -1

files_all = sorted(
    glob(os.path.join(data_dir, "*.hdf5")),
    key=extract_index
)

# 按后缀和索引分类
episode_files = []  # "_episode_0.hdf5" -> full path
adddata_files = []  # "_adddata_0.hdf5" -> full path

for f in files_all:
    stem = Path(f).stem
    if "_episode_" in stem:
        episode_files.append(f)
    elif "_adddata_" in stem:
        adddata_files.append(f)

# --- 检查数量是否一致 ---
if len(episode_files) != len(adddata_files):
    print("❌ 数量不一致！")
    print(f"episode 文件数量: {len(episode_files)}")
    print(f"adddata 文件数量: {len(adddata_files)}")
else:
    print("✓ episode 与 adddata 数量一致")

# 遍历 episode 文件进行合并
adddata_files_idx = 0
episode_files_idx = 0
while adddata_files_idx < len(adddata_files) and episode_files_idx < len(episode_files):
    file_episode = episode_files[episode_files_idx]
    file_add = adddata_files[adddata_files_idx]

    # 打开两个文件
    with h5py.File(file_episode, "r") as fe, h5py.File(file_add, "r") as fb:
        # 获取 head rgb_timestamp
        ts_head_fe = np.array(fe["images_dict/head/rgb_timestamp"], dtype=np.float64)
        ts_head_fb = np.array(fb["poses_dict/astribot_arm_left_timestamp"], dtype=np.float64)
        if ts_head_fb[0] > ts_head_fe[-1]:
            print("\033[91m❌ 警告: 文件对不匹配！\033[0m")
            print(f"\033[91mepisode 文件: {file_episode}\033[0m")
            print(f"\033[91madddata 文件: {file_add}\033[0m")
            print(f"\033[91madddata 的 head rgb_timestamp 起始时间大于 episode 的结束时间！\033[0m")
            episode_files_idx += 1
            continue
        elif ts_head_fe[0] > ts_head_fb[-1]:
            print("\033[91m❌ 警告: 文件对不匹配！\033[0m")
            print(f"\033[91mepisode 文件: {file_episode}\033[0m")
            print(f"\033[91madddata 文件: {file_add}\033[0m")
            print(f"\033[91mepisode 的 head rgb_timestamp 起始时间大于 adddata 的结束时间！\033[0m")
            adddata_files_idx += 1
            continue



    # 打开两个文件
    with h5py.File(file_episode, "r") as fe, h5py.File(file_add, "r") as fb:
        # 获取 head rgb_timestamp
        ts_head = np.array(fe["images_dict/head/rgb_timestamp"], dtype=np.float64)

        # 构建 adddata 中 timestamp KDTree
        b_timestamps = {}
        b_data = {}
        for group in ["poses_dict", "command_poses_dict", "joy"]:
            b_timestamps[group] = {}
            b_data[group] = {}
            for key in fb[group].keys():
                if key.endswith("_timestamp"):
                    b_timestamps[group][key] = np.array(fb[group][key], dtype=np.float64)
                else:
                    b_data[group][key] = np.array(fb[group][key])

        # 最近邻索引映射
        idx_map = {}
        for group in ["poses_dict", "command_poses_dict", "joy"]:
            idx_map[group] = {}
            for ts_name, ts_array in b_timestamps[group].items():
                if group is "joy":
                    delta_time = ts_array[-1] - ts_head[-1]
                    delta_time = min(max(delta_time, 0.0),1.5)
                    ts_array = ts_array - delta_time  # joy 时间戳提前 10ms
                tree = cKDTree(ts_array.reshape(-1,1))
                _, idx_nearest = tree.query(ts_head.reshape(-1,1), k=1)
                values, counts = np.unique(idx_nearest, return_counts=True)

                max_count = counts.max()  # 最大重复次数
                if max_count > idx_nearest.shape[0] * 0.1:
                    most_frequent_value = values[counts.argmax()]  # 对应的数字
                    ts_array_len = ts_array.shape[0]
                    if most_frequent_value == ts_array_len - 1:
                        print(f"当前数据路径: {file_add}")
                        print(f"警告: 在组 '{group}' 的时间戳 '{ts_name}' 中，发现重复次数过多的索引:")

                        print("最大重复次数:", max_count)
                        print("对应的数字:", most_frequent_value)
                        break

                idx_map[group][ts_name] = idx_nearest.copy()

        # 写入新 HDF5
        out_file = out_dir +"/" + data_dir.split("/")[-1]+f"_merged_{episode_files_idx}.hdf5"
        with h5py.File(out_file, "w") as fo:
            # 先复制 episode (a) 的所有数据
            def copy_group(src_group, dst_group):
                for name, item in src_group.items():
                    if isinstance(item, h5py.Group):
                        grp = dst_group.create_group(name)
                        copy_group(item, grp)
                    else:
                        dst_group.create_dataset(name, data=item[()])


            copy_group(fe, fo)

            # 遍历 adddata (b) 的组，把对应数据降采样后追加到 a 的 group
            for group in idx_map:
                dst_group = fo.require_group(group)
                for key in idx_map[group].keys():

                    sampled_ts = b_timestamps[group][key][idx_map[group][key]]
                    sampled_data = b_data[group][key.replace("_timestamp", "")][idx_map[group][key]]
                    dst_group.create_dataset(key, data=sampled_ts)
                    dst_group.create_dataset(key.replace("_timestamp", ""), data=sampled_data)
                    if group == "joy":
                        # 阈值，低于这个认为是无操作
                        threshold = 1e-3
                        # 判断第0,1,3,4列是否有人操作
                        human_mask = (np.any(np.abs(sampled_data[:, [0, 1, 3, 4]]) > threshold, axis=1)).astype(np.float64).reshape(-1, 1)
                        fo.create_dataset("human_operated_indices", data=human_mask)

                        # 成功 / 失败标记
                        # 假设最后三个采样的 joy 记录用 sampled_data[-3:]
                        success_flag = np.array([[0.0]] * len(astribot_chassis_ts), dtype=np.float32)
                        last3 = sampled_data[-80:, :]
                        last3_flags = last3[:, 6]
                        if np.any(last3_flags == 1):
                            flag = 1.0
                        elif np.any(last3_flags == -1):
                            flag = -1.0
                        else:
                            flag = 0.0
                        if flag == 0.0:
                            print(f"\033[91mDetermined success flag: {flag}\033[0m")
                        else:
                            print(f"Determined success flag: {flag}")
                        success_flag[-1] = flag
                        fo.create_dataset("success_flag", data=success_flag, dtype=np.float32)

                        traj_success_flag = np.array([[flag]] * len(astribot_chassis_ts), dtype=np.float32)
                        fo.create_dataset("traj_success_flag", data=traj_success_flag, dtype=np.float32)

                if group != "joy":
                    if "astribot_chassis" not in idx_map[group].keys():
                        astribot_chassis_ts = sampled_ts
                        astribot_chassis_data = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0,1.0]] * len(astribot_chassis_ts), dtype=np.float32)
                        dst_group.create_dataset("astribot_chassis_timestamp",data=astribot_chassis_ts)
                        dst_group.create_dataset("astribot_chassis",data=astribot_chassis_data)


    print(f"Merging completed for pair: adddata_files_idx:",adddata_files_idx, " ==> episode_files_idx",episode_files_idx)
    print(f"Merged file saved to: {out_file}")

    episode_files_idx += 1
    adddata_files_idx += 1