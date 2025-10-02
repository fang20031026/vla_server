import os
import sys
sys.path.append(os.getcwd())

import time
import h5py
import random
import subprocess
import argparse
import numpy as np

from tqdm import tqdm
from pathlib import Path
from typing import List, Union, Any

from datatools.utils import extract_compress_file

# PC建议总进程数不超过2个
NUM_CPU = 1
PROC_PER_DEVICE = 1
        
def hdf5_video(data_list: List[Path], out_dir: str, data_dir: str) -> None:
    for data in tqdm(data_list):
        # 要求data_dir必须为绝对路径
        out_path = Path(out_dir) / data.with_suffix('.mp4').relative_to(data_dir)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            continue
        try:
            with h5py.File(data, 'r') as src:
                # 图像数据
                head_images = extract_compress_file(src['/images_dict/head/rgb'])
                # left_images = extract_compress_file(src['/images_dict/left/rgb'])
                # right_images = extract_compress_file(src['/images_dict/right/rgb'])
                # image_bottom = np.concatenate([left_images, right_images], axis=1)
                # images = np.concatenate([head_images, image_bottom], axis=2)
                # print(images.shape)
                # head_images = np.array(src['/images_dict/head/rgb'])
                height, width = head_images.shape[1:3]  # 视频的分辨率
                
                # 视频编码参数
                command = [
                    'ffmpeg',
                    '-y',  # 覆盖输出文件
                    '-f', 'rawvideo',  # 输入格式为原始视频
                    '-pix_fmt', 'bgr24',  # 输入像素格式为 RGB
                    '-s', f'{width}x{height}',  # 分辨率
                    '-r', '30',  # 帧率
                    '-i', '-',  # 从标准输入读取数据
                    '-c:v', 'libx264',  # 使用 H.264 编码
                    '-profile:v', 'high',  # 使用 High Profile
                    '-pix_fmt', 'yuv420p',  # 输出像素格式
                    
                    # 完全不做控制的编码，在处理较长视频时可能导致电脑死机
                    # '-preset', 'slow',  # 编码质量预设
                    # '-crf', '18',  # 恒定质量因子（0-51，越小质量越高）
                    
                    # 若出现死机情况，改用以下参数
                    '-preset', 'fast',  # 编码质量预设
                    '-crf', '23',  # 恒定质量因子（0-51，越小质量越高）
                    
                    # 若出现仍然出现卡顿情况，考虑加入以下参数
                    # '-threads', '2',  # 限制为 2 个线程
                    # '-max_muxing_queue_size', '1024',  # 限制缓存大小
                    out_path
                ]   
                
                # 启动 FFmpeg 进程
                process = subprocess.Popen(command, stdin=subprocess.PIPE)
                for frame in head_images:
                    process.stdin.write(frame.tobytes())
                    
                # 关闭标准输入并等待 FFmpeg 完成
                process.stdin.close()
                process.wait()
        except:
            print(f"{data} error")
            continue
        print(f"save video: {out_path}")

def run(data_dir: str, out_dir: str) -> None:
    
    os.makedirs(out_dir, exist_ok=True)
    root_dir = Path(data_dir)
    data_list = list(root_dir.rglob('*.hdf5'))
    # data_list = [Path('data/data_process_0410/0409_clean_table/0409_clean_table_episode_199.hdf5')]
    random.shuffle(data_list)
    
    print(f"find hdf5 files: {len(data_list)}")
    
    start_time = time.time()
    hdf5_video(data_list, out_dir, data_dir)
    
    print(f"total time: {time.time() - start_time}")

def arg_parse():
    argparser = argparse.ArgumentParser()
    argparser.add_argument('-i', default='dum_ori', dest='data_dir', type=str, required=False, help='hdf5 file path to be loaded')
    argparser.add_argument('-o', default='dum_output', dest='out_dir', type=str, required=False, help='time file path to be loaded')
    
    return argparser.parse_args()

if __name__ == '__main__':
    args = arg_parse()
    run(**vars(args))