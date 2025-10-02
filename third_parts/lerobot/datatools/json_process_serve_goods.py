import os
import sys
sys.path.append(os.getcwd())

import cv2
import h5py
import shutil
import random
import argparse
import numpy as np
import json

from tqdm import tqdm
from pathlib import Path
from typing import List, Union, Any
from multiprocessing import Process

# 需根据节点CPU算力情况进行调整，H100内部节点建议总进程数16个左右，本机建议4-8个节点
NUM_CPU = 1
PROC_PER_DEVICE = 1
target_size = (384, 384)

TARGET_DICT = {
    "open": "open the {}",
    "pick_up": "pick up the {}",
    "wipe_up": "wipes up the {}",
    "release": "release the {}",
    "grab": "pick up the {}",
    "grasp": "pick up the {}",
    "put_it_in_the_plastic_bag": "place {} in the plastic bag",
    "put_it_on_the_table": "place {} on the table",
    "put_it_on_the_plate": "place {} on the plate",
    "back_home": "back to home{}",
    "fold": "fold the {}",
    "press_and_hold": "press and hold the {}",
    "put_it_in_the_middle_of_the_table": "place {} in the middle of the table",
    "exchange": "pass the clothes to the other hand{}",
    "put_it_into_the_large_box_on_the_left": "place {} into the large box on the left",
    "pour_it_into_the_packaging_box": "pour {} into the packaging box",
    "close": "close the {}",
}

OBJECT_DICT = {
    "the_fruits_on_the_plate": "the food on the plate",
}

# 物体到楼层的位置映射（用于构造粗指令中的 state 描述）
OBJECTS = {
    "Watsons canned lemongrass soda": "1st",
    "Guangshi canned pineapple beer": "1st",
    "Watsons canned kombucha soda": "1st",
    "Tiandiyihao canned apple vinegar": "1st",
    "Pepsi canned cola": "1st",
    "Wanglaoji canned herbal tea": "1st",
    "asia canned lychee soda": "1st",
    "Nongfu Spring natural water": "2nd",
    "Wahaha pure water": "2nd",
    "Pocari Sweat electrolyte drink": "2nd",
    "Mizone with peach flavor": "2nd",
    "Fanta orange soda": "2nd",
    "Fenda orange soda": "2nd",
    "Cestbon pure water": "2nd",
    "Ganten mineral water": "2nd",
    "Lanfangyuan iced lemon tea": "2nd",
    "Kyoho grape oolong tea": "2nd",
    "Evian natural mineral water": "2nd",
    "Minute Maid pulpy orange drink": "2nd",
    "Fenda apple soda": "2nd",
    "Wanglaoji canned honey lemon tea": "1st",
    "Watsons canned soda water": "1st",
    "Cheerspring mineral water": "2nd",
}

def preprocess_object(obj):
    if obj in OBJECT_DICT:
        return OBJECT_DICT[obj]
    else:
        return obj.replace("_", " ")
        
    
def transform_annotation_to_instruction(data_Path: Path) -> dict:
    with open(data_Path, 'r') as f_r:
        label_dict = {}
        coarse_label_dict = {}
        annotations = json.load(f_r)
        for labels in tqdm(annotations):
            frames = []
            # print(labels)
            src_file = labels['fileName'].replace('mp4', 'hdf5').replace('label_video_', '')
            src_file = data_Path.parent.parent / 'hdf5' / src_file
            try:
                # 收集该样本中出现过的对象，用于后续粗指令统一生成
                appeared_objects = set()
                for label in json.loads(labels['result'])['annotations'][0]['result']:
                    # print(label)
                    # import ipdb; ipdb.set_trace()
                    if 'attributes' not in label.keys():
                        clean_labels = {
                                'frame': int(label['time'] * 30),
                                'prompt': 'None',
                                'valid': False
                        }
                        continue
                    if label['attributes']['Data_Validity'][0] == 'invalid_data':
                        clean_labels = {
                                'frame': int(label['time'] * 30),
                                'prompt': 'None',
                                'valid': False
                        }
                        frames.append(clean_labels)
                        continue
                    
                    ### 细指令 修改这一部分适应数据集
                    # 公共属性读取，避免变量名与内置冲突，且为兜底分支提供对象名
                    attrs = label['attributes']
                    any_obj_list = attrs.get('GraspObject') or attrs.get('Object')
                    obj_name_common = preprocess_object(any_obj_list[0]) if (any_obj_list and len(any_obj_list) > 0) else ''

                    target = attrs['Action']
                    target = target[0] if len(target) > 0 else ''

                    if target == '':
                        clean_labels = {
                                'frame': int(label['time'] * 30),
                                'prompt': 'None',
                                'valid': False
                        }
                        frames.append(clean_labels)
                        continue

                    # 细指令：优先处理 move + floor 的映射；否则按 TARGET_DICT 生成
                    action_tokens = target.split('_') if isinstance(target, str) else []
                    if 'move' in action_tokens:
                        floor_list = attrs.get('floor') or attrs.get('Floor')
                        if not floor_list or len(floor_list) == 0:
                            clean_labels = {
                                'frame': int(label['time'] * 30),
                                'prompt': 'None',
                                'valid': False
                            }
                            frames.append(clean_labels)
                            continue
                        loc = str(floor_list[0])
                        if   loc == '1': prompt = "move body vertically to the 1st floor"
                        elif loc == '2': prompt = "move body vertically to the 2nd floor"
                        elif loc == '3': prompt = "move body vertically to the 3rd floor"
                        elif loc == '4': prompt = "move body vertically to the 4th floor"
                        elif loc == '5': prompt = "move body vertically to the 5th floor"
                        else:
                            clean_labels = {
                                'frame': int(label['time'] * 30),
                                'prompt': 'None',
                                'valid': False
                            }
                            frames.append(clean_labels)
                            continue

                        clean_labels = {
                            'frame': int(label['time'] * 30),
                            'prompt': prompt,
                            'valid': True
                        }
                        frames.append(clean_labels)
                    elif 'grasp' in action_tokens:
                        obj_list = attrs.get('GraspObject') or attrs.get('Object')
                        if not obj_list or len(obj_list) == 0:
                            clean_labels = {
                                'frame': int(label['time'] * 30),
                                'prompt': 'None',
                                'valid': False
                            }
                            frames.append(clean_labels)
                            continue
                        obj_text = preprocess_object(obj_list[0])
                        # 记录对象到样本集合
                        appeared_objects.add(obj_text)
                        quoted_obj = "'" + obj_text + "'"
                        if 'left' in action_tokens:
                            prompt = "left hand pick up the " + quoted_obj
                        elif 'right' in action_tokens:
                            prompt = "right hand pick up the " + quoted_obj
                        else:
                            prompt = "pick up the " + quoted_obj
                        clean_labels = {
                            'frame': int(label['time'] * 30),
                            'prompt': prompt,
                            'valid': True
                        }
                        frames.append(clean_labels)
                    elif 'home' in action_tokens or target == 'back_home':
                        prompt = 'back to home'
                        clean_labels = {
                            'frame': int(label['time'] * 30),
                            'prompt': prompt,
                            'valid': True
                        }
                        frames.append(clean_labels)
                    elif 'exchange' in action_tokens:
                        prompt = 'the left hand transfer the held object to the right hand'
                        clean_labels = {
                            'frame': int(label['time'] * 30),
                            'prompt': prompt,
                            'valid': True
                        }
                        frames.append(clean_labels)
                    else:
                        # 其他动作：使用映射表；未知动作做兜底
                        template = TARGET_DICT.get(target)
                        if template is not None:
                            prompt = template.format(obj_name_common)
                        else:
                            # 兜底：直接把动作词转空格串，并附带对象
                            action_text = target.replace('_', ' ') if isinstance(target, str) else 'action'
                            obj_text = obj_name_common
                            prompt = (action_text + (' ' + obj_text if obj_text else '')).strip()

                        # 记录出现过的对象（用于粗指令统一表达）
                        if obj_name_common != '':
                            appeared_objects.add(obj_name_common)

                        prompt = prompt.replace('_', ' ')
                        clean_labels = {
                                'frame': int(label['time'] * 30),
                                'prompt': prompt,
                                'valid': True
                        }
                        frames.append(clean_labels)
                
                label_dict[src_file] = frames

                ### 粗指令 修改这一部分适应数据集
                coarse_frames = []
                # 将该样本的粗指令统一为：state + '|'+ 'give me objs'
                if len(appeared_objects) > 0:
                    # 构造 state，若对象不在 OBJECTS 中则不附带楼层
                    state_parts = []
                    for obj in sorted(list(appeared_objects)):
                        floor = OBJECTS.get(obj)
                        if floor is not None:
                            state_parts.append(f"{obj} position: {floor} floor")
                        else:
                            state_parts.append(f"{obj} position: unknown floor")
                    state_text = ", ".join(state_parts)
                    objs_text = ", ".join(sorted(list(appeared_objects)))
                    coarse_prompt_global = state_text + '|' + 'give me ' + objs_text
                else:
                    coarse_prompt_global = 'None'
                for frame in frames:
                    if not frame['valid']:
                        coarse_labels = {
                            'frame': frame['frame'],
                            'prompt': 'None',
                            'valid': False
                        }
                        coarse_frames.append(coarse_labels)
                        continue

                    # 方案：当前样本使用统一的粗指令（来自 appeared_objects 汇总）
                    coarse_labels = {
                        'frame': frame['frame'],
                        'prompt': coarse_prompt_global,
                        'valid': True
                    }
                    coarse_frames.append(coarse_labels)
                    
                ### 粗指令 修改这一部分适应数据集

                coarse_label_dict[src_file] = coarse_frames
            except Exception as e:
                print(f'{src_file} error: {e}')
    
    return label_dict, coarse_label_dict

                
def add_prompt_hdf5(data_list: List[Path]) -> None:
    labels = {}
    coarse_labels = {}
    for data in data_list:
        label, coarse_label = transform_annotation_to_instruction(data)
        labels.update(label)
        coarse_labels.update(coarse_label)

    # with open(log_file, 'w') as f:
    # 处理细指令
    for data, label in labels.items():
        prompts = []
        if not data.exists():
            print(f"{data} not exists")
            continue
        with h5py.File(data, 'r+') as src:
            length = src['time'].shape[0]
            if 'prompt' in src.keys():
                # continue
                del src['prompt']
            last_frame = 0
            for l in label:
                valid = l['valid']
                prompt = l['prompt'] if valid else 'None'
                prompts += [prompt] * (l['frame'] - last_frame)
                last_frame = l['frame']
            prompts += ['None'] * (length - last_frame)
            # print(prompts)
            if 'prompt' in src.keys():
                del src['prompt']
            dt = h5py.string_dtype(encoding="utf-8")
            src.create_dataset('prompt', data=prompts, dtype=dt)     
        # f.write(f"{data}" + '\n')
    
    # 处理粗指令
    for data, coarse_label in coarse_labels.items():
        coarse_prompts = []
        if not data.exists():
            print(f"{data} not exists")
            continue
        
        with h5py.File(data, 'r+') as src:
            length = src['time'].shape[0]
            if 'coarse_prompt' in src.keys():
                # continue
                del src['coarse_prompt']
            last_frame = 0
            for l in coarse_label:
                valid = l['valid']
                prompt = l['prompt'] if valid else 'None'
                coarse_prompts += [prompt] * (l['frame'] - last_frame)
                last_frame = l['frame']
            coarse_prompts += ['None'] * (length - last_frame)
            # print(coarse_prompts)
            if 'coarse_prompt' in src.keys():
                del src['coarse_prompt']
            dt = h5py.string_dtype(encoding="utf-8")
            src.create_dataset('coarse_prompt', data=coarse_prompts, dtype=dt)
        
        
def run(data_dir: str, out_dir: str) -> None:
    # if not os.path.exists(out_dir):
        # os.makedirs(out_dir, exist_ok=True)
        
    root_dir = Path(data_dir)
    data_list = list(root_dir.rglob('*).json'))
    print(data_list)
    random.shuffle(data_list)
    
    print(f"find json files: {len(data_list)}")
    
    add_prompt_hdf5(data_list)
    
def arg_parse():
    argparser = argparse.ArgumentParser()
    argparser.add_argument('-i', dest='data_dir', default= '/home/extra/baifu/share_nfs/temp-data/Clean_table/', type=str, required=False, help='hdf5 file path to be loaded')
    argparser.add_argument('-o', dest='out_dir', default= 'dum_ori', type=str, required=False, help='time file path to be loaded')
    
    return argparser.parse_args()
                
if __name__ == '__main__':
    args = arg_parse()
    run(data_dir=args.data_dir, out_dir=args.out_dir)
