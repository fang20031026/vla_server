import os
import numpy as np
import cv2
import h5py
import argparse

from tqdm import tqdm
from datatools.utils import hdf5_print, extract_compress_file

def hdf5_print(name, obj):
    if isinstance(obj, h5py.Dataset):
        print(f"Dataset: {name}")
        print(f"Shape: {obj.shape}")
    elif isinstance(obj, h5py.Group):
        print(f"Group: {name}")


def arg_parse():
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--i', default='data/0424_clean_table/hdf5/0424_Clean_table_episode_283.hdf5', dest='data_dir', type=str, required=False, help='hdf5 file path to be loaded')
    return argparser.parse_args()

if __name__ == '__main__':
    args = arg_parse()
    data_path = args.data_dir
    with h5py.File(data_path, 'r') as src:
        src.visititems(hdf5_print)

