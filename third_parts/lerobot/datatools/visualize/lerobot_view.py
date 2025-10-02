import os
from pathlib import Path
import pandas as pd
import argparse
from tqdm import tqdm

def arg_parse():
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--i', dest='data_dir', type=str, required=False, help='hdf5 file path to be loaded')
    return argparser.parse_args()

if __name__ == '__main__':
    args = arg_parse()
    data_path = args.data_dir
    data = pd.read_parquet(data_path)
    print(data.keys())
    print(data["task_index"])
        