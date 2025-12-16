import os
import cv2
import logging
import warnings
import einops
import torch
import numpy as np
from copy import copy
from typing import Any
from pathlib import Path
from datetime import datetime

def init_logging(log_dir: str | Path = None):
    level_width = 7
    def custom_format(record):
        dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        level = record.levelname.ljust(level_width)
        return f"{level} {dt} {record.getMessage()}"
    
    logging.getLogger().setLevel(logging.INFO)
    # Set up logging to both console and file
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"training.log"
    
    # Remove existing handlers
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    # Create formatter with custom format
    formatter = logging.Formatter()
    formatter.format = custom_format

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logging.getLogger().addHandler(console_handler)

    # File handler if log_dir is provided
    if log_dir is not None:
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setFormatter(formatter)
        logging.getLogger().addHandler(file_handler)
        logging.info(f"Logs will be saved to {log_file}")

class WarningFilter(logging.Filter):
    def __init__(self):
        super().__init__()
        self.ignore_patterns = [
            "were disabled as they are not contained",
            "ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning",
        ]
        logging.getLogger("huggingface_hub._snapshot_download").setLevel(logging.ERROR)
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            module="torchvision.io._video_deprecation_warning"
        )

    def filter(self, record):
        message = record.getMessage()
        return not any(pattern in message for pattern in self.ignore_patterns)

def format_big_number(num, precision=0):
    suffixes = ["", "K", "M", "B", "T", "Q"]
    divisor = 1000.0

    for suffix in suffixes:
        if abs(num) < divisor:
            return f"{num:.{precision}f}{suffix}"
        num /= divisor

    return num

def get_channel_first_image_shape(image_shape: tuple) -> tuple:
    shape = copy(image_shape)
    if shape[2] < shape[0] and shape[2] < shape[1]:  # (h, w, c) -> (c, h, w)
        shape = (shape[2], shape[0], shape[1])
    elif not (shape[0] < shape[1] and shape[0] < shape[2]):
        raise ValueError(image_shape)

    return shape

def save_image_cv2(image: torch.Tensor, filename: str) -> None:
    img = einops.rearrange(image, "c h w -> h w c").detach().cpu().numpy()
    img = (img * 255).astype("uint8")
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(filename, img)


def xyz_quat_to_so3(xyz_quat):
    x, y, z, qx, qy, qz, qw = xyz_quat
    R = quaternion_to_rotation_matrix([qx, qy, qz, qw])

    return np.hstack([xyz_quat[:3], R[:2].flatten()]) 