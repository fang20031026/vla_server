"""Miscellaneous utility helpers.

This module contains small utility functions used across the repository.
For logging, prefer `src.utils.logging.setup_logging()`.
"""

from copy import copy

import cv2
import einops
import numpy as np
import torch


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
