import math
import torch
import torch.nn.functional as F
from typing import Tuple


class BaseProcessor:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        super().__init__()

    def resize_with_pad(self, image: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        """
        Resize a batch of images to ``target_size`` while keeping aspect ratio and padding
        with zeros. Supports both channel-first ``[B, C, H, W]`` and channel-last
        ``[B, H, W, C]`` batches.
        """
        if image.ndim != 4:
            raise ValueError(f"Expected a 4D tensor, got shape {tuple(image.shape)}")

        target_h, target_w = target_size
        if target_h <= 0 or target_w <= 0:
            raise ValueError(f"Invalid target size: {target_size}")

        channels_first = image.shape[1] <= 4 and image.shape[1] != 0
        if not channels_first:
            if image.shape[-1] <= 4 and image.shape[-1] != 0:
                image = image.permute(0, 3, 1, 2)
            else:
                raise ValueError(
                    "Unable to infer channel order for image batch with shape "
                    f"{tuple(image.shape)}"
                )
        _, _, height, width = image.shape

        if height == target_h and width == target_w:
            output = image
        else:
            scale = min(target_h / height, target_w / width)
            resized_h = max(1, int(math.floor(height * scale)))
            resized_w = max(1, int(math.floor(width * scale)))

            interp_input = image if torch.is_floating_point(image) else image.float()
            resized = F.interpolate(
                interp_input,
                size=(resized_h, resized_w),
                mode="bilinear",
                align_corners=False,
            )
            if resized.dtype != image.dtype:
                resized = resized.to(image.dtype)

            pad_h = target_h - resized_h
            pad_w = target_w - resized_w
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            output = F.pad(resized, (pad_left, pad_right, pad_top, pad_bottom))

        if not channels_first:
            output = output.permute(0, 2, 3, 1)
        return output