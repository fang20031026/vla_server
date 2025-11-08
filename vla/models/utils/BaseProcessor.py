import math
import torch
import torch.nn.functional as F
from typing import Tuple, Any, List
from torchvision.transforms import v2 as T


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

    def _build_transform_from_config(
        self, cam_cfg: dict[str, Any]
    ) -> T.Compose | None:
        transforms_chain: List[Any] = []

        for key, value in cam_cfg.items():
            if key == "random_resized_crop":
                scale = tuple(value.get("scale", (1.0, 1.0)))
                ratio = tuple(value.get("ratio", (1.0, 1.0)))
                antialias = value.get("antialias", True)
                transforms_chain.append(
                    T.Lambda(lambda img, scale=scale, ratio=ratio, antialias=antialias: T.RandomResizedCrop(size=tuple(img.shape[-2:]), scale=scale, ratio=ratio, antialias=antialias)(img))
                )
            elif key == "rotation":
                degrees = value.get("degrees", (-5.0, 5.0))
                fill = value.get("fill", 0.0)
                transforms_chain.append(T.RandomRotation(degrees=degrees, fill=fill))
            elif key == "color_jitter":
                brightness = value.get("brightness", (0.7, 1.3))
                contrast = value.get("contrast", (0.6, 1.4))
                saturation = value.get("saturation", (0.5, 1.5))
                hue = value.get("hue", 0.0)
                transforms_chain.append(T.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue))
            else:
                raise ValueError(f"Invalid key: {key}")
        return T.Compose(transforms_chain) if transforms_chain else None

    def _build_image_transformers(
        self, image_augmentation: dict[str, dict[str, Any]] | None
    ) -> dict[str, T.Compose | None]:
        transforms: dict[str, T.Compose | None] = {}
        for cam_key, cam_cfg in image_augmentation.items():
            transforms[cam_key] = self._build_transform_from_config(cam_cfg)
        return transforms
