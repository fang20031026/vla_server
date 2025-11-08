import torch
import numpy as np
from typing import Sequence, Dict, List, ClassVar
from transformers import ProcessorMixin, GemmaTokenizer, BatchFeature

from .utils.BaseProcessor import BaseProcessor
from vla.trainer.processor_factory import register_processor

@register_processor("pi0")
class Pi0Processor(ProcessorMixin, BaseProcessor):
    attributes: ClassVar[List[str]] = ["tokenizer"]
    tokenizer_class: str = "GemmaTokenizer"
    def __init__(
        self,
        image_resolution: dict[str, (int, int)] = {"top": (224, 224), "bottom": (224, 224), "wrist": (224, 224)},
        max_len = 48,
        tokenizer=None,
        **kwargs):
        self.image_resolution = image_resolution
        self.max_len = max_len
        if tokenizer is None:
            tokenizer = GemmaTokenizer.from_pretrained(
                "google/paligemma-3b-pt-224",
                local_files_only=True,
            )
        super().__init__(tokenizer, **kwargs)
        
    @classmethod
    def register_auto(cls):
        cls.register_for_auto_class("AutoProcessor")

    # def __call__(self, examples: Sequence[Dict]) -> BatchFeature:
    #     train = "actions" in examples[0]
    #     processed = {}
    #     images, out_images, image_masks = {}, {}, {}
    #     states, actions, tokenized_prompt, tokenized_prompt_mask = [], [], [], []

    #     for example in examples:
    #         for key, value in example["images"].items():
    #             images.setdefault(key, []).append(value)
    #             image_masks.setdefault(key, []).append(example["image_masks"][key])
    
    #         state = example["state"]
    #         full_prompt = example["prompt"].strip().replace("_", " ").replace("\n", " ")
    #         enc = self.tokenizer(
    #             full_prompt,
    #             add_special_tokens=True,
    #             truncation=True,
    #             max_length=self.max_len,
    #             padding="max_length",
    #         )
    #         tokens = enc["input_ids"]
    #         mask = enc["attention_mask"]

    #         if train:
    #             actions.append(np.asarray(example["actions"]))
    #         states.append(np.asarray(state))
    #         tokenized_prompt.append(np.asarray(tokens))
    #         tokenized_prompt_mask.append(np.asarray(mask))
        
    #     processed["states"] = torch.from_numpy(np.stack(states, axis=0))
    #     processed["tokenized_prompt"] = torch.from_numpy(np.stack(tokenized_prompt, axis=0))
    #     processed["tokenized_prompt_mask"] = torch.from_numpy(np.stack(tokenized_prompt_mask, axis=0).astype(np.bool_))

    #     if train:
    #         processed["actions"] = torch.from_numpy(np.stack(actions, axis=0))

    #     for key in images:
    #         image = images[key]
    #         image = torch.from_numpy(np.array(image))

    #         # TODO: This is a hack to handle both [B, C, H, W] and [B, H, W, C] formats
    #         # Handle both [B, C, H, W] and [B, H, W, C] formats
    #         is_channels_first = image.shape[1] == 3  # Check if channels are in dimension 1

    #         if is_channels_first:
    #             # Convert [B, C, H, W] to [B, H, W, C] for processing
    #             image = image.permute(0, 2, 3, 1)
            
    #         if train:
    #             # Convert from [-1, 1] to [0, 1] for PyTorch augmentations
    #             image = image / 2.0 + 0.5

    #             # Apply PyTorch-based augmentations
    #             if "wrist" not in key:
    #                 # Geometric augmentations for non-wrist cameras
    #                 height, width = image.shape[1:3]

    #                 # Random crop and resize
    #                 crop_height = int(height * 0.95)
    #                 crop_width = int(width * 0.95)

    #                 # Random crop
    #                 max_h = height - crop_height
    #                 max_w = width - crop_width
    #                 if max_h > 0 and max_w > 0:
    #                     # Use tensor operations instead of .item() for torch.compile compatibility
    #                     start_h = torch.randint(0, max_h + 1, (1,), device=image.device)
    #                     start_w = torch.randint(0, max_w + 1, (1,), device=image.device)
    #                     image = image[:, start_h : start_h + crop_height, start_w : start_w + crop_width, :]

    #                 # Resize back to original size
    #                 image = torch.nn.functional.interpolate(
    #                     image.permute(0, 3, 1, 2),  # [b, h, w, c] -> [b, c, h, w]
    #                     size=(height, width),
    #                     mode="bilinear",
    #                     align_corners=False,
    #                 ).permute(0, 2, 3, 1)  # [b, c, h, w] -> [b, h, w, c]
    #                 # Random rotation (small angles)
    #                 # Use tensor operations instead of .item() for torch.compile compatibility
    #                 angle = torch.rand(1, device=image.device) * 10 - 5  # Random angle between -5 and 5 degrees
    #                 if torch.abs(angle) > 0.1:  # Only rotate if angle is significant
    #                     # Convert to radians
    #                     angle_rad = angle * torch.pi / 180.0

    #                     # Create rotation matrix
    #                     cos_a = torch.cos(angle_rad)
    #                     sin_a = torch.sin(angle_rad)

    #                     # Apply rotation using grid_sample
    #                     grid_x = torch.linspace(-1, 1, width, device=image.device)
    #                     grid_y = torch.linspace(-1, 1, height, device=image.device)

    #                     # Create meshgrid
    #                     grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")

    #                     # Expand to batch dimension
    #                     grid_x = grid_x.unsqueeze(0).expand(image.shape[0], -1, -1)
    #                     grid_y = grid_y.unsqueeze(0).expand(image.shape[0], -1, -1)

    #                     # Apply rotation transformation
    #                     grid_x_rot = grid_x * cos_a - grid_y * sin_a
    #                     grid_y_rot = grid_x * sin_a + grid_y * cos_a

    #                     # Stack and reshape for grid_sample
    #                     grid = torch.stack([grid_x_rot, grid_y_rot], dim=-1)

    #                     image = torch.nn.functional.grid_sample(
    #                         image.permute(0, 3, 1, 2),  # [b, h, w, c] -> [b, c, h, w]
    #                         grid,
    #                         mode="bilinear",
    #                         padding_mode="zeros",
    #                         align_corners=False,
    #                     ).permute(0, 2, 3, 1)  # [b, c, h, w] -> [b, h, w, c]

    #             # Color augmentations for all cameras
    #             # Random brightness
    #             # Use tensor operations instead of .item() for torch.compile compatibility
    #             brightness_factor = 0.7 + torch.rand(1, device=image.device) * 0.6  # Random factor between 0.7 and 1.3
    #             image = image * brightness_factor

    #             # Random contrast
    #             # Use tensor operations instead of .item() for torch.compile compatibility
    #             contrast_factor = 0.6 + torch.rand(1, device=image.device) * 0.8  # Random factor between 0.6 and 1.4
    #             mean = image.mean(dim=[1, 2, 3], keepdim=True)
    #             image = (image - mean) * contrast_factor + mean

    #             # Random saturation (convert to HSV, modify S, convert back)
    #             # For simplicity, we'll just apply a random scaling to the color channels
    #             # Use tensor operations instead of .item() for torch.compile compatibility
    #             saturation_factor = 0.5 + torch.rand(1, device=image.device) * 1.0  # Random factor between 0.5 and 1.5
    #             gray = image.mean(dim=-1, keepdim=True)
    #             image = gray + (image - gray) * saturation_factor

    #             # Clamp values to [0, 1]
    #             image = torch.clamp(image, 0, 1)

    #             # Back to [-1, 1]
    #             image = image * 2.0 - 1.0

    #         # Convert back to [B, C, H, W] format if it was originally channels-first
    #         if is_channels_first:
    #             image = image.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]

    #         out_images[key] = image

    #     for key in image_masks:
    #         image_masks[key] = torch.from_numpy(np.array(image_masks[key]))

    #     processed["images"] = out_images
    #     processed["image_masks"] = image_masks

    #     return BatchFeature(data={**processed})

    def __call__(self, instances: Sequence[Dict]) -> BatchFeature:
        train = "actions" in instances[0]
        processed = {}

        for key in instances[0].keys():
            if key == "images":
                for cam_key in instances[0]["images"].keys():
                    image_batch = np.stack(
                        [instance["images"][cam_key] for instance in instances], axis=0
                    )
                    image_tensor = torch.from_numpy(image_batch)
                    target_size = self.image_resolution.get(
                        cam_key,
                        self.image_resolution.get(
                            "default", (image_tensor.shape[-2], image_tensor.shape[-1])
                        ),
                    )
                    processed["images"][cam_key] = self.resize_with_pad(image_tensor, target_size)

        return BatchFeature(data=processed)

    def post_process(self, actions: torch.Tensor) -> torch.Tensor:
        return actions