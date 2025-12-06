import numpy as np
import torch
from PIL import Image
from typing import Dict, Sequence, Optional, Any, Literal, Tuple, Callable
from transformers import AutoProcessor, ProcessorMixin, BatchFeature

from src.trainer.vla_trainer import register_processor
from src.utils.BaseProcessor import BaseProcessor, _DEFAULT_IMAGE_AUGMENTATION

# Default key mapping for RDT2VQ
_DEFAULT_KEY_MAPPING = {
    "images": {
        "left wrist": "images_dict.left.rgb",
        "right wrist": "images_dict.right.rgb",
    },
    "state": "cartesian_so3_dict.cartesian_pose_state",
    "actions": "cartesian_so3_dict.cartesian_pose_command",
    "prompt": "prompt",
}

@register_processor("rdt2vq")
class RDT2VQProcessor(ProcessorMixin, BaseProcessor):
    attributes = ["vlprocessor"]
    vlprocessor_class = "Qwen2_5_VLProcessor"

    def __init__(
        self,
        key_mapping: Optional[Dict[str, Any]] = None,
        image_resolution: Dict[str, Tuple[int, int]] = None,
        image_augmentation: Dict[str, Dict[str, Any]] = _DEFAULT_IMAGE_AUGMENTATION,
        vlprocessor=None,
        action_token_len: int = 27,
        max_action_dim: int = 20,
        valid_action: Optional[Dict[str, tuple]] = None,
        phase: Literal["train", "eval"] = "train",
        **kwargs):

        self.phase = phase

        # Store key_mapping
        self.key_mapping = key_mapping if key_mapping is not None else _DEFAULT_KEY_MAPPING

        # Store action parameters
        self.max_action_dim = max_action_dim
        self.valid_action = valid_action

        # Image processing
        self.image_resolution = image_resolution if image_resolution is not None else {
            "left wrist": (384, 384),
            "right wrist": (384, 384),
        }
        self.image_augmentation = image_augmentation

        if vlprocessor is None:
            self.vlprocessor = AutoProcessor.from_pretrained(
                "Qwen/Qwen2.5-VL-7B-Instruct",
                use_fast=True,
                local_files_only=True
            )
        else:
            self.vlprocessor = vlprocessor
        self.action_token_len = action_token_len
        self.action_token = "<action>"
        if self.action_token not in self.vlprocessor.tokenizer.get_vocab():
            self.vlprocessor.tokenizer.add_special_tokens(
                {"additional_special_tokens": [self.action_token]},
                replace_additional_special_tokens=False,
            )

        super().__init__(vlprocessor=self.vlprocessor)

    def build_input_transforms(self) -> Callable:
        """Build the complete per-sample transform pipeline."""
        # Create image transform
        image_transform = self.create_image_transform(
            images_mapping=self.key_mapping["images"],
            image_resolution=self.image_resolution,
            image_augmentation=self.image_augmentation,
            phase=self.phase,
            rescale_to_minus_one_one=True,
        )

        # Create state and action selection and padding transform
        state_action_transform = self.create_state_action_select_and_pad_transform(
            key_mapping=self.key_mapping,
            valid_action=self.valid_action,
            max_action_dim=self.max_action_dim,
        )

        # Compose all transforms
        transforms = [
            image_transform,
            state_action_transform,
        ]
        return self.compose_transforms(transforms)

    @classmethod
    def register_auto(cls):
        cls.register_for_auto_class("AutoProcessor")

    def __call__(self, instances: Sequence[Dict]) -> BatchFeature:
        first_instance = instances[0]

        # Get key mappings
        images_key = dict(self.key_mapping["images"])
        prompt_key = self.key_mapping["prompt"]
        actions_key = self.key_mapping.get("actions")

        # Process actions if training
        actions_batch = None
        if actions_key and actions_key in first_instance:
            # Actions are already selected, padded, and converted to tensor in per-sample transform
            actions_batch = torch.stack([instance[actions_key] for instance in instances], dim=0)

        # Process images - concatenate left and right wrist horizontally
        image_list = []
        for instance in instances:
            # Collect wrist images
            wrist_images = []
            for cam in ["left wrist", "right wrist"]:
                dataset_key = images_key[cam]
                img = instance[dataset_key]

                # Convert to numpy array
                if isinstance(img, torch.Tensor):
                    # Convert from (C, H, W) to (H, W, C) and denormalize from [-1, 1] to [0, 255]
                    img_array = img.permute(1, 2, 0).cpu().numpy()
                    img_array = ((img_array + 1) * 127.5).astype(np.uint8)
                elif isinstance(img, np.ndarray):
                    img_array = img
                else:
                    img_array = np.array(img)

                wrist_images.append(img_array)

            # Concatenate horizontally and convert to PIL
            concatenated_image = np.concatenate(wrist_images, axis=1)  # (H, W * 2, C)
            pil_image = Image.fromarray(concatenated_image).convert("RGB")
            image_list.append([pil_image])

        # Process prompts and create messages
        text_list = []
        for instance in instances:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": instance[prompt_key]},
                    ],
                }
            ]

            # Training mode: add assistant response with action tokens
            if actions_batch is not None:
                messages.append(
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": f"<|quad_start|>{'<action>' * self.action_token_len}<|quad_end|>"}
                        ],
                    },
                )

            text = self.vlprocessor.apply_chat_template(messages, add_generation_prompt=False)

            # Evaluation mode: prepare for generation
            if actions_batch is None:
                text += "<|im_start|>assistant\n<|quad_start|>"

            text_list.append(text.strip())

        # Process all texts and images with the vision-language processor
        processed = self.vlprocessor(text=text_list, images=image_list, return_tensors="pt", padding=True)

        # Training mode: prepare labels and actions
        if actions_batch is not None:
            labels = processed["input_ids"].clone()
            labels[labels == self.vlprocessor.tokenizer.pad_token_id] = -100

            assistant_marker = "assistant"
            assistant_marker_id = self.vlprocessor.tokenizer.convert_tokens_to_ids(assistant_marker)

            for i in range(labels.shape[0]):
                input_ids = processed["input_ids"][i].tolist()
                try:
                    start_index = input_ids.index(assistant_marker_id)
                except ValueError:
                    # If assistant marker not found, use end of sequence
                    start_index = len(input_ids)
                # Mask out everything before assistant response
                labels[i, : start_index - 1] = -100

            processed["labels"] = labels
            processed["actions"] = actions_batch

        return BatchFeature(data={**processed})



