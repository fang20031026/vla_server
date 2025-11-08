import torch
import numpy as np
from typing import Sequence, Dict, List, ClassVar, Any
from transformers import ProcessorMixin, GemmaTokenizer, BatchFeature

from ..utils.BaseProcessor import BaseProcessor
from vla.trainer.processor_factory import register_processor

_DEFAULT_IMAGE_AUGMENTATION: dict[str, dict[str, Any]] = {
    "head": {
        "random_resized_crop": {
            "scale": (0.95, 0.95),
            "ratio": (1.0, 1.0),
        },
        "rotation": {
            "degrees": (-5.0, 5.0),
            "fill": 0.0,
        },
        "color_jitter": {
            "brightness": (0.7, 1.3),
            "contrast": (0.6, 1.4),
            "saturation": (0.5, 1.5),
        },
    },
    "left wrist": {
        "color_jitter": {
            "brightness": (0.7, 1.3),
            "contrast": (0.6, 1.4),
            "saturation": (0.5, 1.5),
        },
    },
    "right wrist": {
        "color_jitter": {
            "brightness": (0.7, 1.3),
            "contrast": (0.6, 1.4),
            "saturation": (0.5, 1.5),
        },
    },
}

@register_processor("pi05")
class Pi05Processor(ProcessorMixin, BaseProcessor):
    attributes: ClassVar[List[str]] = ["tokenizer"]
    tokenizer_class: str = "GemmaTokenizer"
    def __init__(
        self,
        image_resolution: dict[str, (int, int)] = {"head": (224, 224), "left wrist": (224, 224), "right wrist": (224, 224)},
        image_augmentation: dict[str, dict[str, Any]] = _DEFAULT_IMAGE_AUGMENTATION,
        max_len = 200,
        tokenizer=None,
        **kwargs):
        self.image_resolution = image_resolution
        self.image_transform = self._build_image_transformers(image_augmentation)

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

    def __call__(self, instances: Sequence[Dict]) -> BatchFeature:
        train = "actions" in instances[0]
        processed = {}

        for key in instances[0].keys():
            if key == "images":
                processed["images"], processed["image_masks"] = [], []
                for cam_key in instances[0]["images"].keys():
                    processed.setdefault("images", {})
                    image_batch = torch.stack([instance["images"][cam_key] for instance in instances], axis=0)

                    target_size = self.image_resolution.get(
                        cam_key,
                        self.image_resolution.get(
                            "default", (image_batch.shape[-2], image_batch.shape[-1])
                        ),
                    )
                    resized_image = self.resize_with_pad(image_batch, target_size)
                    if train and cam_key in self.image_transform:
                        resized_image = self.image_transform[cam_key](resized_image)
                    resized_image = resized_image * 2 - 1  # [0, 1] -> [-1, 1]
                    processed["images"].append(resized_image)
                    processed["image_masks"].append(torch.stack([instance["image_masks"][cam_key] for instance in instances], axis=0))

            elif key == "state":
                processed["state"] = torch.from_numpy(np.stack([instance["state"] for instance in instances], axis=0))

            elif key == "prompt":
                cleaned_text = [instance["prompt"].strip().replace("_", " ").replace("\n", " ") for instance in instances]
                discretized_state = [np.digitize(instance["state"], bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1 for instance in instances]
                state_str = [" ".join(map(str, discretized_state)) for discretized_state in discretized_state]
                full_prompt = [f"Task: {cleaned_text}, State: {state_str};\nAction: " for cleaned_text, state_str in zip(cleaned_text, state_str, strict=True)]
                inputs = self.tokenizer(
                    full_prompt,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=self.max_len,
                    padding=True,
                    return_tensors="pt",
                )
                processed["input_ids"], processed["attention_mask"] = inputs["input_ids"], inputs["attention_mask"].bool()

            elif key == "actions":
                actions_batch = np.stack([instance["actions"] for instance in instances], axis=0)
                processed["actions"] = torch.from_numpy(actions_batch)

        return BatchFeature(data=processed)

    def post_process(self, actions: torch.Tensor) -> torch.Tensor:
        return actions