from transformers import AutoProcessor, PretrainedConfig, ProcessorMixin, BatchFeature, Qwen2_5_VLProcessor
import torch
from vla.models.rdt2.normalizer import LinearNormalizer
import numpy as np
from typing import Dict, Sequence, Any, TypeAlias
from PIL import Image


DataDict: TypeAlias = dict[str, Any]

class RDT2FMProcessorConfig(PretrainedConfig):
    model_type = "rdt2fm_processor"
    def __init__(
        self,
        vl_model="Qwen/Qwen2.5-VL-7B-Instruct",
        normalizer_path="/kpfs-regular/xavier/code/checkpoints/RDT2-Norm/umi_normalizer_wo_downsample_indentity_rot.pt",
        **kwargs):
        super().__init__(**kwargs)
        self.vl_model = vl_model
        self.normalizer_path = normalizer_path

class RDT2FMProcessor(ProcessorMixin):
    attributes = ["vlprocessor"]
    vlprocessor_class = "Qwen2_5_VLProcessor"

    def __init__(self, vlprocessor=None, normalizer=None, config=None, **kwargs):
        super().__init__(vlprocessor, **kwargs)
        self.config = config or RDT2FMProcessorConfig()
        if vlprocessor is None:
            self.vlprocessor = AutoProcessor.from_pretrained(self.config.vl_model, use_fast=True)

        if normalizer is None:
            self._normalizer = LinearNormalizer.load(self.config.normalizer_path)
        else:
            self._normalizer = normalizer

        self._normalizer.eval()

    def save_pretrained(self, save_directory, **kwargs):
        super().save_pretrained(save_directory, **kwargs)
        self.config.save_pretrained(save_directory)
    
    @classmethod
    def register_auto(cls):
        cls.register_for_auto_class("AutoProcessor")

    def __call__(self, examples: Sequence[Dict]) -> BatchFeature:
        texts = []
        images = []
        actions = []
        for example in examples:
            image = [example["images"][cam] for cam in ["left wrist", "right wrist"]]
            image = np.array(np.concatenate(image, axis=1))  # (H, W * 2, C)
            image = Image.fromarray(image).convert("RGB")
            action = example["actions"]

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": example["prompt"]},
                    ],
                }
            ]

            text = self.vlprocessor.apply_chat_template(messages, add_generation_prompt=False)
            text += "<|im_start|>assistant\n<|quad_start|>"

            texts.append(text)
            images.append([image])
            actions.append(action)

        inputs = self.vlprocessor(text=texts, images=images, return_tensors="pt", padding=True)
        actions = torch.stack(actions, dim=0)  # (B, T, 20)

        batch = {
            "vision_language_model_inputs": inputs,
            "states": torch.zeros((actions.shape[0], 1, 20)),
            "actions": actions,
        }

        return BatchFeature(data={**batch})


