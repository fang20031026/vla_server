import torch
import numpy as np
from PIL import Image
from typing import Dict, Sequence
from transformers import AutoProcessor, PretrainedConfig, ProcessorMixin, BatchFeature
from third_parts.rdt2 import LinearNormalizer
from vla.trainer.vla_trainer import register_processor

@register_processor("rdt2fm")
class RDT2FMProcessorConfig(PretrainedConfig):
    model_type = "rdt2fm_processor"
    def __init__(
        self,
        vl_model="Qwen/Qwen2.5-VL-7B-Instruct",
        normalizer_path="/perception/xavier/checkpoints/RDT2-Norm/umi_normalizer_wo_downsample_indentity_rot.pt",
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
        train = "actions" in examples[0]
        texts = []
        images = []
        # states = []
        actions = []

        for example in examples:
            image = [example["images"][cam] for cam in ["left wrist", "right wrist"]]
            image = np.array(np.concatenate(image, axis=1))  # (H, W * 2, C)
            image = Image.fromarray(image).convert("RGB")
            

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
            # states.append(torch.from_numpy(example["state"]))
            if train:
                actions.append(torch.from_numpy(example["actions"]))

        inputs = self.vlprocessor(text=texts, images=images, return_tensors="pt", padding=True)
        

        batch = {
            "vision_language_model_inputs": inputs,
            "states": torch.zeros((len(examples), 1, 20)), # (B, 1, 20)
        }

        if train:
            batch["actions"] = torch.stack(actions, dim=0) # (B, T, 20)

        return BatchFeature(data={**batch})


