import numpy as np
import torch
from PIL import Image
from typing import Dict, Sequence
from transformers import AutoProcessor, PretrainedConfig, ProcessorMixin, BatchFeature


class RDT2VQProcessorConfig(PretrainedConfig):
    model_type = "rdt2vq_processor"
    def __init__(
        self,
        vl_model="Qwen/Qwen2.5-VL-7B-Instruct",
        action_token_len=27,
        **kwargs):
        super().__init__(**kwargs)
        self.vl_model = vl_model
        self.action_token_len = action_token_len

class RDT2VQProcessor(ProcessorMixin):
    attributes = ["vlprocessor"]
    vlprocessor_class = "Qwen2_5_VLProcessor"

    def __init__(self, vlprocessor=None, config=None, **kwargs):
        super().__init__(vlprocessor, **kwargs)
        self.config = config or RDT2VQProcessorConfig()
        if vlprocessor is None:
            self.vlprocessor = AutoProcessor.from_pretrained(self.config.vl_model, use_fast=True)

        self.action_token = "<action>"
        if self.action_token not in self.vlprocessor.tokenizer.get_vocab():
            self.vlprocessor.tokenizer.add_special_tokens(
                {"additional_special_tokens": [self.action_token]},
                replace_additional_special_tokens=False,
            )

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

            if train:
                messages.append(
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": f"<|quad_start|>{'<action>' * self.config.action_token_len}<|quad_end|>"}
                        ],
                    },
                )
                action = example["actions"]
                actions.append(action)

            text = self.vlprocessor.apply_chat_template(messages, add_generation_prompt=False)

            if not train:
                text += "<|im_start|>assistant\n<|quad_start|>"
            texts.append(text.strip())
            images.append([image])

        processed = self.vlprocessor(text=texts, images=images, return_tensors="pt", padding=True)

        if train:
            labels = processed["input_ids"].clone()
            labels[labels == self.vlprocessor.tokenizer.pad_token_id] = -100
            # labels[labels == image_token_id] = -100
            assistant_marker = "assistant"
            assistant_marker_id = self.vlprocessor.tokenizer.convert_tokens_to_ids(
                assistant_marker
            )

            for i in range(labels.shape[0]):
                input_ids = processed["input_ids"][i].tolist()
                try:
                    start_index = input_ids.index(assistant_marker_id)
                except ValueError:
                    # TODO(bangguo): inspect the occurrence of this error
                    start_index = len(input_ids)
                labels[i, : start_index - 1] = -100
            processed["labels"] = labels
            processed["actions"] = torch.from_numpy(np.stack(actions, axis=0))

        return BatchFeature(data={**processed})
        


