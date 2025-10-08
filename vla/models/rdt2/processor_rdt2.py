from transformers import AutoProcessor, PretrainedConfig, ProcessorMixin, BatchFeature, Qwen2_5_VLProcessor
from vla.models.rdt2.vqvae.multivqvae import MultiVQVAE
from vla.models.rdt2.normalizer import LinearNormalizer
from abc import ABCMeta
import numpy as np
import torch
from typing import Dict, Sequence, Any, TypeAlias

DataDict: TypeAlias = dict[str, Any]

class RDT2ProcessorConfig(PretrainedConfig):
    model_type = "rdt2_processor"
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def save_pretrained(self, save_directory, **kwargs):
        super().save_pretrained(save_directory, **kwargs)

class RDT2Processor(ProcessorMixin):
    attributes = ["vlprocessor"]
    vlprocessor_class = "Qwen2_5_VLProcessor"

    def __init__(self, vlprocessor=None, action_tokenizer=None, normalizer=None, config=None, **kwargs):
        # 仅将 vlprocessor 交给 ProcessorMixin 做类型管理，
        # 自定义组件在本类中自行管理，避免 transformers 的类型校验报错
        super().__init__(vlprocessor, **kwargs)
        self.config = config or RDT2ProcessorConfig()
        if vlprocessor is None:
            self.vlprocessor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=True)
        # 自行管理自定义组件的实例化
        if action_tokenizer is None:
            self.action_tokenizer = MultiVQVAE.from_pretrained("robotics-diffusion-transformer/RVQActionTokenizer")
        else:
            self.action_tokenizer = action_tokenizer
        if normalizer is None:
            self.normalizer = LinearNormalizer.load(self.config.normalizer_path)
        else:
            self.normalizer = normalizer
        self.action_token = "<action>"
        if self.action_token not in self.vlprocessor.tokenizer.get_vocab():
            self.vlprocessor.tokenizer.add_special_tokens(
                {"additional_special_tokens": [self.action_token]},
                replace_additional_special_tokens=False,
            )

        self.action_tokenizer.eval()
        self.normalizer.eval()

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
            print("examples keys", example.keys())
            image = [example["images"][cam] for cam in ["left wrist", "right wrist"]]
            image = np.array(np.concatenate(image, axis=1))  # (H, W * 2, C)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": example["prompt"]},
                    ],
                }
            ]
            if "actions" in example:
                action = self.normalizer["action"].normalize(example["actions"]).detach()
                action_token = self.action_tokenizer.encode(action.unsqueeze(0)).squeeze(0)  # 27
                action_input_ids = self.vlprocessor.tokenizer.vocab_size - (action_token + 1)
                messages.append(
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": f"<|quad_start|>{'<action>' * len(action_input_ids)}<|quad_end|>"}
                        ],
                    },
                )
                actions.append(action_input_ids)
            text = self.vlprocessor.apply_chat_template(messages, add_generation_prompt=False)

            texts.append(text.strip())
            images.append([image])

        processed = self.vlprocessor(text=texts, images=images, return_tensors="pt", padding=True)

        if "actions" in examples:
            for i, (input_ids, action) in enumerate(zip(processed["input_ids"], actions)):
                action_idx = (
                    input_ids
                    == self.vlprocessor.tokenizer.additional_special_tokens_ids[
                        self.vlprocessor.tokenizer.additional_special_tokens.index("<action>")
                    ]
                )
                input_ids[action_idx] = action
                processed["input_ids"][i] = input_ids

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

        return BatchFeature(data={**processed})


