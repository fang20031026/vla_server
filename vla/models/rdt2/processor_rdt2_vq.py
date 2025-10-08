from transformers import AutoProcessor, PretrainedConfig, ProcessorMixin, BatchFeature, Qwen2_5_VLProcessor
from vla.models.rdt2.vqvae.multivqvae import MultiVQVAE
from vla.models.rdt2.normalizer import LinearNormalizer
import numpy as np
from typing import Dict, Sequence, Any, TypeAlias
from PIL import Image

DataDict: TypeAlias = dict[str, Any]

class RDT2VQProcessorConfig(PretrainedConfig):
    model_type = "rdt2vq_processor"
    def __init__(
        self,
        vl_model="Qwen/Qwen2.5-VL-7B-Instruct",
        action_model="robotics-diffusion-transformer/RVQActionTokenizer",
        normalizer_path="/kpfs-regular/xavier/code/checkpoints/RDT2-Norm/umi_normalizer_wo_downsample_indentity_rot.pt",
        **kwargs):
        super().__init__(**kwargs)
        self.vl_model = vl_model
        self.action_model = action_model
        self.normalizer_path = normalizer_path

class RDT2VQProcessor(ProcessorMixin):
    attributes = ["vlprocessor"]
    vlprocessor_class = "Qwen2_5_VLProcessor"

    def __init__(self, vlprocessor=None, action_tokenizer=None, normalizer=None, config=None, **kwargs):
        super().__init__(vlprocessor, **kwargs)
        self.config = config or RDT2VQProcessorConfig()
        if vlprocessor is None:
            self.vlprocessor = AutoProcessor.from_pretrained(self.config.vl_model, use_fast=True)

        if action_tokenizer is None:
            self._action_tokenizer = MultiVQVAE.from_pretrained(self.config.action_model)
        else:
            self._action_tokenizer = action_tokenizer
        if normalizer is None:
            self._normalizer = LinearNormalizer.load(self.config.normalizer_path)
        else:
            self._normalizer = normalizer
        self.action_token = "<action>"
        if self.action_token not in self.vlprocessor.tokenizer.get_vocab():
            self.vlprocessor.tokenizer.add_special_tokens(
                {"additional_special_tokens": [self.action_token]},
                replace_additional_special_tokens=False,
            )

        self._action_tokenizer.eval()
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
                action = self._normalizer["action"].normalize(example["actions"]).detach()
                action_token = self._action_tokenizer.encode(action.unsqueeze(0)).squeeze(0)  # 27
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

            if "actions" not in example:
                text += "<|im_start|>assistant\n<|quad_start|>"
            texts.append(text.strip())
            images.append([image])

        processed = self.vlprocessor(text=texts, images=images, return_tensors="pt", padding=True)

        if "actions" in examples[0]:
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


