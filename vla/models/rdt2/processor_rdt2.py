from transformers import AutoProcessor
from vla.models.rdt2.vqvae.multivqvae import MultiVQVAE
from vla.models.rdt2.processor import ProcessorMixin
from abc import ABCMeta
import torch


class RDT2Processor(ProcessorMixin, metaclass=ABCMeta):
    def __init__(self):
        self.vl_processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=True)
        self.action_tokenizer = MultiVQVAE.from_pretrained("robotics-diffusion-transformer/RVQActionTokenizer").eval()
        
        self.vl_processor.tokenizer.add_special_tokens(
            {"additional_special_tokens": ["<action>"]},
            replace_additional_special_tokens=False,
        )

    def process_batch(self, examples):
        texts = []
        images = []
        actions = []
        for example in examples:
            image = [example["images"][cam] for cam in ["left wrist", "right wrist"]]
            image = torch.cat(image, dim=1)  # (H, W * 2, C)
            action_token = self.action_tokenizer.encode(example["actions"].detach().unsqueeze(0)).squeeze(0) # 27
            action_input_ids = self.vl_processor.tokenizer.vocab_size - (action_token + 1)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": inst["prompt"]},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": f"<|quad_start|>{'<action>' * len(action_input_ids)}<|quad_end|>"}
                    ],
                },
            ]

            text = self.vl_processor.apply_chat_template(messages, add_generation_prompt=False)

            texts.append(text.strip())
            images.append([image])
            actions.append(action_input_ids)

        batch = self.vl_processor(text=texts, images=images, return_tensors="pt", padding=True)

        for i, (input_ids, action) in enumerate(zip(batch["input_ids"], actions)):
            action_idx = (
                input_ids
                == self.vl_processor.tokenizer.additional_special_tokens_ids[
                    self.vl_processor.tokenizer.additional_special_tokens.index("<action>")
                ]
            )
            input_ids[action_idx] = action
            batch["input_ids"][i] = input_ids

        labels = batch["input_ids"].clone()
        labels[labels == self.vl_processor.tokenizer.pad_token_id] = -100
        # labels[labels == image_token_id] = -100
        assistant_marker = "assistant"
        assistant_marker_id = self.vl_processor.tokenizer.convert_tokens_to_ids(
            assistant_marker
        )

        for i in range(labels.shape[0]):
            input_ids = batch["input_ids"][i].tolist()
            try:
                start_index = input_ids.index(assistant_marker_id)
            except ValueError:
                # TODO(bangguo): inspect the occurrence of this error
                start_index = len(input_ids)
            labels[i, : start_index - 1] = -100
        batch["labels"] = labels
        return batch