from typing import Optional, Dict
from transformers.tokenization_utils_base import TextInput
from transformers.image_utils import ImageInput
from transformers.processing_utils import ProcessorMixin
from abc import ABCMeta
import torch
from transformers import AutoTokenizer
from third_parts.rynnec.model.videollama3_encoder import Videollama3ImageProcessor
import logging

CHAT_TEMPLATE = """
{%- set identifier = 'im' %}
{% for message in messages %}
    {% if message['role'] == 'stream' %}
        {% set identifier = 'stream' %}
    {% else %}
        {% set identifier = 'im' %}
    {% endif %}
    {% if message['role'] is not none %}
        {{- '<|' + identifier + '_start|>' + message['role'] + '\n' -}}
    {% endif %}
    {% if message['content'] is string %}
        {{- message['content'] + '<|' + identifier + '_end|>\n' -}}
    {% else %}
        {% for content in message['content'] %}
            {% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}
                {% if 'time' in content %}
                    {{- 'Time ' + content['time'] | round(1) | string + 's: ' -}}
                {% endif %}
                {{- image_token + '\n' -}}
            {% elif content['type'] == 'video' or 'video' in content or 'video_url' in content %}
                {% for i in range(content['num_frames']) %}
                    {% if 'timestamps' in content %}
                        {{- 'Time ' + content['timestamps'][i] | round(1) | string + 's:' -}}
                    {% endif %}
                    {% if i < content['num_frames'] - 1 %}
                        {{- image_token + ',' -}}
                    {% else %}
                        {{- image_token + '\n' -}}
                    {% endif %}
                {% endfor %}
            {% elif content['type'] == 'text' or 'text' in content %}
                {{- content['text'] -}}
            {% endif %}
        {% endfor %}
        {% if message['role'] is not none %}
            {{- '<|' + identifier + '_end|>\n' -}}
        {% endif %}
    {% endif %}
{% endfor %}
{% if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' -}}
    {% if add_think_prompt %}
        {{- '<think>\n' -}}
    {% endif %}
{% endif %}
"""


class RynnecVlaProcessor(ProcessorMixin, metaclass=ABCMeta):
    """
    Processor for Rynnec VLA.
    Modified from Videollama3Qwen2Processor
    """
    def __init__(
        self,
    ):
        self.image_processor = Videollama3ImageProcessor.from_pretrained("DAMO-NLP-SG/VL3-SigLIP-NaViT")
        self.tokenizer = AutoTokenizer.from_pretrained("DAMO-NLP-SG/VideoLLaMA3-2B-Image", use_fast=True)

        self.chat_template = CHAT_TEMPLATE
        self.image_token = "<image>"
        self.tokenizer.add_tokens([self.image_token], special_tokens=True)

    def process_text_with_label(
        self,
        text: TextInput,
        image_inputs: Dict[str, Dict[str, torch.Tensor]] = {},
    ):
        pass

    def process_text(
        self,
        text: TextInput,
        image_inputs: Dict[str, Dict[str, torch.Tensor]] = {},
        add_generation_prompt: bool = False,
    ):  
        image_keys = list(image_inputs.keys())
        # 1. create message
        messages = []
        # 2. add system message
        messages.append({
            "role": "system",
            "content": "You are a helpful assistant.",
        })
        # 3. add user instruction and observation
        content = []
        content.append({"type": "text", "text": "Observation:\n"})
        for key in image_keys:
            content.append({"type": "text", "text": f"{key} view: "})
            content.append({"type": "image"})
        content.append({"type": "text", "text": f"Instruction: {text}"})
        messages.append({
            "role": "user",
            "content": content,
        })

        # 2. apply chat template
        prompt = self.tokenizer.apply_chat_template(
            messages,
            chat_template=self.chat_template,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            image_token=self.image_token,
        )

        # 3. expand <image> according to each camera key's block number
        repeats_per_key = []
        for key in image_keys:
            grid_sizes = image_inputs[key].get("grid_sizes", [])[0]
            merge_sizes = image_inputs[key].get("merge_sizes", [])[0]
            if not torch.all(grid_sizes[1:] % merge_sizes == 0):
                logging.warning(
                    f"Grid size {grid_sizes} is not divisible by merge size. Some undesired errors may occur."
                )
            thw = (grid_sizes[1:] // merge_sizes).to(torch.int64)
            repeat = int(torch.prod(thw).item())
            repeats_per_key.append(repeat)

            label = f"{key} view: "
            pos_label = prompt.find(label)
            if pos_label < 0:
                raise ValueError(f"Label '{label}' not found in prompt")
            pos_tok = prompt.find(self.image_token, pos_label)
            if pos_tok < 0:
                raise ValueError(f"Image token '{self.image_token}' after '{label}' not found in prompt")
            prompt = (
                prompt[:pos_tok]
                + (self.image_token * repeat)
                + prompt[pos_tok + len(self.image_token) :]
            )

        # 4. split image token positions after tokenization according to each camera key
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")[0]
        image_token_id = self.tokenizer.convert_tokens_to_ids(self.image_token)
        all_pos = (input_ids == image_token_id).nonzero(as_tuple=False).squeeze(-1)
        if all_pos.numel() != sum(repeats_per_key):
            logging.warning(
                f"Number of <image> tokens ({all_pos.numel()}) != sum(repeats) ({sum(repeats_per_key)})."
            )
        splits = torch.split(all_pos, repeats_per_key)
        image_tok_pos = {k: pos for k, pos in zip(image_keys, splits)}
        return input_ids, image_tok_pos
    
    def process_images(
        self,
        images: Dict[str, ImageInput] = {},
        merge_size: Optional[int] = 1,
        **kwargs,
    ):
        if images is None:
            return {}
        image_inputs = {}
        for key, img in images.items():
            image_inputs[key] = self.image_processor(images=img, merge_size=merge_size, **kwargs)
        return image_inputs


    def __call__(self,
        text: TextInput,
        images: Dict[str, ImageInput] = {},
        merge_size: Optional[int] = 1,
    ):
        
        image_inputs = self.process_images(
                images=images,
                merge_size=merge_size,
                do_rescale=False,
                return_tensors="pt",
            )
        
        input_ids, image_tok_pos = self.process_text(text, image_inputs)
        return input_ids, image_inputs, image_tok_pos