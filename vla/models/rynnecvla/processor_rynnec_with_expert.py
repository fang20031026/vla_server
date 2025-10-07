from transformers import PretrainedConfig, ProcessorMixin, AutoTokenizer
from third_parts.rynnec.model.videollama3_encoder import Videollama3ImageProcessor
from typing import Optional, Dict, List, Any
from transformers.tokenization_utils_base import TextInput
from transformers.image_utils import ImageInput
import torch
import logging
from torch.utils.data import default_collate
from vla.datasets.lerobot_dataset.data_dict import DataDict

class RynnecVlaProcessorConfig(PretrainedConfig):
    model_type = "rynnec_vla_processor"

    def __init__(
        self,
        vision_model="DAMO-NLP-SG/VL3-SigLIP-NaViT",
        text_model="DAMO-NLP-SG/VideoLLaMA3-2B-Image",
        **kwargs):
        super().__init__(**kwargs)
        self.vision_model = vision_model
        self.text_model = text_model

class RynnecVlaProcessor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer"]
    image_processor_class = "Videollama3ImageProcessor"
    tokenizer_class = ("Qwen2Tokenizer","Qwen2TokenizerFast")

    def __init__(self, image_processor=None, tokenizer=None,
                 config=None, chat_template=None, **kwargs):
        super().__init__(image_processor, tokenizer, chat_template, **kwargs)
        self.config = config or RynnecVlaProcessorConfig()
        if image_processor is None:
            self.image_processor = Videollama3ImageProcessor.from_pretrained(self.config.vision_model)
        if tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.text_model, use_fast=True)
        
        self.image_token = "<image>"
        if self.image_token not in self.tokenizer.get_vocab():
            self.tokenizer.add_tokens([self.image_token], special_tokens=True)

    def save_pretrained(self, save_directory, **kwargs):
        super().save_pretrained(save_directory, **kwargs)
        self.config.save_pretrained(save_directory)

    @classmethod
    def register_auto(cls):
        cls.register_for_auto_class("AutoProcessor")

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

    def __call__(self, data: DataDict) -> DataDict:
        results = DataDict()  
        image_inputs = self.process_images(
                images=data["images"],
                merge_size=self.merge_size,
                do_rescale=False,
                return_tensors="pt",
            )
        input_ids, image_tok_pos = self.process_text(data["prompt"], image_inputs)
        results["input_ids"] = input_ids
        results["image_tok_pos"] = image_tok_pos
        results["image_inputs"] = image_inputs

        results["pad_token_id"] = self.tokenizer.pad_token_id
        results["image_masks"] = image_inputs["pixel_values"].ne(self.tokenizer.pad_token_id)
        results["tokenized_prompt"] = input_ids
        results["tokenized_prompt_mask"] = input_ids.ne(self.tokenizer.pad_token_id)
        return results

    def process_batch(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch: Dict = {}
        for example in examples:
            input_ids, image_inputs, image_tok_pos = self.__call__(
                example["prompt"], example["images"], merge_size=2
            )
            example["image_inputs"] = image_inputs
            example["input_ids"] = input_ids
            example["pad_token_id"] = self.tokenizer.pad_token_id
            example["image_tok_pos"] = image_tok_pos

        example = examples[0]
        for k in example.keys():
            if k == "image_inputs" or k == "input_ids":
                continue
            batch[k] = default_collate([example[k] for example in examples])

        if "image_inputs" in example:
            keys_ref = set(example["image_inputs"].keys())
            batch_image_inputs: Dict[str, Dict[str, torch.Tensor]] = {}
            for cam_key in keys_ref:
                items = [example["image_inputs"][cam_key] for example in examples]

                device = items[0]["pixel_values"].device
                pixel_values = torch.cat([it["pixel_values"].to(device) for it in items], dim=0)
                grid_sizes   = torch.cat([it["grid_sizes"].to(device) for it in items], dim=0)
                merge_sizes  = torch.cat([it["merge_sizes"].to(device) for it in items], dim=0)
                batch_image_inputs[cam_key] = {
                    "pixel_values": pixel_values.contiguous(),
                    "grid_sizes": grid_sizes.contiguous(),
                    "merge_sizes": merge_sizes.contiguous(),
                }

            batch["image_inputs"] = batch_image_inputs
        
        input_ids = [example["input_ids"] for example in examples]
        padding_value = examples[0]["pad_token_id"]
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=padding_value)
        batch["tokenized_prompt"] = input_ids
        batch["tokenized_prompt_mask"] = input_ids.ne(padding_value)
        return batch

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



    
