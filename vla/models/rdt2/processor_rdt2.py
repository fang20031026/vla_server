from transformers import AutoProcessor, PretrainedConfig, ProcessorMixin
from vla.models.rdt2.vqvae.multivqvae import MultiVQVAE
from vla.models.rdt2.normalizer import LinearNormalizer
from abc import ABCMeta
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

    def __call__(self, data: DataDict) -> DataDict:
        """
        处理单个样本，返回包含处理结果的字典
        """
        # 1. 处理图像：合并左右手腕图像
        image = [data["images"][cam] for cam in ["left wrist", "right wrist"]]
        image = torch.cat(image, dim=1)  # (H, W * 2, C)
        
        # 2. 处理动作：编码为token
        if "actions" in data:
            data["actions"] = self.normalizer["action"].normalize(data["actions"]).detach()
            action_token = self.action_tokenizer.encode(data["actions"].detach().unsqueeze(0)).squeeze(0)  # 27
            action_input_ids = self.vlprocessor.tokenizer.vocab_size - (action_token + 1)

            # 3. 构建消息模板
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": data["prompt"]},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": f"<|quad_start|>{'<action>' * len(action_input_ids)}<|quad_end|>"}
                    ],
                },
            ]
        else:
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": data["prompt"]}],
                }
            ]

        # 4. 应用聊天模板
        text = self.vlprocessor.apply_chat_template(messages, add_generation_prompt=False)

        # 5. 使用vlprocessor处理文本和图像
        processed = self.vlprocessor(text=[text.strip()], images=[[image]], return_tensors="pt", padding=True)
        
        # 6. 替换action token为实际的action ids
        if "actions" in data:
            input_ids = processed["input_ids"][0]  # 取第一个（也是唯一一个）样本
            action_idx = (
                input_ids
                == self.vlprocessor.tokenizer.additional_special_tokens_ids[
                    self.vlprocessor.tokenizer.additional_special_tokens.index("<action>")
                ]
            )
            input_ids[action_idx] = action_input_ids
        
            # 7. 创建labels
            labels = input_ids.clone()
            labels[labels == self.vlprocessor.tokenizer.pad_token_id] = -100
        
            # 8. 设置assistant之前的token为-100（不计算loss）
            assistant_marker = "assistant"
            assistant_marker_id = self.vlprocessor.tokenizer.convert_tokens_to_ids(assistant_marker)
        
            input_ids_list = input_ids.tolist()
            try:
                start_index = input_ids_list.index(assistant_marker_id)
            except ValueError:
                # TODO(bangguo): inspect the occurrence of this error
                start_index = len(input_ids_list)
            labels[:start_index - 1] = -100
            
        # 9. 返回处理结果
        result = DataDict()
        result["input_ids"] = input_ids.unsqueeze(0)  # 保持batch维度
        result["attention_mask"] = processed["attention_mask"]
        result["pixel_values"] = processed["pixel_values"]
        if "actions" in data:
            result["labels"] = labels.unsqueeze(0)  # 保持batch维度
        
        return result
        
    def process_batch(self, examples: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        """
        批量处理多个已处理的样本，主要负责对齐和合并操作
        """
        # 批量对齐和合并
        batch = {}
        for key in examples[0].keys():
            if key in ["input_ids", "labels"]:
                # 对于需要padding的序列，使用pad_sequence
                sequences = [example[key].squeeze(0) for example in examples]
                batch[key] = torch.nn.utils.rnn.pad_sequence(
                    sequences, 
                    batch_first=True, 
                    padding_value=self.vlprocessor.tokenizer.pad_token_id if key == "input_ids" else -100
                )
            else:
                # 对于其他张量，直接stack
                batch[key] = torch.stack([example[key].squeeze(0) for example in examples])
        
        return batch

