"""Qwen3Adv Model

Advantage estimation model based on Qwen3-VL architecture for predicting value difference between two states.

Auto-registers with HuggingFace transformers when imported.
"""

from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_qwen3_adv import Qwen3AdvConfig
from .modeling_qwen3_adv import Qwen3AdvModel
from .processor_qwen3_adv import Qwen3AdvProcessor

__all__ = [
    "Qwen3AdvConfig",
    "Qwen3AdvModel",
    "Qwen3AdvProcessor",
]

AutoConfig.register("qwen3adv", Qwen3AdvConfig)
AutoModel.register(Qwen3AdvConfig, Qwen3AdvModel)
AutoProcessor.register(Qwen3AdvConfig, Qwen3AdvProcessor)
