"""Qwen3Value Model

Value estimation model based on Qwen3-VL architecture for reward modeling.

Auto-registers with HuggingFace transformers when imported.
"""

from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_qwen3_value import Qwen3ValueConfig
from .modeling_qwen3_value import Qwen3ValueModel
from .processor_qwen3_value import Qwen3ValueProcessor

__all__ = [
    "Qwen3ValueConfig",
    "Qwen3ValueModel",
    "Qwen3ValueProcessor",
]

AutoConfig.register("qwen3value", Qwen3ValueConfig)
AutoModel.register(Qwen3ValueConfig, Qwen3ValueModel)
AutoProcessor.register(Qwen3ValueConfig, Qwen3ValueProcessor)
