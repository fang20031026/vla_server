"""VLA Adapter Model

Vision-Language-Action adapter for transfer learning.

Auto-registers with HuggingFace transformers when imported.
"""

from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_vla_adapter import VlaAdapterConfig
from .modeling_vla_adapter import VlaAdapterModel
from .processor_vla_adapter import VlaAdapterProcessor

__all__ = [
    "VlaAdapterConfig",
    "VlaAdapterModel",
    "VlaAdapterProcessor",
]

AutoConfig.register("vla_adapter", VlaAdapterConfig)
AutoModel.register(VlaAdapterConfig, VlaAdapterModel)
AutoProcessor.register(VlaAdapterConfig, VlaAdapterProcessor)
