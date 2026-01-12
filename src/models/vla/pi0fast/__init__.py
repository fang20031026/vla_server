"""Pi0Fast Model

Optimized Vision-Language-Action model for faster inference.

Auto-registers with HuggingFace transformers when imported.
"""

from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_pi0fast import Pi0FastConfig
from .modeling_pi0fast import Pi0FastModel
from .processor_pi0fast import Pi0FastProcessor

__all__ = [
    "Pi0FastConfig",
    "Pi0FastModel",
    "Pi0FastProcessor",
]

AutoConfig.register("pi0fast", Pi0FastConfig)
AutoModel.register(Pi0FastConfig, Pi0FastModel)
AutoProcessor.register(Pi0FastConfig, Pi0FastProcessor)
