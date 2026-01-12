"""Pi0Small Model

Lightweight Vision-Action model based on Pi0 architecture.

Auto-registers with HuggingFace transformers when imported.
"""

from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_pi0_small import Pi0SmallConfig
from .modeling_pi0_small import Pi0SmallModel
from .processor_pi0_small import Pi0SmallProcessor

__all__ = [
    "Pi0SmallConfig",
    "Pi0SmallModel",
    "Pi0SmallProcessor",
]

AutoConfig.register("pi0_small", Pi0SmallConfig)
AutoModel.register(Pi0SmallConfig, Pi0SmallModel)
AutoProcessor.register(Pi0SmallConfig, Pi0SmallProcessor)
