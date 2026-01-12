"""RynnecVLA Model

RYNNEC architecture with mixture of experts for Vision-Language-Action.

Auto-registers with HuggingFace transformers when imported.
"""

from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_rynnec_with_expert import RynnecWithExpertConfig
from .modeling_rynnec_with_expert import RynnecWithExpertModel
from .processor_rynnec_with_expert import RynnecVlaProcessorConfig, RynnecVlaProcessor

__all__ = [
    "RynnecWithExpertConfig",
    "RynnecWithExpertModel",
    "RynnecVlaProcessorConfig",
    "RynnecVlaProcessor",
]

AutoConfig.register("rynnec_with_expert", RynnecWithExpertConfig)
AutoConfig.register("rynnec_vla_processor", RynnecVlaProcessorConfig)
AutoModel.register(RynnecWithExpertConfig, RynnecWithExpertModel)
AutoProcessor.register(RynnecVlaProcessorConfig, RynnecVlaProcessor)
