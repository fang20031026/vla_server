"""RDT2FM Model

RDT2 model with flow matching for action generation.

Auto-registers with HuggingFace transformers when imported.
"""

from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_rdt2_fm import RDT2FMConfig
from .modeling_rdt2_fm import RDT2FMModel
from .processor_rdt2_fm import RDT2FMProcessor

__all__ = [
    "RDT2FMConfig",
    "RDT2FMModel",
    "RDT2FMProcessor",
]

AutoConfig.register("rdt2fm", RDT2FMConfig)
AutoModel.register(RDT2FMConfig, RDT2FMModel)
AutoProcessor.register(RDT2FMConfig, RDT2FMProcessor)
