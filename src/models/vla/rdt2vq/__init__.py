"""RDT2VQ Model

RDT2 model with VQ-VAE action tokenization.

Auto-registers with HuggingFace transformers when imported.
"""

from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_rdt2_vq import RDT2VQConfig
from .modeling_rdt2_vq import RDT2VQModel
from .processor_rdt2_vq import RDT2VQProcessor

__all__ = [
    "RDT2VQConfig",
    "RDT2VQModel",
    "RDT2VQProcessor",
]

AutoConfig.register("rdt2vq", RDT2VQConfig)
AutoModel.register(RDT2VQConfig, RDT2VQModel)
AutoProcessor.register(RDT2VQConfig, RDT2VQProcessor)
