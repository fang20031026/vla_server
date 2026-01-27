"""Lumo1 Model

Base Vision-Language-Action model for robot learning.

Auto-registers with HuggingFace transformers when imported.
"""

from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_lumo1 import Lumo1Config
from .modeling_lumo1 import Lumo1
from .processor_lumo1 import Lumo1Processor

__all__ = [
    "Lumo1Config",
    "Lumo1Model",
    "Lumo1Processor",
]

AutoConfig.register("lumo1", Lumo1Config)
AutoModel.register(Lumo1Config, Lumo1)
AutoProcessor.register(Lumo1Config, Lumo1Processor)
