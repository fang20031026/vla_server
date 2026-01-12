"""Pi05 Model

Enhanced Vision-Language-Action model with improved architecture.

Auto-registers with HuggingFace transformers when imported.
"""

from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_pi05 import Pi05Config
from .modeling_pi05 import Pi05Model
from .processor_pi05 import Pi05Processor

__all__ = [
    "Pi05Config",
    "Pi05Model",
    "Pi05Processor",
]

AutoConfig.register("pi05", Pi05Config)
AutoModel.register(Pi05Config, Pi05Model)
AutoProcessor.register(Pi05Config, Pi05Processor)
