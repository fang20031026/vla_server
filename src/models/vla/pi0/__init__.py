"""Pi0 Model

Base Vision-Language-Action model for robot learning.

Auto-registers with HuggingFace transformers when imported.
"""

from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_pi0 import Pi0Config
from .modeling_pi0 import Pi0Model
from .processor_pi0 import Pi0Processor

__all__ = [
    "Pi0Config",
    "Pi0Model",
    "Pi0Processor",
]

AutoConfig.register("pi0", Pi0Config)
AutoModel.register(Pi0Config, Pi0Model)
AutoProcessor.register(Pi0Config, Pi0Processor)
