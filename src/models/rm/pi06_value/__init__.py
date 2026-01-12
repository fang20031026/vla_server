"""Pi06Value Model

Value estimation model based on Pi0 architecture for reward modeling.

Auto-registers with HuggingFace transformers when imported.
"""

from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_pi06_value import Pi06ValueConfig
from .modeling_pi06_value import Pi06ValueModel
from .processor_pi06_value import Pi06ValueProcessor

__all__ = [
    "Pi06ValueConfig",
    "Pi06ValueModel",
    "Pi06ValueProcessor",
]

AutoConfig.register("pi06value", Pi06ValueConfig)
AutoModel.register(Pi06ValueConfig, Pi06ValueModel)
AutoProcessor.register(Pi06ValueConfig, Pi06ValueProcessor)
