from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_pi05_qfae import Pi05QfaeConfig
from .modeling_pi05_qfae import Pi05QfaeModel
from .processor_pi05_qfae import Pi05QfaeProcessor

AutoConfig.register("pi05_qfae", Pi05QfaeConfig)
AutoModel.register(Pi05QfaeConfig, Pi05QfaeModel)
AutoProcessor.register(Pi05QfaeConfig, Pi05QfaeProcessor)

__all__ = ["Pi05QfaeConfig", "Pi05QfaeModel", "Pi05QfaeProcessor"]
