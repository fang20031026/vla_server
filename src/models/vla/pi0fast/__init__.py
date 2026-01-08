from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_pi0fast import Pi0FastConfig
from .modeling_pi0fast import Pi0FastModel
from .processor_pi0fast import Pi0FastProcessor

AutoConfig.register("pi0fast", Pi0FastConfig)
AutoModel.register(Pi0FastConfig, Pi0FastModel)
AutoProcessor.register(Pi0FastConfig, Pi0FastProcessor)
