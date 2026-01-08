from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_pi05star import Pi05StarConfig
from .modeling_pi05star import Pi05StarModel
from .processor_pi05star import Pi05StarProcessor

AutoConfig.register("pi05star", Pi05StarConfig)
AutoModel.register(Pi05StarConfig, Pi05StarModel)
AutoProcessor.register(Pi05StarConfig, Pi05StarProcessor)
