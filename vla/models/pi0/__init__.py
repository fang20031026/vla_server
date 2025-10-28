from transformers import AutoConfig, AutoModel, AutoProcessor
from .configuration_pi0 import Pi0Config
from .modeling_pi0 import Pi0Model
from .processor_pi0 import Pi0Processor

AutoConfig.register("pi0", Pi0Config)
AutoModel.register(Pi0Config, Pi0Model)
AutoProcessor.register(Pi0Config, Pi0Processor)