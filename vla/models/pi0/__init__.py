from transformers import AutoConfig, AutoModel, AutoProcessor
from .configuration_pi0 import Pi0Config
from .modeling_pi0 import Pi0Model
# from .processor_pi0 import Pi0Processor, Pi0ProcessorConfig

AutoConfig.register("pi0", Pi0Config)
# AutoConfig.register("pi0_processor", Pi0ProcessorConfig)
AutoModel.register(Pi0Config, Pi0Model)
# AutoProcessor.register(Pi0ProcessorConfig, Pi0Processor)