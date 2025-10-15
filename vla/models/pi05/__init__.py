from transformers import AutoConfig, AutoModel, AutoProcessor
from .configuration_pi05 import Pi05Config
from .modeling_pi05 import Pi05Model
# from .processor_pi05 import Pi05Processor, Pi05ProcessorConfig

AutoConfig.register("pi05", Pi05Config)
# AutoConfig.register("pi05_processor", Pi05ProcessorConfig)
AutoModel.register(Pi05Config, Pi05Model)
# AutoProcessor.register(Pi05ProcessorConfig, Pi05Processor)