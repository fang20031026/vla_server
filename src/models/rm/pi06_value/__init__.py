from transformers import AutoConfig, AutoModel, AutoProcessor
from .configuration_pi06_value import Pi06ValueConfig
from .modeling_pi06_value import Pi06ValueModel
from .processor_pi06_value import Pi06ValueProcessor

AutoConfig.register("pi06value", Pi06ValueConfig)
AutoModel.register(Pi06ValueConfig, Pi06ValueModel)
AutoProcessor.register(Pi06ValueConfig, Pi06ValueProcessor)