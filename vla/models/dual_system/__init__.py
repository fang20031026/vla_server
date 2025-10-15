from transformers import AutoConfig, AutoModel, AutoProcessor
from .configuration_dual_system import DualSystemConfig
from .modeling_dual_system import DualSystemModel
# from .processor_pi0 import Pi0Processor, Pi0ProcessorConfig

AutoConfig.register("dual_system", DualSystemConfig)
# AutoConfig.register("pi0_processor", Pi0ProcessorConfig)
AutoModel.register(DualSystemConfig, DualSystemModel)
# AutoProcessor.register(Pi0ProcessorConfig, Pi0Processor)