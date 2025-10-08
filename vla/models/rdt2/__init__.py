from transformers import AutoConfig, AutoModel, AutoProcessor
from .configuration_rdt2 import RDT2Config
from .modeling_rdt2 import RDT2Model
from .processor_rdt2 import RDT2Processor, RDT2ProcessorConfig

AutoConfig.register("rdt2", RDT2Config)
AutoConfig.register("rdt2_processor", RDT2ProcessorConfig)
AutoModel.register(RDT2Config, RDT2Model)
AutoProcessor.register(RDT2ProcessorConfig, RDT2Processor)