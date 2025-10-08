from transformers import AutoConfig, AutoModel, AutoProcessor
from .configuration_rdt2 import RDT2Config
from .modeling_rdt2 import RDT2Model
from .processor_rdt2_vq import RDT2VQProcessor, RDT2VQProcessorConfig
from .processor_rdt2_fm import RDT2FMProcessor, RDT2FMProcessorConfig

AutoConfig.register("rdt2", RDT2Config)
AutoConfig.register("rdt2vq_processor", RDT2VQProcessorConfig)
AutoConfig.register("rdt2fm_processor", RDT2FMProcessorConfig)
AutoModel.register(RDT2Config, RDT2Model)
AutoProcessor.register(RDT2VQProcessorConfig, RDT2VQProcessor)
AutoProcessor.register(RDT2FMProcessorConfig, RDT2FMProcessor)