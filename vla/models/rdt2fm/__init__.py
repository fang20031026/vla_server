from transformers import AutoConfig, AutoModel, AutoProcessor
from .configuration_rdt2_fm import RDT2FMConfig
from .modeling_rdt2_fm import RDT2FMModel
from .processor_rdt2_fm import RDT2FMProcessor, RDT2FMProcessorConfig

AutoConfig.register("rdt2fm", RDT2FMConfig)
AutoConfig.register("rdt2fm_processor", RDT2FMProcessorConfig)
AutoModel.register(RDT2FMConfig, RDT2FMModel)
AutoProcessor.register(RDT2FMProcessorConfig, RDT2FMProcessor)