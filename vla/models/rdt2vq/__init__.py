from transformers import AutoConfig, AutoModel, AutoProcessor
from .configuration_rdt2_vq import RDT2VQConfig
from .modeling_rdt2_vq import RDT2VQModel
from .processor_rdt2_vq import RDT2VQProcessor, RDT2VQProcessorConfig


AutoConfig.register("rdt2vq", RDT2VQConfig)
AutoConfig.register("rdt2vq_processor", RDT2VQProcessorConfig)

AutoModel.register(RDT2VQConfig, RDT2VQModel)
AutoProcessor.register(RDT2VQProcessorConfig, RDT2VQProcessor)
