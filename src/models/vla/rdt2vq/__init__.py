from transformers import AutoConfig, AutoModel
from .configuration_rdt2_vq import RDT2VQConfig
from .modeling_rdt2_vq import RDT2VQModel
from .processor_rdt2_vq import RDT2VQProcessor

AutoConfig.register("rdt2vq", RDT2VQConfig)
AutoModel.register(RDT2VQConfig, RDT2VQModel)
