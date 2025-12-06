from transformers import AutoConfig, AutoModel
from .configuration_rdt2_fm import RDT2FMConfig
from .modeling_rdt2_fm import RDT2FMModel
from .processor_rdt2_fm import RDT2FMProcessor

AutoConfig.register("rdt2fm", RDT2FMConfig)
AutoModel.register(RDT2FMConfig, RDT2FMModel)