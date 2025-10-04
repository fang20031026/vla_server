from transformers import AutoConfig, AutoModel
from .configuration_rdt2 import RDT2Config
from .modeling_rdt2 import RDT2Model

AutoConfig.register("rdt2", RDT2Config)
AutoModel.register(RDT2Config, RDT2Model)