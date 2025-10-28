from transformers import AutoConfig, AutoModel, AutoProcessor
from .configuration_vla_adapter import VlaAdapterConfig
from .modeling_vla_adapter import VlaAdapterModel
from .processor_vla_adapter import VlaAdapterProcessor

AutoConfig.register("vla_adapter", VlaAdapterConfig)
AutoModel.register(VlaAdapterConfig, VlaAdapterModel)
AutoProcessor.register(VlaAdapterConfig, VlaAdapterProcessor)