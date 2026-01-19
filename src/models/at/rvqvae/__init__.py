from transformers import AutoConfig, AutoModel, AutoProcessor
from .configuration_rvqvae import RvqvaeConfig
from .modeling_rvqvae import RvqvaeModel
from .processor_rvqvae import RvqvaeProcessor

AutoConfig.register("rvqvae", RvqvaeConfig)
AutoModel.register(RvqvaeConfig, RvqvaeModel)
AutoProcessor.register(RvqvaeConfig, RvqvaeProcessor)