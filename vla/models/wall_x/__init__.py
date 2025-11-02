from transformers import AutoConfig, AutoModel, AutoProcessor
from .configuration_wall_x import WallXConfig
from .modeling_wall_x import WallXModel
from .processor_wall_x import WallXProcessor

AutoConfig.register("wall_x", WallXConfig)
AutoModel.register(WallXConfig, WallXModel)
AutoProcessor.register(WallXConfig, WallXProcessor)