from .configuration_wall_x import WallXConfig
from .modeling_wall_x import WallXModel

from transformers import AutoConfig, AutoModel

AutoConfig.register("wall_x", WallXConfig)
AutoModel.register(WallXConfig, WallXModel)