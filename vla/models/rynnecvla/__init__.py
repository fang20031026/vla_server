from transformers import AutoConfig, AutoModel
from .configuration_rynnec_with_expert import RynnecWithExpertConfig

AutoConfig.register("rynnec_with_expert", RynnecWithExpertConfig)