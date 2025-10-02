from transformers import PreTrainedModel

from .configuration_rynnec_with_expert import RynnecWithExpertConfig

class RynnecWithExpertModel(PreTrainedModel):
    config_class = RynnecWithExpertConfig

    def __init__(self, config: RynnecWithExpertConfig):
        super().__init__(config=config)

