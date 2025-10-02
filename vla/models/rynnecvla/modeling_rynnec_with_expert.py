from transformers import PreTrainedModel


class RynnecWithExpertModel(PreTrainedModel):
    config_class = RynnecWithExpertConfig

    def __init__(self, config: RynnecWithExpertConfig):
        super().__init__(config=config)

        