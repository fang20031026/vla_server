from transformers import PretrainedConfig

class DualSystemConfig(PretrainedConfig):
    model_type = "dual_system"
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
