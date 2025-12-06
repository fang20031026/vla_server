from transformers import (
    PretrainedConfig,
    Gemma3Config,
)

class Pi06ValueConfig(PretrainedConfig):
    """Configuration for Pi06 Value Function model."""

    model_type = "pi06value"
    sub_configs = {"vl_config": Gemma3Config}
    # sub_configs = {"vision_config": SiglipVisionConfig, "gemma_config": GemmaConfig}

    def __init__(
        self,
        vl_config: dict = {
            "vision_config": {
                "hidden_size": 1152,
                "image_size": 224,
                "intermediate_size": 4304,
                "projection_dim": 2048,
                "num_attention_heads": 16,
                "num_hidden_layers": 27,
                "patch_size": 14,
                "vision_use_head": False,
                "projector_hidden_act": "gelu_fast",
                "vocab_size": 257152,
            },
            "text_config": {
                "head_dim": 256,
                "hidden_size": 640,
                "intermediate_size": 2048,
                "max_position_embeddings": 32768,
                "num_attention_heads": 4,
                "num_hidden_layers": 18,
                "num_key_value_heads": 1,
                "sliding_window": 512,
                "vocab_size": 262144,
            }
        },
        num_value_bins: int = 202,
        freeze_vision_tower: bool = False,
        **kwargs):
        self.vl_config = self.sub_configs["vl_config"](**vl_config)
        self.num_value_bins = num_value_bins
        self.freeze_vision_tower = freeze_vision_tower
        super().__init__(**kwargs)