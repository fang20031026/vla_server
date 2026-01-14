from transformers import PretrainedConfig, Qwen3VLConfig


class Qwen3AdvConfig(PretrainedConfig):
    """Configuration for Qwen3 Advantage model."""

    model_type = "qwen3adv"
    sub_configs = {"vl_config": Qwen3VLConfig}

    def __init__(
        self,
        vl_config: dict = {
            "vision_config": {
                "deepstack_visual_indexes": [
                    5,
                    11,
                    17
                ],
                "depth": 24,
                "hidden_act": "gelu_pytorch_tanh",
                "hidden_size": 1024,
                "in_channels": 3,
                "initializer_range": 0.02,
                "intermediate_size": 4096,
                "model_type": "qwen3_vl",
                "num_heads": 16,
                "num_position_embeddings": 2304,
                "out_hidden_size": 2048,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
            },
            "text_config": {
                "attention_bias": False,
                "attention_dropout": 0.0,
                "bos_token_id": 151643,
                "dtype": "bfloat16",
                "eos_token_id": 151645,
                "head_dim": 128,
                "hidden_act": "silu",
                "hidden_size": 2048,
                "initializer_range": 0.02,
                "intermediate_size": 6144,
                "max_position_embeddings": 262144,
                "model_type": "qwen3_vl_text",
                "num_attention_heads": 16,
                "num_hidden_layers": 28,
                "num_key_value_heads": 8,
                "rms_norm_eps": 1e-06,
                "rope_scaling": {
                "mrope_interleaved": True,
                "mrope_section": [
                    24,
                    20,
                    20
                ],
                "rope_type": "default"
                },
                "rope_theta": 5000000,
                "tie_word_embeddings": True,
                "use_cache": True,
                "vocab_size": 151936
            },
        },
        freeze_vision_tower: bool = False,
        **kwargs,
    ):
        self.vl_config = self.sub_configs["vl_config"](**vl_config)
        self.freeze_vision_tower = freeze_vision_tower
        super().__init__(**kwargs)
