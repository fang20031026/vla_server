from typing import Optional, List
from transformers import PretrainedConfig, Qwen2_5_VLConfig


class RDT2FMConfig(PretrainedConfig):
    """Configuration for RDT2 policy."""

    model_type = "rdt2fm"

    def __init__(
        self,
        n_obs_steps: int = 1,
        chunk_size: int = 24,
        max_state_dim: int = 20,
        max_action_dim: int = 20,
        selected_layers: Optional[List[int]] = None,
        normalizer_path: str = "",
        qwen2_5_vl_config: Optional[dict] = None,
        **kwargs,
    ):
        self.n_obs_steps = n_obs_steps
        self.chunk_size = chunk_size
        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        # selected_layers
        self.selected_layers = selected_layers if selected_layers is not None else list(range(14))
        # Normalizer path
        self.normalizer_path = normalizer_path
        if qwen2_5_vl_config is None:
            self.qwen2_5_vlconfig = self.sub_configs["qwen2_5_vlconfig"].from_pretrained("robotics-diffusion-transformer/RDT2-FM")
        else:
            self.qwen2_5_vlconfig = self.sub_configs["qwen2_5_vlconfig"](**qwen2_5_vl_config)
        self.qwen2_5_vlconfig = Qwen2_5_VLConfig(
            architectures=["Qwen2_5_VLForConditionalGeneration"],
            hidden_act="silu",
            hidden_size=3584,
            intermediate_size=18944,
            num_attention_heads=28,
            num_key_value_heads=4,
            num_hidden_layers=28,
            max_position_embeddings=128000,
            max_window_layers=28,
            bos_token_id=151643,
            eos_token_id=151645,
            image_token_id=151655,
            video_token_id=151656,
            vision_token_id=151654,
            vision_start_token_id=151652,
            vision_end_token_id=151653,
            vocab_size=152064,
            rope_theta=1_000_000.0,
            rope_scaling={"mrope_section":[16,24,24], "rope_type":"default", "type":"default"},
            rms_norm_eps=1e-6,
            attention_dropout=0.0,
            initializer_range=0.02,
            sliding_window=32768,
            use_cache=False,
            use_sliding_window=False,
            torch_dtype="bfloat16",
            vision_config={
                "depth": 32,
                "fullatt_block_indexes": [7, 15, 23, 31],
                "hidden_act": "silu",
                "hidden_size": 1280,
                "in_channels": 3,
                "in_chans": 3,
                "intermediate_size": 3420,
                "model_type": "qwen2_5_vl",
                "num_heads": 16,
                "out_hidden_size": 3584,
                "patch_size": 14,
                "spatial_merge_size": 2,
                "spatial_patch_size": 14,
                "temporal_patch_size": 2,
                "tokens_per_second": 2,
                "torch_dtype": "bfloat16",
                "window_size": 112
            }
        )
        self.qwen2_5_vlconfig.attn_implementation = "flash_attention_2"
        self.qwen2_5_vlconfig._attn_implementation_autoset = False
        super().__init__(**kwargs)