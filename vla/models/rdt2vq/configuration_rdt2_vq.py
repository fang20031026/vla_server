from typing import Optional
from transformers import PretrainedConfig, Qwen2_5_VLConfig

class RDT2VQConfig(PretrainedConfig):
    """Configuration for RDT2VQ policy."""
    model_type = "rdt2vq"
    sub_configs = {"qwen2_5_vl_config": Qwen2_5_VLConfig}

    def __init__(
        self,
        n_obs_steps: int = 1,
        chunk_size: int = 24,
        max_state_dim: int = 20,
        max_action_dim: int = 20,
        normalizer_path: str = "",
        quad_end_token_id: int = 151651,
        action_token_id: int = 151665,
        tokenizer_vocab_size: int = 151643,
        qwen2_5_vl_config: Optional[dict] = None,
        **kwargs,
    ):
        self.n_obs_steps = n_obs_steps
        self.chunk_size = chunk_size
        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.normalizer_path = normalizer_path
        self.action_token_id = action_token_id
        self.quad_end_token_id = quad_end_token_id
        self.tokenizer_vocab_size = tokenizer_vocab_size
        if qwen2_5_vl_config is None:
            self.qwen2_5_vl_config = self.sub_configs["qwen2_5_vl_config"].from_pretrained("robotics-diffusion-transformer/RDT2-VQ")
        else:
            self.qwen2_5_vl_config = self.sub_configs["qwen2_5_vl_config"](**qwen2_5_vl_config)
        super().__init__(**kwargs)