from typing import Optional, List
from transformers import PretrainedConfig, Qwen2_5_VLConfig


class RDT2FMConfig(PretrainedConfig):
    """Configuration for RDT2 policy."""

    model_type = "rdt2fm"
    sub_configs = {"qwen2_5_vl_config": Qwen2_5_VLConfig}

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
            self.qwen2_5_vl_config = self.sub_configs["qwen2_5_vl_config"].from_pretrained("robotics-diffusion-transformer/RDT2-VQ")
        else:
            self.qwen2_5_vl_config = self.sub_configs["qwen2_5_vl_config"](**qwen2_5_vl_config)
        super().__init__(**kwargs)