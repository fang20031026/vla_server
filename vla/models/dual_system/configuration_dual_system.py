from transformers import PretrainedConfig

class GemmaConfig(PretrainedConfig):
    """Configuration for Dual System PaliGemma and action expert."""
    
    model_type = "dual_system_paligemma"
    
    def __init__(
        self,
        width: int = 2048,
        depth: int = 18,
        mlp_dim: int = 16_384,
        num_heads: int = 8,
        num_kv_heads: int = 1,
        head_dim: int = 256,
        attn_implementation: str = "flash_attention_2",
        **kwargs):
        self.width = width
        self.depth = depth
        self.mlp_dim = mlp_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.attn_implementation = attn_implementation
        super().__init__(**kwargs)

class DualSystemConfig(PretrainedConfig):

    model_type = "dual_system"
    sub_configs = {"paligemma_config": GemmaConfig, "action_expert_config": GemmaConfig}

    def __init__(
        self,
        paligemma_config: dict = {
            "width": 2048,
            "depth": 18,
            "mlp_dim": 16_384,
            "num_heads": 8,
            "num_kv_heads": 1,
            "head_dim": 256,
            "attn_implementation": "eager",
        },
        action_expert_config: dict = {
            "width": 1024,
            "depth": 18,
            "mlp_dim": 4096,
            "num_heads": 8,
            "num_kv_heads": 1,
            "head_dim": 256,
        },
        chunk_size: int = 32,
        chunk_size_fast: int = 32,
        max_state_dim: int = 32,
        max_action_dim: int = 32,
        delta_step: tuple[int, int] = (0, 35),
        use_delta_state: bool = False,
        custom_fast_img_encoder: bool = False,
        use_adarms: list[bool] = [False, False],
        dtype: str = "bfloat16",
        **kwargs):

        self.paligemma_config = self.sub_configs["paligemma_config"](**paligemma_config)
        self.action_expert_config = self.sub_configs["action_expert_config"](**action_expert_config)
        self.chunk_size = chunk_size
        self.chunk_size_fast = chunk_size_fast
        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.delta_step = delta_step
        self.use_delta_state = use_delta_state
        self.custom_fast_img_encoder = custom_fast_img_encoder
        self.use_adarms = use_adarms
        self.dtype = dtype
        super().__init__(**kwargs)
