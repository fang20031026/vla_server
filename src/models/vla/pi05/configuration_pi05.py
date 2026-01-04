from transformers import PretrainedConfig

class GemmaConfig(PretrainedConfig):
    """Configuration for Pi05 PaliGemma and action expert."""
    
    model_type = "pi05_paligemma"
    
    def __init__(
        self,
        width: int = 2048,
        depth: int = 18,
        mlp_dim: int = 16_384,
        num_heads: int = 8,
        num_kv_heads: int = 1,
        head_dim: int = 256,
        attn_implementation: str = "eager",
        **kwargs):
        self.width = width
        self.depth = depth
        self.mlp_dim = mlp_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.attn_implementation = attn_implementation
        super().__init__(**kwargs)


class Pi05Config(PretrainedConfig):
    """Configuration for Pi05 model."""
    
    model_type = "pi05"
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
            "attn_implementation": "eager",
        },
        chunk_size: int = 32,
        max_action_dim: int = 32,
        denoise_num_steps: int = 10,
        dtype: str = "bfloat16",
        remove_image_padding: bool = True,
        knowledge_insulating: bool = False,
        ar_loss_weight: float = 1.0,
        cfg_use: bool = False,
        cfg_beta: float = 1.5,
        **kwargs):

        self.paligemma_config = self.sub_configs["paligemma_config"](**paligemma_config)
        self.action_expert_config = self.sub_configs["action_expert_config"](**action_expert_config)
        self.chunk_size = chunk_size
        self.max_action_dim = max_action_dim
        self.denoise_num_steps = denoise_num_steps
        self.dtype = dtype
        self.remove_image_padding = remove_image_padding
        self.knowledge_insulating = knowledge_insulating
        self.ar_loss_weight = ar_loss_weight
        self.cfg_use = cfg_use
        self.cfg_beta = cfg_beta
        super().__init__(**kwargs)
