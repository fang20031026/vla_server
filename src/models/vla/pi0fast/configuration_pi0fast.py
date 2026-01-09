from typing import List, Optional

from transformers import PretrainedConfig


class GemmaConfig(PretrainedConfig):
    """Configuration for Pi0Fast PaliGemma."""

    model_type = "pi0fast_paligemma"

    def __init__(
        self,
        width: int = 2048,
        depth: int = 18,
        mlp_dim: int = 16_384,
        num_heads: int = 8,
        num_kv_heads: int = 1,
        head_dim: int = 256,
        attn_implementation: str = "eager",
        **kwargs,
    ):
        self.width = width
        self.depth = depth
        self.mlp_dim = mlp_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.attn_implementation = attn_implementation
        super().__init__(**kwargs)


class Pi0FastConfig(PretrainedConfig):
    """Configuration for Pi0Fast model."""

    model_type = "pi0fast"
    sub_configs = {"paligemma_config": GemmaConfig}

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
        chunk_size: int = 32,
        max_action_dim: int = 32,
        remove_image_padding: Optional[List[int]] = [48, 208],
        freeze_vision_encoder: bool = False,
        **kwargs,
    ):
        self.paligemma_config = self.sub_configs["paligemma_config"](**paligemma_config)
        self.chunk_size = chunk_size
        self.max_action_dim = max_action_dim
        self.remove_image_padding = remove_image_padding
        self.freeze_vision_encoder = freeze_vision_encoder
        super().__init__(**kwargs)
