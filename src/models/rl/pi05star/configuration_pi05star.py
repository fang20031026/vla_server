from typing import List, Optional

from transformers import PretrainedConfig


class GemmaConfig(PretrainedConfig):
    """Configuration for Pi05Star PaliGemma and action expert."""

    model_type = "pi05star_paligemma"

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


class Pi05StarConfig(PretrainedConfig):
    """Configuration for Pi05Star model."""

    model_type = "pi05star"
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
        remove_image_padding: Optional[List[int]] = [48, 208],
        ar_loss_weight: float = 1.0,
        fm_loss_weight: float = 1.0,
        knowledge_insulating: bool = False,
        freeze_vision_encoder: bool = False,
        train_expert_only: bool = False,
        training_time_rtc: bool = False,
        rtc_max_delay: int = 5,
        **kwargs):

        self.paligemma_config = self.sub_configs["paligemma_config"](**paligemma_config)
        self.action_expert_config = self.sub_configs["action_expert_config"](**action_expert_config)
        self.chunk_size = chunk_size
        self.max_action_dim = max_action_dim
        self.remove_image_padding = remove_image_padding
        self.ar_loss_weight = ar_loss_weight
        self.fm_loss_weight = fm_loss_weight
        self.knowledge_insulating = knowledge_insulating
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.training_time_rtc = training_time_rtc
        self.rtc_max_delay = rtc_max_delay
        super().__init__(**kwargs)
