from typing import List, Optional
from transformers import PretrainedConfig


class VlaAdapterConfig(PretrainedConfig):
    """Configuration for VLA Adapter model."""

    model_type = "vla_adapter"

    def __init__(
        self,
        use_fused_vision_backbone: bool = False,
        image_sizes: List[int] = [224, 224],
        timm_model_ids: List[str] = ["siglip_vit_b", "dino_vit_b"],
        timm_override_act_layers: List[Optional[str]] = [None, None],
        **kwargs):
        self.use_fused_vision_backbone = use_fused_vision_backbone
        self.image_sizes = image_sizes
        self.timm_model_ids = timm_model_ids
        self.timm_override_act_layers = timm_override_act_layers
        super().__init__(**kwargs)