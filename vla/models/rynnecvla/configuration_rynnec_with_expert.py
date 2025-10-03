from typing import Optional, Dict, Any
from transformers import PretrainedConfig

class RynnecWithExpertConfig(PretrainedConfig):
    """
    Configuration for RynnecWithExpertModel.
    """
    model_type = "rynnec_with_expert"
    
    def __init__(
        self,
        model_size: str = "2B",
        max_action_dim: int = 32,
        max_state_dim: int = 32,
        chunk_size: int = 32,
        project_width: int = 768,
        freeze_vision_encoder: bool = True,
        train_expert_only: bool = True,
        attention_implementation: str = "eager",
        precision: str = "bfloat16",
        ):
        self.model_size = model_size
        self.max_action_dim = max_action_dim
        self.max_state_dim = max_state_dim
        self.chunk_size = chunk_size
        self.proj_width = project_width
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.attention_implementation = attention_implementation
        self.precision = precision 
        super().__init__()