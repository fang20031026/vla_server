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
        max_action_dim: int = 10,
        ):
        self.model_size = model_size
        self.max_action_dim = max_action_dim
        super().__init__()