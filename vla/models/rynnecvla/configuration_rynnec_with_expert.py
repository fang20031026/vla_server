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
        ):
        self.model_size = model_size
        super().__init__()