from dataclasses import dataclass, field
from typing import Optional, Literal, List

from transformers import PretrainedConfig

class RDT2Config(PretrainedConfig):
    """Configuration for RDT2 policy."""

    model_type = "rdt2"

    def __init__(
        self,
        use_fm_expert: bool = False,
        n_obs_steps: int = 1,
        chunk_size: int = 24,
        max_state_dim: int = 20,
        max_action_dim: int = 20,
        selected_layers: Optional[List[int]] = None,
        normalizer_path: str = ""
    ):
        self.use_fm_expert = use_fm_expert
        self.n_obs_steps = n_obs_steps
        self.chunk_size = chunk_size
        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        # selected_layers
        self.selected_layers = selected_layers if selected_layers is not None else list(range(14))
        # Normalizer path
        self.normalizer_path = normalizer_path
    
        super().__init__()