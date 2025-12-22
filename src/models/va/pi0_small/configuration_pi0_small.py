from transformers import PretrainedConfig

class Pi0SmallConfig(PretrainedConfig):
    """Configuration for Pi0 Small model."""
    
    model_type = "pi0_small"
    
    def __init__(
        self,
        chunk_size: int = 32,
        max_state_dim: int = 32,
        max_action_dim: int = 32,
        state_split_dims: tuple = (9, 9, 1, 9, 1, 2),
        state_split: bool = False,
        variant: str = "small",
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        num_image_inputs: int = 3,
        denoise_num_steps: int = 10,
        vit_model_name: str = "facebook/dinov2-small",
        vit_use_pretrained: bool = True,
        vit_spatial_downsample: bool = False,
        vit_downsample_factor: int = 2,
        dtype: str = "bfloat16",
        **kwargs):
        self.chunk_size = chunk_size
        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.state_split_dims = state_split_dims
        self.state_split = state_split
        self.variant = variant
        self.drop_rate = drop_rate
        self.attn_drop_rate = attn_drop_rate
        self.num_image_inputs = num_image_inputs
        self.denoise_num_steps = denoise_num_steps
        self.vit_model_name = vit_model_name
        self.vit_use_pretrained = vit_use_pretrained
        self.vit_spatial_downsample = vit_spatial_downsample
        self.vit_downsample_factor = vit_downsample_factor
        self.dtype = dtype
        super().__init__(**kwargs)