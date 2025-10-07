from typing import Optional, Dict, Any
from transformers import PretrainedConfig
from third_parts.qwen2.modeling_qwen2 import Qwen2FlexConfig
from third_parts.rynnec.model.rynnec_qwen2 import RynnecQwen2Config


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
        **kwargs,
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

        if model_size == "2B":
            self.mm_projector_config = {
                "mm_hidden_size": 1152,
                "mm_output_size": 1536,
                "mm_projector_type": "mlp2x_gelu",
            }
            self.rynnec_config = RynnecQwen2Config(
                model_type="rynnec_qwen2",
                architectures=["Videollama3Qwen2ForCausalLM"],
                bos_token_id=151643,
                eos_token_id=151645,
                vocab_size=151672,
                hidden_act="silu",
                hidden_size=1536,
                intermediate_size=8960,
                num_hidden_layers=28,
                num_attention_heads=12,
                num_key_value_heads=2,
                attention_dropout=0.0,
                initializer_range=0.02,
                rms_norm_eps=1e-6,
                max_position_embeddings=32768,
                rope_theta=1_000_000.0,
                torch_dtype="bfloat16",
                image_token_index=151665,
                use_cache=True,
                use_token_compression=True,
                _attn_implementation=self.attention_implementation,
                vision_encoder_config={
                    "model_type": "videollama3_vision_encoder",
                    "hidden_size": 1152,
                    "intermediate_size": 4304,
                    "num_hidden_layers": 27,
                    "num_attention_heads": 16,
                    "patch_size": 14,
                },
            )

            self.rynnec_expert_config = Qwen2FlexConfig(
                model_type="qwen2_flex",
                bos_token_id=151643,
                eos_token_id=151645,
                vocab_size=151672,
                hidden_act="silu",
                hidden_size=768,
                head_dim=128,
                intermediate_size=4480,
                num_hidden_layers=28,
                num_attention_heads=12,
                num_key_value_heads=2,
                attention_dropout=0.0,
                initializer_range=0.02,
                rms_norm_eps=1e-6,
                max_position_embeddings=32768,
                rope_theta=1_000_000.0,
                torch_dtype="bfloat16",
                image_token_index=151665,
                use_cache=True,
                use_token_compression=True,
                _attn_implementation=self.attention_implementation,
            )
        elif model_size == "7B":
            self.mm_projector_config = {
                "mm_hidden_size": 1152,
                "mm_output_size": 3584,
                "mm_projector_type": "mlp2x_gelu",
            }
            self.rynnec_config = RynnecQwen2Config(
                model_type="rynnec_qwen2",
                architectures=["Videollama3Qwen2ForCausalLM"],
                bos_token_id=151643,
                eos_token_id=151645,
                vocab_size=151672,
                hidden_act="silu",
                hidden_size=3584,
                intermediate_size=18944,
                num_hidden_layers=28,
                num_attention_heads=28,
                num_key_value_heads=4,
                attention_dropout=0.0,
                initializer_range=0.02,
                rms_norm_eps=1e-6,
                max_position_embeddings=32768,
                rope_theta=1_000_000.0,
                torch_dtype="bfloat16",
                image_token_index=151665,
                use_cache=True,
                use_token_compression=True,
                _attn_implementation=self.attention_implementation,
                vision_encoder_config={
                    "model_type": "videollama3_vision_encoder",
                    "hidden_size": 1152,
                    "intermediate_size": 4304,
                    "num_hidden_layers": 27,
                    "num_attention_heads": 16,
                    "patch_size": 14,
                },
            )
            self.rynnec_expert_config = Qwen2FlexConfig(
                model_type="qwen2_flex",
                bos_token_id=151643,
                eos_token_id=151645,
                vocab_size=151672,
                hidden_act="silu",
                hidden_size=896,
                head_dim=128,
                intermediate_size=4480,
                num_hidden_layers=28,
                num_attention_heads=28,
                num_key_value_heads=4,
                attention_dropout=0.0,
                initializer_range=0.02,
                rms_norm_eps=1e-6,
                max_position_embeddings=32768,
                rope_theta=1_000_000.0,
                torch_dtype="bfloat16",
                image_token_index=151665,
                use_cache=True,
                use_token_compression=True,
                _attn_implementation=self.attention_implementation,
            )
        else:
            raise ValueError(f"Invalid model size: {model_size}, expected 2B or 7B")

        super().__init__(**kwargs)