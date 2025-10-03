import math
import re
import time
from typing import List, Optional, Literal

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from transformers import (
    PreTrainedModel,
    PretrainedConfig,
    Qwen2ForCausalLM,
)
from transformers.cache_utils import Cache
from peft import LoraConfig, TaskType, get_peft_model

from .configuration_rynnec_with_expert import RynnecWithExpertConfig
from vla.models.rynnecvla.vlaprocessor import RynnecVlaProcessor
from vla.utils.utils import get_safe_dtype
from transformers.models.qwen2 import modeling_qwen2
from third_parts.qwen2.modeling_qwen2 import Qwen2FlexConfig, Qwen2FlexForCausalLM
from third_parts.rynnec.model.rynnec_qwen2 import RynnecQwen2Config
from third_parts.rynnec.model.videollama3_encoder import (
    Videollama3VisionEncoderModel,
)

class MlpGeluProjector(nn.Module):
    def __init__(self, mm_hidden_size, hidden_size, projector_type):
        super().__init__()

        mlp_gelu_match = re.match(r"^mlp(\d+)x_gelu$", projector_type)
        mlp_depth = int(mlp_gelu_match.group(1))
        self.readout = self.build_mlp(mlp_depth, mm_hidden_size, hidden_size)

    # mlp projector
    def build_mlp(self, depth, hidden_size, output_hidden_size):
        modules = [nn.Linear(hidden_size, output_hidden_size)]
        for _ in range(1, depth):
            modules.append(nn.GELU())
            modules.append(nn.Linear(output_hidden_size, output_hidden_size))
        return nn.Sequential(*modules)

    def forward(self, x):
        x = self.readout(x)
        return x

    def cal_proj_size(self, input_size):
        if isinstance(input_size, int):
            input_size = (input_size, input_size)
        height = input_size[0]
        width  = input_size[1]
        return height * width

class RynnecWithExpertConfig_(PretrainedConfig):
    model_type = "RynnecWithExpertModel"
    sub_configs = {"rynnec_config": RynnecQwen2Config, "rynnec_expert_config": Qwen2FlexConfig}

    def __init__(
        self,
        freeze_vision_encoder: bool = True,
        train_expert_only: bool = True,
        attention_implementation: str = "eager",
        model_size: str = "2B",
        # vlm_lora_config: Optional[LoRAConfig] = None,
        # expert_lora_config: Optional[LoRAConfig] = None,
        **kwargs,
    ):
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.attention_implementation = attention_implementation
        # self.vlm_lora_config = vlm_lora_config
        # self.expert_lora_config = expert_lora_config
        self.model_size = model_size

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
        self.__post_init__()

    def __post_init__(self):
        if self.train_expert_only and not self.freeze_vision_encoder:
            raise ValueError(
                "You set `freeze_vision_encoder=False` and `train_expert_only=True` which are not compatible."
            )
        if self.attention_implementation not in ["eager", "sdpa"]:
            raise ValueError(
                f"Wrong value provided for `attention_implementation` ({self.attention_implementation}). Expected 'eager', or 'sdpa'."
            )

class RynnecWithExpertModel_(PreTrainedModel):
    config_class = RynnecWithExpertConfig_

    def __init__(self, config: RynnecWithExpertConfig_, precision: Literal["bfloat16", "float32"] = "bfloat16"):
        super().__init__(config=config)
        self.config = config

        # self.vision_encoder = Videollama3VisionEncoderModel.from_pretrained("DAMO-NLP-SG/VL3-SigLIP-NaViT", attn_implementation="flash_attention_2", torch_dtype=torch.bfloat16)
        self.vision_encoder = Videollama3VisionEncoderModel.from_pretrained("DAMO-NLP-SG/VL3-SigLIP-NaViT", attn_implementation="eager", torch_dtype=torch.bfloat16)
        self.mm_projector = MlpGeluProjector(
            self.config.mm_projector_config["mm_hidden_size"],
            self.config.mm_projector_config["mm_output_size"],
            self.config.mm_projector_config["mm_projector_type"],
        )

        self.rynnec = Qwen2ForCausalLM(config=config.rynnec_config)
        self.rynnec_expert = Qwen2FlexForCausalLM(config=config.rynnec_expert_config)

        # Remove unused embed_tokens
        self.rynnec_expert.model.embed_tokens = None

        self.to_bfloat16_for_selected_params(precision)
        self.set_requires_grad()

        # if self.config.vlm_lora_config is not None:
        #     self.rynnec = self.apply_lora(self.rynnec, self.config.vlm_lora_config)

        # if self.config.expert_lora_config is not None:
        #     self.rynnec_expert = self.apply_lora(self.rynnec_expert, self.config.expert_lora_config)

    def to_bfloat16_for_selected_params(self, precision: Literal["bfloat16", "float32"] = "bfloat16"):
        if precision == "bfloat16":
            self.to(dtype=torch.bfloat16)
        elif precision == "float32":
            self.to(dtype=torch.float32)
            return
        else:
            raise ValueError(f"Invalid precision: {precision}")

        params_to_keep_float32 = [
            "vision_encoder.embeddings.patch_embedding.weight",
            "vision_encoder.embeddings.patch_embedding.bias",
            "vision_encoder.encoder.rotary_pos_emb.weight",
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        ]

        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def set_requires_grad(self):
        if self.config.freeze_vision_encoder:
            self.vision_encoder.eval()
            for params in self.vision_encoder.parameters():
                params.requires_grad = False
            self.mm_projector.eval()
            for params in self.mm_projector.parameters():
                params.requires_grad = False

        if self.config.train_expert_only:
            self.rynnec.eval()
            for params in self.rynnec.parameters():
                params.requires_grad = False

    # def apply_lora(self, model, lora_config: LoRAConfig):
    #     if lora_config.target_modules is None:
    #         lora_config.target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

    #     peft_config = LoraConfig(
    #         r=lora_config.r,
    #         lora_alpha=lora_config.alpha,
    #         target_modules=lora_config.target_modules,
    #         lora_dropout=lora_config.dropout,
    #         bias=lora_config.bias,
    #         task_type=TaskType.CAUSAL_LM,
    #         inference_mode=lora_config.inference_mode,
    #     )

    #     return get_peft_model(model, peft_config)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.freeze_vision_encoder:
            self.vision_encoder.eval()
        if self.config.train_expert_only:
            self.rynnec.eval()

    def embed_image(self, images_inputs: dict[str, torch.Tensor]):
        """
        """
        B = images_inputs["grid_sizes"].shape[0]
        mm_tokens, _ = self.vision_encoder(
            pixel_values=images_inputs["pixel_values"],
            grid_sizes=images_inputs["grid_sizes"],
            merge_sizes=images_inputs["merge_sizes"],
        )

        mm_tokens = self.mm_projector(mm_tokens)  # [sum_i L_i, C]
        C = mm_tokens.shape[-1]
        mm_tokens = mm_tokens.reshape(B, -1, C)
        return mm_tokens

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.rynnec.model.embed_tokens(tokens).clone()

    def forward(
        self,
        attention_mask: torch.Tensor = None,
        position_ids: torch.LongTensor = None,
        past_key_values: list[torch.FloatTensor] | Cache | None = None,
        inputs_embeds: List[torch.FloatTensor] = None,
        use_cache: bool = None
    ):
        if inputs_embeds[1] is None:
            prefix_output = self.rynnec.model.forward(
                inputs_embeds=inputs_embeds[0],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache
            )
            prefix_past_key_values = prefix_output.past_key_values
            prefix_output = prefix_output.last_hidden_state
            suffix_output = None
        elif inputs_embeds[0] is None:
            suffix_output = self.rynnec_expert.model.forward(
                inputs_embeds=inputs_embeds[1],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            suffix_output = suffix_output.last_hidden_state
            prefix_output = None
            prefix_past_key_values = None
        else:
            models = [self.rynnec.model, self.rynnec_expert.model]
            num_layers = self.rynnec.config.num_hidden_layers
            num_att_heads = self.config.rynnec_config.num_attention_heads
            num_key_value_heads = self.config.rynnec_config.num_key_value_heads
            num_key_value_groups = num_att_heads // num_key_value_heads

            for layer_idx in range(num_layers):
                query_states = []
                key_states = []
                value_states = []
                for i, hidden_states in enumerate(inputs_embeds):
                    layer = models[i].layers[layer_idx]
                    hidden_states = layer.input_layernorm(hidden_states)

                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
                    query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    value_state = layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                    query_states.append(query_state)
                    key_states.append(key_state)
                    value_states.append(value_state)
                
                # Concatenate and process attention
                query_states = torch.cat(query_states, dim=2)
                key_states = torch.cat(key_states, dim=2)
                value_states = torch.cat(value_states, dim=2)
    
                cos, sin = self.rynnec.model.rotary_emb(value_states, position_ids)
                query_states, key_states = modeling_qwen2.apply_rotary_pos_emb(query_states, key_states, cos, sin)

                key_states = modeling_qwen2.repeat_kv(key_states, num_key_value_groups)
                value_states = modeling_qwen2.repeat_kv(value_states, num_key_value_groups)

                causal_mask = attention_mask

                # SDPA with memory-efficient backend is currently (torch==2.1.2) bugged with non-contiguous inputs with custom attn_mask,
                # Reference: https://github.com/pytorch/pytorch/issues/112577.
                if query_states.device.type == "cuda" and attention_mask is not None:
                    query_states = query_states.contiguous()
                    key_states = key_states.contiguous()
                    value_states = value_states.contiguous()
                
                batch_size = query_states.shape[0]

                attn_output = torch.nn.functional.scaled_dot_product_attention(
                    query_states,
                    key_states,
                    value_states,
                    attn_mask=causal_mask,
                    dropout_p=self.config.rynnec_config.attention_dropout if self.training else 0.0,
                    is_causal=False,
                )

                 # Get head_dim from the current layer, not from the model
                attn_output = attn_output.transpose(1, 2).contiguous()
                attn_output = attn_output.view(batch_size, -1, self.config.rynnec_config.hidden_size)

                # Process layer outputs
                outputs_embeds = []
                start_pos = 0

                for i, hidden_states in enumerate(inputs_embeds):
                    layer = models[i].layers[layer_idx]
                    end_pos = start_pos + hidden_states.shape[1]

                    if attn_output.dtype != layer.self_attn.o_proj.weight.dtype:
                        attn_output = attn_output.to(layer.self_attn.o_proj.weight.dtype)

                    out_emb = layer.self_attn.o_proj(attn_output[:, start_pos:end_pos])

                    out_emb += hidden_states

                    # Fully Connected
                    after_first_residual = out_emb.clone()
                    out_emb = layer.post_attention_layernorm(out_emb)
                    out_emb = layer.mlp(out_emb)
                    out_emb += after_first_residual

                    outputs_embeds.append(out_emb)
                    start_pos = end_pos

                inputs_embeds = outputs_embeds

            # final norm
            outputs_embeds = []
            for i, hidden_states in enumerate(inputs_embeds):
                out_emb = models[i].norm(hidden_states)
                outputs_embeds.append(out_emb)

            prefix_output = outputs_embeds[0]
            suffix_output = outputs_embeds[1]
            prefix_past_key_values = None
        return [prefix_output, suffix_output], prefix_past_key_values

class RynnecFlowMatching(nn.Module):
    def __init__(self, config: RynnecWithExpertConfig):
        super().__init__()
        self.config = config

        rynnec_with_export_config = RynnecWithExpertConfig_(
            freeze_vision_encoder=self.config.freeze_vision_encoder,
            train_expert_only=self.config.train_expert_only,
            attention_implementation=self.config.attention_implementation,
            model_size=self.config.model_size,
        )

        self.rynnec_with_expert = RynnecWithExpertModel_(rynnec_with_export_config, precision=config.precision)

        # Projections are float32
        self.state_proj = nn.Linear(self.config.max_state_dim, self.config.proj_width)
        self.action_in_proj = nn.Linear(self.config.max_action_dim, self.config.proj_width)
        self.action_out_proj = nn.Linear(self.config.proj_width, self.config.max_action_dim)

        self.action_time_mlp_in = nn.Linear(self.config.proj_width * 2, self.config.proj_width)
        self.action_time_mlp_out = nn.Linear(self.config.proj_width, self.config.proj_width)

    def make_att_2d_masks(self, pad_masks, att_masks):
        """Copied from big_vision.

        Tokens can attend to valid inputs tokens which have a cumulative mask_ar
        smaller or equal to theirs. This way `mask_ar` int[B, N] can be used to
        setup several types of attention, for example:

        [[1 1 1 1 1 1]]: pure causal attention.

        [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
            themselves and the last 3 tokens have a causal attention. The first
            entry could also be a 1 without changing behaviour.

        [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
            block can attend all previous blocks and all tokens on the same block.

        Args:
        input_mask: bool[B, N] true if its part of the input, false if padding.
        mask_ar: int32[B, N] mask that's 1 where previous tokens cannot depend on
            it and 0 where it shares the same attention mask as the previous token.
        """
        if att_masks.ndim != 2:
            raise ValueError(att_masks.ndim)
        if pad_masks.ndim != 2:
            raise ValueError(pad_masks.ndim)

        cumsum = torch.cumsum(att_masks, dim=1)
        att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
        pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
        att_2d_masks = att_2d_masks & pad_2d_masks
        return att_2d_masks

    def _prepare_attention_masks_4d(self, att_2d_masks):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38)

    def sample_noise(self, shape, device):
        noise = torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )
        return noise

    def sample_beta(self, alpha, beta, bsize, device):
        alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
        beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
        dist = torch.distributions.Beta(alpha_t, beta_t)
        return dist.sample((bsize,))

    def sample_time(self, bsize, device):
        time_beta = self.sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)

    def create_sinusoidal_pos_embedding(
        self, time: torch.tensor, dimension: int, min_period: float, max_period: float, device="cpu"
    ) -> Tensor:
        """Computes sine-cosine positional embedding vectors for scalar positions."""
        if dimension % 2 != 0:
            raise ValueError(f"dimension ({dimension}) must be divisible by 2")

        if time.ndim != 1:
            raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

        dtype = get_safe_dtype(torch.float64, device.type)
        fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
        period = min_period * (max_period / min_period) ** fraction

        # Compute the outer product
        scaling_factor = 1.0 / period * 2 * math.pi
        sin_input = scaling_factor[None, :] * time[:, None]
        pos_emb = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)
        return pos_emb
        
    def embed_prefix(self, image_inputs, img_masks, image_tok_pos, lang_tokens, lang_masks):
        """Embed images with NaViT and language tokens with embedding layer to prepare
        for Rynnec transformer processing.
        """
        lang_emb = self.rynnec_with_expert.embed_language_tokens(lang_tokens)
        embs = lang_emb
        bsize = lang_emb.shape[0]
        num_lang_embs = lang_emb.shape[1]
        att_masks = [0] * num_lang_embs
        att_masks = torch.tensor(att_masks, dtype=torch.int32, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        pad_masks = lang_masks

        for key, image_input in image_inputs.items():
            img_mask = img_masks[key]
            img_pos = image_tok_pos[key][0]
            img_emb = self.rynnec_with_expert.embed_image(image_input)
            bsize, num_img_embs = img_emb.shape[:2]
            img_mask = img_mask[:, None].expand(bsize, num_img_embs)
            # replace image tokens
            embs[:, img_pos] = img_emb
            pad_masks[:, img_pos] = img_mask

        return embs, pad_masks, att_masks


    def embed_suffix(self, state, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        # Embed state
        state_emb = self.state_proj(state)
        state_emb = state_emb
        embs.append(state_emb[:, None, :])
        bsize = state_emb.shape[0]
        dtype = state_emb.dtype
        device = state_emb.device

        state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)

        # Set attention masks so that image and language inputs do not attend to state or actions
        att_masks += [1]

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = self.create_sinusoidal_pos_embedding(
            timestep, self.config.proj_width, min_period=4e-3, max_period=4.0, device=device
        )
        time_emb = time_emb.type(dtype=dtype)

        # Fuse timestep + action information using an MLP
        action_emb = self.action_in_proj(noisy_actions)

        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)

        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)  # swish == silu
        action_time_emb = self.action_time_mlp_out(action_time_emb)

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] + ([0] * (self.config.chunk_size - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.int32, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks

    def get_time(self):
        return time.perf_counter()

    def forward(
        self, image_inputs, img_masks, image_tok_pos, lang_tokens, lang_masks, state, actions, noise=None, time=None
    ) -> Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            image_inputs, img_masks, image_tok_pos, lang_tokens, lang_masks
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(state, x_t, time)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = self.make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        # Prepare attention masks
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)
 
        (_, suffix_out), _ = self.rynnec_with_expert.forward(
            attention_mask=att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
        )

        suffix_out = suffix_out[:, -self.config.chunk_size :]
        # Upcast attention output
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)

        losses = F.mse_loss(u_t, v_t, reduction="none")
        return losses

    def sample_actions(self, image_inputs, img_masks, image_tok_pos, lang_tokens, lang_masks, state, noise=None) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = state.shape[0]
        device = state.device

        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            image_inputs, img_masks, image_tok_pos, lang_tokens, lang_masks
        )
        prefix_att_2d_masks = self.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute image and language key value cache
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)

        # Compute image and language key value cache
        _, past_key_values = self.rynnec_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        dt = -1.0 / self.config.num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )

            # Euler step
            x_t += dt * v_t
            time += dt
        return x_t

    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = self.make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Prepare attention masks
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)

        outputs_embeds, _ = self.rynnec_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=True,
        )
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return v_t

class RynnecWithExpertModel(PreTrainedModel):
    config_class = RynnecWithExpertConfig

    def __init__(self, config: RynnecWithExpertConfig):
        super().__init__(config=config)

        self.model = RynnecFlowMatching(config)
        self.vl_processor: RynnecVlaProcessor | None = None

    def get_optim_params(self) -> dict: # type: ignore  
        return self.parameters()

    @torch.no_grad
    def select_action(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
        """
        Select a single action given environment observations.
        """
        self.eval()
        input_ids, lang_masks, image_inputs, img_masks, image_tok_pos = self.prepare_vl_inputs(batch)
        state = batch[constants.OBS_ROBOT]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actions = self.model.sample_actions(
                image_inputs, img_masks, image_tok_pos, input_ids, lang_masks, state, noise=noise
            )
        return actions
    
    def forward(self, **batch) -> dict:
        """Do a full training forward pass to compute the loss"""
        noise=None
        time=None
        image_inputs, img_masks, image_tok_pos = batch["image_inputs"], batch["image_masks"], batch["image_tok_pos"]
        state = batch["state"]
        lang_tokens, lang_masks = batch["tokenized_prompt"], batch["tokenized_prompt_mask"]
        actions = batch["actions"]

        loss_dict = {}
        losses = self.model.forward(image_inputs, img_masks, image_tok_pos, lang_tokens, lang_masks, state, actions, noise, time)

        valid_actions_dim = batch.get("valid_actions_dim")[0]
        action_is_pad = batch.get("action_is_pad")

        # Remove padding
        losses = losses[:, :, : valid_actions_dim]
        if action_is_pad is not None:
            action_is_pad = action_is_pad[:, : valid_actions_dim]
            losses = losses * action_is_pad[:, None, :]

        # For backward pass
        loss = losses.mean()
        # For logging
        loss_dict["l2_loss"] = loss.item()
        output = {
            "loss": loss,
            "loss_dict": loss_dict,
        }
        return output


    def prepare_vl_inputs(self, batch):
        """Apply Rynnec preprocessing to the vl inputs
        """
        if getattr(self, "vl_processor", None) is None:
            self.vl_processor = RynnecVlaProcessor()
        # Preprocess image features present in the batch
        input_ids, image_inputs, image_tok_pos = self.vl_processor(
            batch["prompt"], batch["images"], merge_size=2
        )
        # move to device and batching
        device = self.config.device
        input_ids = input_ids.unsqueeze(0).to(device)

        for cam_key, inp in image_inputs.items():
            for kk, vv in inp.items():
                image_inputs[cam_key][kk] = vv.to(device)

        for cam_key, pos in image_tok_pos.items():
            image_tok_pos[cam_key] = pos.unsqueeze(0).to(device)

        pad_id = self.vl_processor.tokenizer.pad_token_id
        lang_masks = input_ids.ne(pad_id)

        img_masks = batch["image_masks"]
        return input_ids, lang_masks, image_inputs, img_masks, image_tok_pos

