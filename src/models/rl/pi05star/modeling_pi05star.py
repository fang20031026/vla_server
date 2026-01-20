import logging
import math

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F  # noqa: N812

from typing import List, Optional, Callable, Dict
from dataclasses import dataclass
from transformers import GemmaForCausalLM
from transformers import PaliGemmaForConditionalGeneration
from transformers.cache_utils import Cache
from transformers.models.auto import CONFIG_MAPPING
from transformers.models.gemma import modeling_gemma
from transformers.modeling_outputs import ModelOutput

from .configuration_pi05star import Pi05StarConfig
from transformers import PreTrainedModel

module_logger = logging.getLogger(__name__)

@dataclass
class PI05Star_VLAOutput(ModelOutput):
    """
    Output class for PI0.5 Star Vision-Language-Action model.

    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*):
            The main training loss.
        extra_metrics (`Dict[str, torch.FloatTensor]`, *optional*):
            Dictionary containing additional loss terms and metrics for logging.
    """
    loss: Optional[torch.FloatTensor] = None
    extra_metrics: Optional[Dict[str, torch.FloatTensor]] = None

class PaliGemmaWithExpertModel(nn.Module):
    def __init__(
        self,
        vlm_config,
        action_expert_config,
        use_adarms=None,
    ):
        if use_adarms is None:
            use_adarms = [False, False]
        super().__init__()

        vlm_config_hf = CONFIG_MAPPING["paligemma"]()
        vlm_config_hf._vocab_size = 257152  # noqa: SLF001
        vlm_config_hf.image_token_index = 257152
        vlm_config_hf.text_config.hidden_size = vlm_config.width
        vlm_config_hf.text_config.intermediate_size = vlm_config.mlp_dim
        vlm_config_hf.text_config.num_attention_heads = vlm_config.num_heads
        vlm_config_hf.text_config.head_dim = vlm_config.head_dim
        vlm_config_hf.text_config.num_hidden_layers = vlm_config.depth
        vlm_config_hf.text_config.num_key_value_heads = vlm_config.num_kv_heads
        vlm_config_hf.text_config.hidden_activation = "gelu_pytorch_tanh"
        vlm_config_hf.text_config.torch_dtype = "bfloat16"
        vlm_config_hf.text_config.vocab_size = 257152
        vlm_config_hf.text_config.use_adarms = use_adarms[0]
        vlm_config_hf.text_config.adarms_cond_dim = vlm_config.width if use_adarms[0] else None
        vlm_config_hf.vision_config._attn_implementation = vlm_config.attn_implementation
        vlm_config_hf.vision_config.intermediate_size = 4304
        vlm_config_hf.vision_config.projection_dim = 2048
        vlm_config_hf.vision_config.projector_hidden_act = "gelu_fast"
        vlm_config_hf.vision_config.torch_dtype = "bfloat16"

        action_expert_config_hf = CONFIG_MAPPING["gemma"](
            head_dim=action_expert_config.head_dim,
            hidden_size=action_expert_config.width,
            intermediate_size=action_expert_config.mlp_dim,
            num_attention_heads=action_expert_config.num_heads,
            num_hidden_layers=action_expert_config.depth,
            num_key_value_heads=action_expert_config.num_kv_heads,
            vocab_size=257152,
            hidden_activation="gelu_pytorch_tanh",
            torch_dtype="float32",
            use_adarms=use_adarms[1],
            adarms_cond_dim=action_expert_config.width if use_adarms[1] else None,
        )

        self.paligemma = PaliGemmaForConditionalGeneration(config=vlm_config_hf)
        self.gemma_expert = GemmaForCausalLM(config=action_expert_config_hf)
        self.gemma_expert.model.embed_tokens = None

        self.keep_selected_params_float32()

    def keep_selected_params_float32(self):
        """Keep selected parameters in float32 for numerical stability."""
        params_to_keep_float32 = [
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            "vision_tower.vision_model.embeddings.patch_embedding.bias",
            "vision_tower.vision_model.embeddings.position_embedding.weight",
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        ]

        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def embed_image(self, image: torch.Tensor):
        return self.paligemma.model.get_image_features(image)

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.paligemma.language_model.embed_tokens(tokens)

    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | Cache | None = None,
        inputs_embeds: list[torch.FloatTensor] | None = None,
        use_cache: bool | None = None,
        adarms_cond: list[torch.Tensor] | None = None,
        knowledge_insulating: bool = False,
    ):
        if adarms_cond is None:
            adarms_cond = [None, None]
        if inputs_embeds[1] is None:
            prefix_output = self.paligemma.language_model.forward(
                inputs_embeds=inputs_embeds[0],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[0] if adarms_cond is not None else None,
            )
            prefix_past_key_values = prefix_output.past_key_values
            prefix_output = prefix_output.last_hidden_state
            suffix_output = None
        elif inputs_embeds[0] is None:
            suffix_output = self.gemma_expert.model.forward(
                inputs_embeds=inputs_embeds[1],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[1] if adarms_cond is not None else None,
            )
            suffix_output = suffix_output.last_hidden_state
            prefix_output = None
            prefix_past_key_values = None
        else:
            models = [self.paligemma.language_model, self.gemma_expert.model]
            num_layers = self.paligemma.config.text_config.num_hidden_layers

            # Check if gradient checkpointing is enabled for any of the models
            use_gradient_checkpointing = (
                hasattr(self.gemma_expert.model, "gradient_checkpointing")
                and self.gemma_expert.model.gradient_checkpointing
                and self.training
            ) or (hasattr(self, "gradient_checkpointing") and self.gradient_checkpointing and self.training)

            # Force enable gradient checkpointing if we're in training mode and the model supports it
            if self.training and hasattr(self.gemma_expert.model, "gradient_checkpointing"):
                if not self.gemma_expert.model.gradient_checkpointing:
                    module_logger.info("Forcing gradient checkpointing to be enabled for Gemma expert model")
                    self.gemma_expert.model.gradient_checkpointing = True
                use_gradient_checkpointing = True

            # Define the complete layer computation function for gradient checkpointing
            def compute_layer_complete(layer_idx, inputs_embeds, attention_mask, position_ids, adarms_cond):
                models = [self.paligemma.language_model, self.gemma_expert.model]

                query_states = []
                key_states = []
                value_states = []
                gates = []
                for i, hidden_states in enumerate(inputs_embeds):
                    layer = models[i].layers[layer_idx]
                    hidden_states, gate = layer.input_layernorm(hidden_states, cond=adarms_cond[i])  # noqa: PLW2901
                    gates.append(gate)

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

                dummy_tensor = torch.zeros(
                    query_states.shape[0],
                    query_states.shape[2],
                    query_states.shape[-1],
                    device=query_states.device,
                    dtype=query_states.dtype,
                )
                cos, sin = self.paligemma.model.language_model.rotary_emb(dummy_tensor, position_ids)
                query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
                    query_states, key_states, cos, sin, unsqueeze_dim=1
                )

                batch_size = query_states.shape[0]
                scaling = self.paligemma.language_model.layers[layer_idx].self_attn.scaling

                # Attention computation
                if knowledge_insulating:
                    attention_interface: Callable = modeling_gemma.eager_attention_forward_ki
                else:
                    attention_interface: Callable = modeling_gemma.eager_attention_forward
                att_output, _ = attention_interface(
                    self.paligemma.language_model.layers[layer_idx].self_attn,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    scaling,
                    prefix_len=inputs_embeds[0].shape[1],
                )
                # Get head_dim from the current layer, not from the model
                head_dim = self.paligemma.language_model.layers[layer_idx].self_attn.head_dim
                att_output = att_output.reshape(batch_size, -1, 1 * 8 * head_dim)

                # Process layer outputs
                outputs_embeds = []
                start_pos = 0
                for i, hidden_states in enumerate(inputs_embeds):
                    layer = models[i].layers[layer_idx]
                    end_pos = start_pos + hidden_states.shape[1]

                    if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                        att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
                    out_emb = layer.self_attn.o_proj(att_output[:, start_pos:end_pos])

                    # first residual
                    out_emb = modeling_gemma._gated_residual(hidden_states, out_emb, gates[i])  # noqa: SLF001
                    after_first_residual = out_emb.clone()
                    out_emb, gate = layer.post_attention_layernorm(out_emb, cond=adarms_cond[i])
                    # Convert to bfloat16 if the next layer (mlp) uses bfloat16
                    if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
                        out_emb = out_emb.to(dtype=torch.bfloat16)

                    out_emb = layer.mlp(out_emb)
                    # second residual
                    out_emb = modeling_gemma._gated_residual(after_first_residual, out_emb, gate)  # noqa: SLF001
                    outputs_embeds.append(out_emb)
                    start_pos = end_pos

                return outputs_embeds

            # Process all layers with gradient checkpointing if enabled
            for layer_idx in range(num_layers):
                if use_gradient_checkpointing:
                    inputs_embeds = torch.utils.checkpoint.checkpoint(
                        compute_layer_complete,
                        layer_idx,
                        inputs_embeds,
                        attention_mask,
                        position_ids,
                        adarms_cond,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    inputs_embeds = compute_layer_complete(
                        layer_idx, inputs_embeds, attention_mask, position_ids, adarms_cond
                    )

                # Old code removed - now using compute_layer_complete function above

            # final norm
            # Define final norm computation function for gradient checkpointing
            def compute_final_norms(inputs_embeds, adarms_cond):
                outputs_embeds = []
                for i, hidden_states in enumerate(inputs_embeds):
                    out_emb, _ = models[i].norm(hidden_states, cond=adarms_cond[i])
                    outputs_embeds.append(out_emb)
                return outputs_embeds

            # Apply gradient checkpointing to final norm if enabled
            if use_gradient_checkpointing:
                outputs_embeds = torch.utils.checkpoint.checkpoint(
                    compute_final_norms, inputs_embeds, adarms_cond, use_reentrant=False, preserve_rng_state=False
                )
            else:
                outputs_embeds = compute_final_norms(inputs_embeds, adarms_cond)

            prefix_output = outputs_embeds[0]
            suffix_output = outputs_embeds[1]
            prefix_past_key_values = None

        return [prefix_output, suffix_output], prefix_past_key_values

def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "cpu":
        # CPU doesn't support bfloat16, use float32 instead
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: torch.tensor, dimension: int, min_period: float, max_period: float, device="cpu"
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
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


def make_att_2d_masks(pad_masks, att_masks):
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
    return att_2d_masks & pad_2d_masks


def mask_ar_tokens_from_suffix(
    att_2d_masks: torch.Tensor,
    prefix_len: int,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Modify attention mask so that suffix tokens cannot attend to action tokens in prefix.

    Args:
        att_2d_masks: Attention mask of shape (batch, total_len, total_len)
        prefix_len: Length of the prefix sequence
        labels: Labels tensor of shape (batch, labels_len), where != -100 indicates action tokens

    Returns:
        Modified att_2d_masks with action tokens masked from suffix's attention
    """
    batch_size = att_2d_masks.shape[0]
    total_len = att_2d_masks.shape[1]
    suffix_len = total_len - prefix_len
    labels_len = labels.shape[1]

    # Identify action token positions (where labels != -100)
    action_token_mask = (labels != -100)  # (batch, labels_len)

    # Create a mask for the entire prefix, with action token positions marked
    # labels corresponds to the last `labels_len` positions of the prefix
    prefix_action_mask = torch.zeros(batch_size, prefix_len, dtype=torch.bool, device=labels.device)
    prefix_action_mask[:, -labels_len:] = action_token_mask

    # Expand to match suffix's view of prefix: (batch, suffix_len, prefix_len)
    prefix_action_mask_expanded = prefix_action_mask[:, None, :].expand(batch_size, suffix_len, prefix_len)

    # Mask out action tokens from suffix's attention to prefix
    # att_2d_masks[:, prefix_len:, :prefix_len] is suffix attending to prefix
    att_2d_masks[:, prefix_len:, :prefix_len] = (
        att_2d_masks[:, prefix_len:, :prefix_len] & ~prefix_action_mask_expanded
    )

    return att_2d_masks


class Pi05StarModel(PreTrainedModel):
    """
    A wrapper class for Pi05Star model.
    """
    config_class = Pi05StarConfig
    supports_gradient_checkpointing = True

    _supports_flash_attn_2 = True
    _supports_sdpa = True

    _can_compile_fullgraph = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def __init__(
        self,
        config: Pi05StarConfig
    ):
        super().__init__(config)
        self.config = config

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            config.paligemma_config,
            config.action_expert_config,
            use_adarms=[False, True],
        )

        self.action_in_proj = nn.Linear(32, config.action_expert_config.width)
        self.action_out_proj = nn.Linear(config.action_expert_config.width, 32)

        self.time_mlp_in = nn.Linear(config.action_expert_config.width, config.action_expert_config.width)
        self.time_mlp_out = nn.Linear(config.action_expert_config.width, config.action_expert_config.width)

        torch.set_float32_matmul_precision("high")
        # self.predict_actions = torch.compile(self.predict_actions, mode="default") # mode="max-autotune"

        self.gradient_checkpointing = False

        msg = "transformers_replace is not installed correctly. Please install it with `pip install transformers==4.53.2` and `cp -r third_parts/transformers_replace/* your_conda_env/lib/python3.11/site-packages/transformers/`."
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

        self.post_init()
        self.set_requires_grad()

    def set_requires_grad(self):
        if self.config.freeze_vision_encoder:
            self.paligemma_with_expert.paligemma.model.vision_tower.eval()
            for params in self.paligemma_with_expert.paligemma.model.vision_tower.parameters():
                params.requires_grad = False

        if self.config.train_expert_only:
            self.paligemma_with_expert.paligemma.eval()
            for params in self.paligemma_with_expert.paligemma.parameters():
                params.requires_grad = False

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled."""
        if self.gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38)

    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for PaliGemma transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []

        # Process images
        num_img_embs_sum = 0
        for img, img_mask in zip(images, img_masks, strict=True):
            def image_embed_func(img):
                return self.paligemma_with_expert.embed_image(img)

            img_emb = self._apply_checkpoint(image_embed_func, img)

            # Remove image padding (black borders) if configured
            if self.config.remove_image_padding is not None:
                start, end = self.config.remove_image_padding
                img_emb = img_emb[:, start:end]

            bsize, num_img_embs = img_emb.shape[:2]

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))

            # Create attention masks so that image tokens attend to each other
            att_masks += [0] * num_img_embs
            num_img_embs_sum += num_img_embs

        # Process language tokens
        def lang_embed_func(lang_tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # full attention between image and language inputs
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        # Get batch size from the first dimension of the concatenated tensors
        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks, num_img_embs_sum

    def embed_suffix(self, state, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing.

        Args:
            state: State tensor (batch, state_dim)
            noisy_actions: Noisy action tensor (batch, action_horizon, action_dim)
            timestep: Flow matching timestep, can be (batch,) or (batch, action_horizon) for RTC
        """
        embs = []
        pad_masks = []
        att_masks = []

        # Embed timestep using sine-cosine positional encoding
        if timestep.ndim == 1:
            # Standard mode: (batch,) -> (batch, hidden_dim)
            time_emb = create_sinusoidal_pos_embedding(
                timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
            )
        else:
            # RTC mode: (batch, action_horizon) -> (batch, action_horizon, hidden_dim)
            batch_size, action_horizon = timestep.shape
            timestep_flat = timestep.reshape(-1)  # (batch * action_horizon,)
            time_emb_flat = create_sinusoidal_pos_embedding(
                timestep_flat, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
            )
            time_emb = time_emb_flat.reshape(batch_size, action_horizon, -1)  # (batch, action_horizon, hidden_dim)
        time_emb = time_emb.type(dtype=timestep.dtype)

        # Fuse timestep + action information using an MLP
        noisy_actions = noisy_actions.to(dtype=self.action_in_proj.weight.dtype)
        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        # time MLP (for adaRMS)
        time_emb = time_emb.to(dtype=self.time_mlp_in.weight.dtype)
        def time_mlp_func(time_emb):
            x = self.time_mlp_in(time_emb)
            x = F.silu(x)  # swish == silu
            x = self.time_mlp_out(x)
            return F.silu(x)

        time_emb = self._apply_checkpoint(time_mlp_func, time_emb)
        action_time_emb = action_emb
        adarms_cond = time_emb

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] + ([0] * (self.config.chunk_size - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks, adarms_cond

    def forward(
        self,
        images: List[torch.Tensor],
        image_masks: List[torch.BoolTensor],
        state: torch.Tensor,
        actions: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.BoolTensor,
        labels: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        time: Optional[torch.Tensor] = None,
    ) -> PI05Star_VLAOutput:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)

        Args:
            images: List of image tensors
            image_masks: List of image masks
            state: State tensor
            actions: Action tensor for flow matching
            input_ids: Token ids (prompt + action_tokens if AR training)
            attention_mask: Attention mask for input_ids
            labels: Optional labels for AR training (-100 for ignored positions)
            noise: Optional noise for flow matching
            time: Optional time for flow matching
        """
        extra_metrics = {}

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        if self.config.training_time_rtc:
            batch_size, action_horizon, action_dim = actions.shape
            # Sample delay for each batch (from 0 to rtc_max_delay)
            delay = torch.randint(
                0, self.config.rtc_max_delay + 1,
                (batch_size,),
                device=actions.device
            )
            timestep_indices = torch.arange(action_horizon, device=actions.device)
            prefix_mask = timestep_indices[None, :] < delay[:, None]
            time_expanded = time[:, None].expand(batch_size, action_horizon).clone()
            time_expanded = torch.where(prefix_mask, torch.zeros_like(time_expanded), time_expanded)
            time_for_x = time_expanded[:, :, None]  # (batch, action_horizon, 1)
            x_t = time_for_x * noise + (1 - time_for_x) * actions
            postfix_mask = ~prefix_mask  # (batch, action_horizon)
        else:
            # Standard mode: same time for all action timesteps
            time_expanded = time[:, None, None]
            x_t = time_expanded * noise + (1 - time_expanded) * actions
            postfix_mask = None
            time_expanded = time  # Keep scalar time for embed_suffix

        u_t = noise - actions
        u_t = u_t.to(dtype=self.action_out_proj.weight.dtype)

        # embed_prefix now handles full input_ids (prompt + action_tokens if AR training)
        prefix_embs, prefix_pad_masks, prefix_att_masks, _ = self.embed_prefix(images, image_masks, input_ids, attention_mask)

        # Set causal attention for AR tokens via att_masks
        if labels is not None:
            labels_len = labels.size(1)
            action_mask = (labels != -100)  # (batch, labels_len)
            prefix_att_masks = prefix_att_masks.clone()
            prefix_att_masks[:, -labels_len:] = prefix_att_masks[:, -labels_len:] | action_mask

        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time_expanded)

        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)

        # Mask AR tokens from suffix's attention for AR training
        if labels is not None:
            prefix_len = prefix_pad_masks.shape[1]
            att_2d_masks = mask_ar_tokens_from_suffix(att_2d_masks, prefix_len, labels)

        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        # paligemma_with_expert.forward returns both prefix_out and suffix_out
        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
            (prefix_out, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return prefix_out, suffix_out

        prefix_out, suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )

        # ==================== FM Loss ====================
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)

        suffix_out = suffix_out.to(dtype=self.action_out_proj.weight.dtype)
        def action_out_proj_func(suffix_out):
            return self.action_out_proj(suffix_out)

        v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)

        # RTC: only compute loss on postfix part (non-executed actions)
        if postfix_mask is not None:
            # postfix_mask: (batch, action_horizon) -> (batch, action_horizon, 1)
            postfix_mask_expanded = postfix_mask[:, :, None].float()
            fm_loss_per_elem = (u_t - v_t) ** 2
            # Only compute mean on postfix part
            fm_loss = (fm_loss_per_elem * postfix_mask_expanded).sum() / (postfix_mask_expanded.sum() * u_t.shape[-1] + 1e-8)
        else:
            fm_loss = F.mse_loss(u_t, v_t, reduction="mean")
        extra_metrics["fm_loss"] = fm_loss.detach()

        # ==================== AR Loss ====================
        ar_loss = None
        if labels is not None:
            labels_len = labels.size(1)
            lang_hidden = prefix_out[:, -labels_len:, :]
            # Only compute lm_head for valid positions (non -100 labels)
            shift_labels = labels[:, 1:]  # (batch, seq_len-1)
            shift_hidden = lang_hidden[:, :-1, :]  # (batch, seq_len-1, hidden_dim)

            valid_mask = shift_labels != -100  # (batch, seq_len-1)
            valid_hidden = shift_hidden[valid_mask]  # (num_valid, hidden_dim)
            valid_labels = shift_labels[valid_mask]  # (num_valid,)

            def lm_head_func(hidden):
                return self.paligemma_with_expert.paligemma.lm_head(hidden)

            valid_logits = self._apply_checkpoint(lm_head_func, valid_hidden)  # (num_valid, vocab_size)

            ar_loss = F.cross_entropy(valid_logits, valid_labels)
            extra_metrics["ar_loss"] = ar_loss.detach()

        # ==================== Combine Losses ====================
        if ar_loss is not None:
            ar_loss_weight = getattr(self.config, "ar_loss_weight", 1.0)
            fm_loss_weight = getattr(self.config, "fm_loss_weight", 1.0)
            total_loss = fm_loss_weight * fm_loss + ar_loss_weight * ar_loss
        else:
            total_loss = fm_loss

        return PI05Star_VLAOutput(
            loss=total_loss,
            extra_metrics=extra_metrics,
        )

    @torch.no_grad()
    def predict_actions(
        self,
        images: List[torch.Tensor],
        image_masks: List[torch.BoolTensor],
        state: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.BoolTensor,
        noise: Optional[torch.Tensor] = None,
        cfg_beta: float = 1.0,
        denoise_num_steps: int = 10,
        action_prefix: Optional[torch.Tensor] = None,
        rtc_delay: Optional[int] = None,
        **kwargs,
    ) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)

        Args:
            images: List of image tensors for each camera
            image_masks: List of boolean masks for each image
            state: Robot state tensor (batch, state_dim)
            input_ids: Tokenized prompt (batch, seq_len)
            attention_mask: Attention mask for input_ids
            noise: Optional noise tensor for flow matching
            cfg_beta: Classifier-free guidance strength (1.0 = no guidance)
            denoise_num_steps: Number of denoising steps
            action_prefix: Optional action prefix for RTC (batch, chunk_size, action_dim), normalized
            rtc_delay: Optional int scalar, number of valid prefix actions for RTC
        """
        device = state.device
        bsize = state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        prefix_embs, prefix_pad_masks, prefix_att_masks, num_img_embs_sum = self.embed_prefix(images, image_masks, input_ids, attention_mask)

        if cfg_beta != 1.0:
            # copy state and noise for uncondition infer
            bsize = bsize * 2
            state = torch.cat([state, state], dim=0)
            noise = torch.cat([noise, noise], dim=0)
            # remove advantage condition
            seq_len = prefix_embs.shape[1]
            uncond_mask = torch.ones(seq_len, dtype=torch.bool, device=prefix_embs.device)
            uncond_mask[num_img_embs_sum + 1] = False
            prefix_embs_uncond = prefix_embs[:, uncond_mask]
            prefix_pad_masks_uncond = prefix_pad_masks[:, uncond_mask]
            prefix_att_masks_uncond = prefix_att_masks[:, uncond_mask]

            prefix_embs_uncond = torch.nn.functional.pad(
                prefix_embs_uncond,
                (0, 0, 0, 1),
                mode='constant',
                value=0
            )

            prefix_pad_masks_uncond = torch.nn.functional.pad(
                prefix_pad_masks_uncond,
                (0, 1),
                mode='constant',
                value=False
            )

            prefix_att_masks_uncond = torch.nn.functional.pad(
                prefix_att_masks_uncond,
                (0, 1),
                mode='constant',
                value=True
            )

            prefix_embs = torch.cat([prefix_embs, prefix_embs_uncond], dim=0)
            prefix_pad_masks = torch.cat([prefix_pad_masks, prefix_pad_masks_uncond], dim=0)
            prefix_att_masks = torch.cat([prefix_att_masks, prefix_att_masks_uncond], dim=0)

        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute image and language key value cache
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)

        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        # RTC: create prefix_mask for action prefix conditioning
        if action_prefix is not None and rtc_delay is not None:
            action_horizon = self.config.chunk_size
            timestep_indices = torch.arange(action_horizon, device=device)
            rtc_prefix_mask = timestep_indices[None, :] < rtc_delay  # (1, action_horizon) broadcasts to batch
            # CFG: duplicate action_prefix (mask broadcasts automatically)
            if cfg_beta != 1.0:
                action_prefix = torch.cat([action_prefix, action_prefix], dim=0)
        else:
            rtc_prefix_mask = None

        dt = -1.0 / denoise_num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            # RTC: replace prefix part with action_prefix
            if rtc_prefix_mask is not None:
                x_t = torch.where(rtc_prefix_mask[:, :, None], action_prefix, x_t)

            # RTC: per-timestep time (prefix=0.0 means clean in PyTorch convention)
            if rtc_prefix_mask is not None:
                expanded_time = time.expand(bsize, self.config.chunk_size).clone()
                expanded_time = torch.where(rtc_prefix_mask, torch.zeros_like(expanded_time), expanded_time)
            else:
                expanded_time = time.expand(bsize)

            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )

            # CFG is always enabled, only apply when cfg_beta != 1.0
            if cfg_beta != 1.0:
                half_bsize = bsize // 2
                v_t_cond = v_t[:half_bsize]
                v_t_uncond = v_t[half_bsize:]
                # Classifier-Free Guidance
                v_t_guided = v_t_uncond + cfg_beta * (v_t_cond - v_t_uncond)
                v_t = torch.cat([v_t_guided, v_t_guided], dim=0)
            # Euler step - use new tensor assignment instead of in-place operation
            x_t = x_t + dt * v_t
            time += dt

        if cfg_beta != 1.0:
            x_t = x_t[:x_t.shape[0] // 2]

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
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Prepare attention masks
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)
