import time
import numpy as np
import timm
import math
import torch
import pytest
from torch import Tensor, nn
import torch.nn.functional as F  # noqa: N812

from typing import Optional, Literal, Dict
from dataclasses import dataclass

from transformers import (
    GemmaForCausalLM,
    PaliGemmaForConditionalGeneration,
    PreTrainedModel,
)
from transformers.models.auto import CONFIG_MAPPING
from transformers.modeling_outputs import ModelOutput

from .configuration_dual_system import DualSystemConfig


@dataclass
class DualSystem_VLAOutput(ModelOutput):
    """
    Output class for DualSystem Vision-Language-Action model.

    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*):
            The main training loss (combined VLM and action expert loss).
        extra_metrics (`Dict[str, torch.FloatTensor]`, *optional*):
            Dictionary containing additional loss terms and metrics for logging.
            Common keys include:
            - "vlm_act_loss": VLM autoregressive loss
            - "action_loss": Action expert MSE loss
    """
    loss: Optional[torch.FloatTensor] = None
    extra_metrics: Optional[Dict[str, torch.FloatTensor]] = None


FAST_TIME, SLOW_TIME, NUMS = 0, 0, 0
EMBED_TIME, OBS_FORWARD_TIME, DENOISE_TIME = 0, 0, 0
JACOBI_INFER_NUMS, AR_INFER_NUMS, TOTAL_SAMPLES = 0, 0, 0

IMAGE_TOKEN = "<image>"

def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "cpu":
        # CPU doesn't support bfloat16, use float32 instead
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype

class ViTEncoder(nn.Module):
    def __init__(self, remove_cls_token=True):
        super().__init__()
        self.remove_cls_token = remove_cls_token
        self.vit = timm.create_model(
            # 'vit_small_r26_s32_224.augreg_in21k_ft_in1k',
            'vit_small_r26_s32_224.augreg_in21k',
            pretrained=True,
            num_classes=0,
            global_pool=''
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)  # 构造一个 dummy 输入
            out = self.vit.forward_features(dummy) 
            self.out_channels = out.shape[-1]

    def forward(self, x):
        x = (x + 1.0) / 2.0
        tokens = self.vit.forward_features(x)  # [B, 1+N, E]
        if self.remove_cls_token:
            tokens = tokens[:, 1:]
        
        return tokens   # [B, N, E]

class PaliGemmaWithExpertModel(nn.Module):
    def __init__(
        self,
        vlm_config,
        action_expert_config,
        use_adarms=None,
        precision: Literal["bfloat16", "float32"] = "bfloat16",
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

        self.to_bfloat16_for_selected_params(precision)

    def to_bfloat16_for_selected_params(self, precision: Literal["bfloat16", "float32"] = "bfloat16"):
        if precision == "bfloat16":
            self.to(dtype=torch.bfloat16)
        elif precision == "float32":
            self.to(dtype=torch.float32)
            return
        else:
            raise ValueError(f"Invalid precision: {precision}")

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

    def decode_language_tokens(self, tokens: torch.Tensor):
        return self.paligemma.language_model.lm_head(tokens)

    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | pytest.Cache | None = None,
        inputs_embeds: list[torch.FloatTensor] | None = None,
        use_cache: bool | None = None,
        adarms_cond: list[torch.Tensor] | None = None,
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
        
        return [prefix_output, suffix_output], prefix_past_key_values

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
    pos_emb = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)
    return pos_emb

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
    att_2d_masks = att_2d_masks & pad_2d_masks
    return att_2d_masks

def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


def left_to_right_align_single(x, input_mask, attn_mask):
    """单个样本的 left_to_right_align 实现"""
    assert x.dim() == 2
    assert input_mask.dim() == 1
    # assert attn_mask.dim() == 2
    assert x.shape[0] == input_mask.shape[0]
    # assert attn_mask.shape[0] == attn_mask.shape[1]
    
    # 计算有效序列长度
    seqlen = torch.max(input_mask * torch.arange(input_mask.shape[0], device=input_mask.device)) + 1
    seqlen = int(seqlen)
    
    # 执行右移操作
    x = torch.roll(x, -seqlen, dims=0)
    input_mask = torch.roll(input_mask, -seqlen, dims=0)
    attn_mask = torch.roll(attn_mask, -seqlen, dims=0)
    # attn_mask = torch.roll(attn_mask, shifts=(-seqlen.item(), -seqlen.item()), dims=(0, 1))
    return x, input_mask, attn_mask

    
class DualSystemModel(PreTrainedModel):
    """Wrapper class around DualSystem model to train and run inference within LeRobot."""
    config_class = DualSystemConfig
    supports_gradient_checkpointing = True
    _supports_flash_attn_2 = True

    def __init__(
        self,
        config: DualSystemConfig,
    ):
        super().__init__(config)
        self.config = config

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            config.paligemma_config,
            config.action_expert_config,
            use_adarms=config.use_adarms,
            precision=config.dtype,
        )

        self.slow_system_emb_dim = self.paligemma_with_expert.paligemma.config.projection_dim

        # Projections are float32
        # self.config.proj_width *= 2
        self.state_proj = nn.Linear(self.config.max_state_dim, config.action_expert_config.width)
        self.action_in_proj = nn.Linear(self.config.max_action_dim, config.action_expert_config.width)
        self.action_out_proj = nn.Linear(config.action_expert_config.width, self.config.max_action_dim)

        if self.config.use_delta_state: 
            self.delta_state_proj = nn.Linear(self.config.max_state_dim, config.action_expert_config.width)

        self.action_time_mlp_in = nn.Linear(config.action_expert_config.width * 2, config.action_expert_config.width)
        self.action_time_mlp_out = nn.Linear(config.action_expert_config.width, config.action_expert_config.width)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.slow_system_emb_dim))
        self.bridge_proj = nn.Linear(self.slow_system_emb_dim, config.action_expert_config.width)

        # Use custom fast image encoder
        if self.config.custom_fast_img_encoder:
            self.fast_encoder = nn.ModuleDict()
            self.img_proj = nn.ModuleDict()
            for key in self.image_keys:
                self.fast_encoder[key] = ViTEncoder()
                img_emb_dim = self.fast_encoder[key].out_channels
                self.img_proj[key] = nn.Linear(img_emb_dim, config.action_expert_config.width)
        else:
            self.img_proj = nn.Linear(self.slow_system_emb_dim, config.action_expert_config.width)

        ## compile 提高推理速度
        self.sample_actions = torch.compile(self.sample_actions)

        self.gradient_checkpointing = False

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled."""
        if self.gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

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

    def _prepare_attention_masks_4d(self, att_2d_masks):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38)

    # TODO: delete dtype transform
    def get_image_features(self, img, img_key):
        if self.config.custom_fast_img_encoder:
            img_emb = self.fast_encoder[img_key](img)
            img_emb = img_emb.to(dtype=torch.float32)
            img_emb = self.img_proj[img_key](img_emb)
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb/(img_emb_dim**0.5)
            img_emb = img_emb.to(dtype=torch.bfloat16)
        else:
            img_emb = self.paligemma_with_expert.embed_image(img)
            img_emb = img_emb.to(dtype=torch.float32)
            img_emb = self.img_proj(img_emb)
            img_emb = img_emb.to(dtype=torch.bfloat16)

        return img_emb

    def embed_expert_inputs(self, images, state, bridge_token, noisy_actions, timestep, delta_state):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        for img, img_key in zip(images, self.image_keys):
            img_emb = self.get_image_features(img, img_key)
            # Normalize image embeddings
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)
            embs.append(img_emb)
            bsize, num_img_embs = img_emb.shape[:2]
            image_mask = torch.ones(bsize, num_img_embs, dtype=torch.bool, device=img_emb.device)
            pad_masks.append(image_mask)
            att_masks.extend([0] * image_mask.shape[1])

        state = state.to(dtype=torch.float32)
        state_emb = self.state_proj(state)
        state_emb = state_emb.to(dtype=torch.bfloat16)
        bsize = state_emb.shape[0]
        dtype = state_emb.dtype
        device = state_emb.device
        embs.append(state_emb[:, None, :])
        state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)
        # Set attention masks so that image inputs do not attend to state or actions
        att_masks += [1]

        if delta_state is not None:
            delta_state = delta_state.to(dtype=torch.float32)
            delta_state_emb = self.delta_state_proj(delta_state)
            delta_state_emb = delta_state_emb.to(dtype=torch.bfloat16)
            embs.append(delta_state_emb[:, None, :])
            delta_state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
            pad_masks.append(delta_state_mask)
            att_masks += [1]

        embs.append(bridge_token[:, None, :])  # bridge token
        bridge_token_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
        pad_masks.append(bridge_token_mask)
        att_masks += [1]

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.config.action_expert_config.width, min_period=4e-3, max_period=4.0, device=device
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
        # att_masks += [1] + ([0] * (self.config.chunk_size - 1))
        att_masks += [1] + ([0] * (self.config.chunk_size_fast - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks
    # TODO: autoregressive时，feature不乘根号d，是否统一将该操作移到forward函数中？
    def embed_vlm_inputs(
        self, images, img_masks, lang_tokens, lang_input_masks, lang_ar_masks, lang_token_type_mask, autoregressive=False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for PaliGemma transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []
        # -1 for non-head_img, 0 for normal prefix, 1 for bbox, 2 for fast action, 3 for padding, defined in src/models/tokenizer.py
        token_type_mask = []
        for (
            img,
            img_mask,
        ) in zip(images, img_masks, strict=False):
            img_emb = self.paligemma_with_expert.embed_image(img)
            img_emb = img_emb.to(dtype=torch.bfloat16)

            # Normalize image embeddings
            img_emb_dim = img_emb.shape[-1]
            if not autoregressive:
                img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)
            # num_img_embs是token数量
            bsize, num_img_embs = img_emb.shape[:2]
            img_mask = img_mask[:, None].expand(bsize, num_img_embs)

            embs.append(img_emb)
            pad_masks.append(img_mask)
            token_type_mask.append(
                -torch.ones(bsize, num_img_embs, dtype=torch.int, device=img_emb.device)
            )

            # Create attention masks so that image tokens attend to each other
            # shape: [(bs, num_img_embs), ...]
            att_masks.append(torch.zeros_like(img_mask, dtype=torch.bool, device=img_mask.device))
        
        # TODO: 头部图像必须是第一张输入的图片！！！！
        token_type_mask[0] = torch.zeros_like(token_type_mask[0], dtype=torch.int, device=token_type_mask[0].device)

        lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)

        # Normalize language embeddings
        lang_emb_dim = lang_emb.shape[-1]
        if not autoregressive:
            lang_emb = lang_emb * math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(lang_input_masks)
        token_type_mask.append(lang_token_type_mask)

        # full attention between image and language inputs
        att_masks.append(lang_ar_masks)

        embs = torch.cat(embs, dim=1) 
        pad_masks = torch.cat(pad_masks, dim=1)
        token_type_mask = torch.cat(token_type_mask, dim=1)
        att_masks = torch.cat(att_masks, dim=1)

        return embs, pad_masks, att_masks, token_type_mask


    def embed_expert_inputs_prefix(self, images, state, bridge_token, delta_state):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        for img, img_key in zip(images, self.image_keys):
            img_emb = self.get_image_features(img, img_key)
            # Normalize image embeddings
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)
            embs.append(img_emb)
            bsize, num_img_embs = img_emb.shape[:2]
            image_mask = torch.ones(bsize, num_img_embs, dtype=torch.bool, device=img_emb.device)
            pad_masks.append(image_mask)
            att_masks.extend([0] * image_mask.shape[1])

        state = state.to(dtype=torch.float32)
        state_emb = self.state_proj(state)
        state_emb = state_emb.to(dtype=torch.bfloat16)
        embs.append(state_emb[:, None, :])
        bsize = state_emb.shape[0]
        dtype = state_emb.dtype
        device = state_emb.device
        state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)
        # Set attention masks so that image and language inputs do not attend to state or actions
        att_masks += [1]

        if delta_state is not None:
            delta_state = delta_state.to(dtype=torch.float32)
            delta_state_emb = self.delta_state_proj(delta_state)
            delta_state_emb = delta_state_emb.to(dtype=torch.bfloat16)
            embs.append(delta_state_emb[:, None, :])
            delta_state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
            pad_masks.append(delta_state_mask)
            att_masks += [1]

        # embs.append(bridge_token[:, None, :])  # bridge token
        embs.append(bridge_token)  # bridge token
        bridge_token_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
        pad_masks.append(bridge_token_mask)
        att_masks += [1]

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks

    

    # only use diffusion model to sample actions
    def sample_actions_(
            self, images, img_masks, images_for_fast, img_masks_for_fast, lang_tokens, lang_input_masks, lang_ar_masks,
        lang_loss_masks, lang_token_type_mask, state, state_for_fast, noise=None, delta_state=None
        ) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = state.shape[0]
        device = state.device
        # global JACOBI_INFER_NUMS, AR_INFER_NUMS, TOTAL_SAMPLES

        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        # --------------Slow system inference --------------
        vlm_embs, vlm_pad_masks, vlm_att_masks, vlm_token_type_masks = self.embed_vlm_inputs(
            images, img_masks, lang_tokens, lang_input_masks, lang_ar_masks, lang_token_type_mask, 
            autoregressive=True
        )

        shift_vlm_embs = []
        shift_vlm_pad_masks = []
        shift_vlm_att_masks = []
        for vlm_embs_, vlm_pad_masks_, vlm_att_masks_ in zip(vlm_embs, vlm_pad_masks, vlm_att_masks):
            # 对每个样本进行左对齐
            vlm_embs_, vlm_pad_masks_, vlm_att_masks_ = left_to_right_align_single(
                vlm_embs_, vlm_pad_masks_, vlm_att_masks_
            )
            # 更新vlm_embs, vlm_pad_masks, vlm_att_masks
            shift_vlm_embs.append(vlm_embs_)
            shift_vlm_pad_masks.append(vlm_pad_masks_)
            shift_vlm_att_masks.append(vlm_att_masks_)
        
        vlm_embs = torch.stack(shift_vlm_embs, dim=0)
        vlm_pad_masks = torch.stack(shift_vlm_pad_masks, dim=0)
        vlm_att_masks = torch.stack(shift_vlm_att_masks, dim=0)

        model = self.paligemma_with_expert.paligemma
        tokenizer = self.language_tokenizer
        max_length = self.config.max_decoding_steps
        embed_tokens = model.get_decoder().embed_tokens
        emded_dim = vlm_embs.shape[-1]

        # Prefill phase: 计算prefix的KV cache和first_correct_token
        outputs = model(
            inputs_embeds=vlm_embs,
            attention_mask=vlm_pad_masks,
            past_key_values=None,
            use_cache=True,
            output_hidden_states=True
        )
        past_key_values = outputs.past_key_values
        first_token_logits = outputs.logits[:, -1, :]
        # 发现第一个就是"Action"哈哈
        first_correct_token = torch.argmax(first_token_logits, dim=-1, keepdim=True)

        # Auto-regressive phase: jacobi forward to get the bridge token, 参考CLLM实现
        attention_mask = vlm_pad_masks
        end_act = False
        # fast_tokens = []
        accurate_n_gram = torch.zeros((bsize, max_length), dtype=torch.long, device=device)
        global_accurate_length = 0
        # 每次并行解码的token数量
        n_gram_size = 60
        dtype = vlm_embs.dtype

        def delete_false_key_value(past_key_values, num_of_false_tokens):
            """删除最后num_of_false_tokens个位置的KV cache"""
            for layer_idx in range(len(past_key_values.key_cache)):
                if past_key_values.key_cache[layer_idx] is not None:
                    past_key_values.key_cache[layer_idx] = past_key_values.key_cache[layer_idx][..., :-num_of_false_tokens, :]
                    past_key_values.value_cache[layer_idx] = past_key_values.value_cache[layer_idx][..., :-num_of_false_tokens, :]

        itr = 0
        while global_accurate_length < max_length and not end_act:
            # 每次迭代中已收敛的token数量
            accurate_length = 0
            
            # 检查first_correct_token是否为EOS
            if (first_correct_token == tokenizer.eos_token_id).all():
                end_act = True
                global_accurate_length += 1
                accurate_length += 1
                accurate_n_gram[0, global_accurate_length - 1] = tokenizer.eos_token_id
                break
            # 随机初始化n-gram（除了第一个token）
            # random_tokens = torch.randint(
            #     0, tokenizer.vocab_size, 
            #     (bsize, n_gram_size - 1), 
            #     device=device
            # )

            # 256452为发现的重复token
            random_tokens = torch.full(
                (bsize, n_gram_size - 1), 
                fill_value=256452, 
                device=device, 
                dtype=torch.int64
            )
            random_tokens[:, :2] = torch.tensor([235292, 235248], device=device, dtype=torch.int64) # ": "

            # 构造初始猜测序列
            next_point = torch.cat([first_correct_token.view(1,-1), random_tokens], dim=1)
            init_seq_length = next_point.shape[1]

            # Jacobi迭代主循环
            iter_counter = 0
            max_jacobi_iters = n_gram_size

            attention_mask = torch.cat([
                attention_mask,
                torch.ones(bsize, init_seq_length, device=device, dtype=dtype)],
            dim=1)

            while iter_counter < max_jacobi_iters:
                current_point = next_point
                seq_length = current_point.shape[1]
                
                inputs_embeds = embed_tokens(current_point)

                # 前向传播（使用KV cache）
                outputs = model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=True
                )

                itr += 1 

                # 更新past_key_values
                past_key_values = outputs.past_key_values
                
                logits = outputs.logits.float()
                all_shift_one_token = torch.argmax(logits, dim=-1)

                # 构造next_point：保留第一个token，用预测结果替换后续token
                next_point = torch.cat([
                    current_point[:, 0:1],
                    all_shift_one_token[:, :seq_length-1]
                ], dim=1)

                # 找到第一个不匹配的位置
                first_false_index = torch.where(torch.eq(current_point[0], next_point[0]) == False)[0]
                
                if len(first_false_index) > 0:
                    # 有不匹配的token
                    fast_forward_cnt = first_false_index[0].item()
                    
                    # 保存已收敛的tokens
                    accurate_n_gram[0, global_accurate_length : global_accurate_length + fast_forward_cnt] = next_point[0, :fast_forward_cnt]
                    # 如果已经收敛的token中包含EOS，则提前终止, accurate_length应该只统计到EOS位置
                    if tokenizer.eos_token_id in next_point[0, :fast_forward_cnt]:
                        eos_positions = torch.where(next_point[0, :fast_forward_cnt] == tokenizer.eos_token_id)[0]
                        eos_pos = eos_positions[0].item()
                        global_accurate_length += (eos_pos + 1)
                        accurate_length += (eos_pos + 1)
                        end_act = True
                        num_false_tokens = n_gram_size - accurate_length + 1
                        # TODO: EOS对应的kv cache貌似是对的！应该可以直接利用！
                        # EOS及之后的token对应的KV cache也要删除
                        delete_false_key_value(past_key_values, num_false_tokens)
                        break
                    
                    global_accurate_length += fast_forward_cnt
                    accurate_length += fast_forward_cnt

                    # 更新next_point为未收敛的部分
                    next_point = next_point[:, fast_forward_cnt:].view(1, -1)
                        
                    # 删除错误的KV cache
                    delete_false_key_value(past_key_values, seq_length - fast_forward_cnt)

                    # print(f"Iteration {itr}, Jacobi iter {iter_counter}, fast forward {fast_forward_cnt} tokens, accurate length {accurate_length}, global accurate length {global_accurate_length}")
                    
                else:
                    # 完全收敛
                    fast_forward_cnt = seq_length
                    
                    # 保存所有tokens
                    accurate_n_gram[0, global_accurate_length : global_accurate_length + fast_forward_cnt] = next_point[0, :fast_forward_cnt]
                    first_correct_token = all_shift_one_token[:, -1]
                    
                    global_accurate_length += fast_forward_cnt
                    accurate_length += fast_forward_cnt
                    # print(f"Iteration {itr}, Jacobi iter {iter_counter}, fast forward {fast_forward_cnt} tokens, accurate length {accurate_length}, global accurate length {global_accurate_length}")
                    break
            
                iter_counter += 1

        # 提取生成的tokens，最后一个token是EOS token
        # for i in range(global_accurate_length):
        #     if i < global_accurate_length or not end_act:
        #         fast_tokens.append(accurate_n_gram[0, i])
        next_token = accurate_n_gram[0, global_accurate_length-1]
        
        # FOR DEBUG
        # test = []
        # for ft in fast_tokens:
        #     test.append(ft.item())
        # print("Generated fast tokens:", test)
        # print(f"total iteration {itr}, generated {len(fast_tokens)-1} tokens")
        # JACOBI_INFER_NUMS += itr
        # AR_INFER_NUMS += (len(fast_tokens)-1)
        # TOTAL_SAMPLES += 1
        # print(f"total jacobi iters: {JACOBI_INFER_NUMS}, total ar length: {AR_INFER_NUMS}, total samples: {TOTAL_SAMPLES}")
        # print(f"Avg jacobi iters per sample: {JACOBI_INFER_NUMS / TOTAL_SAMPLES}, avg ar length per sample: {AR_INFER_NUMS / TOTAL_SAMPLES}")

        # 处理EOS后的CLS token
        if end_act:
            cls_token_embeds = self.cls_token.expand(bsize, -1, -1).to(dtype=dtype) / emded_dim**0.5
            eos_token_embeds = embed_tokens(next_token).unsqueeze(0).unsqueeze(0)
            token_embeds = torch.cat([eos_token_embeds, cls_token_embeds], dim=1)
            attention_mask = torch.cat([vlm_pad_masks, torch.ones(1, global_accurate_length + 1, device=device, dtype=dtype)], dim=1)
            
            # 最后一次前向获取bridge_token
            final_outputs = model(
                inputs_embeds=token_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True
            )
            
            bridge_token = final_outputs.hidden_states[-1][:, -1, :]
            bridge_token = bridge_token[:, None, :]
        else:
            raise ValueError("Failed to obtain bridge_token")

        bridge_token = bridge_token.to(dtype=torch.float32)
        bridge_token = self.bridge_proj(bridge_token)
        bridge_token = bridge_token.to(dtype=torch.bfloat16)

        # --------------Fast system diffusion sampling --------------

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_expert_inputs_prefix(
            images_for_fast, state_for_fast, bridge_token, delta_state
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        _, past_key_values = self.paligemma_with_expert.forward(
            model_type=1,
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=prefix_embs,
            use_cache=True,
            fill_kv_cache=True,
        )

        dt = -1.0 / self.config.num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)
        
        x_t = noise
        time_step = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time_step >= -dt / 2:
            expanded_time = time_step.expand(bsize)
            v_t = self.denoise_step(
                prefix_pad_masks,
                past_key_values,
                x_t,    
                expanded_time,
            )
            x_t += dt * v_t
            time_step += dt

        return x_t

    # only use diffusion model to sample actions
    def sample_actions(
            self, images, img_masks, images_for_fast, img_masks_for_fast, lang_tokens, lang_input_masks, lang_ar_masks,
        lang_loss_masks, lang_token_type_mask, state, state_for_fast, noise=None, delta_state=None, use_fast=False
        ) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = state.shape[0]
        device = state.device

        if noise is None:
            actions_shape = (bsize, self.config.chunk_size_fast, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        # begin_slow = time.perf_counter()

        vlm_embs, vlm_pad_masks, vlm_att_masks, vlm_token_type_masks = self.embed_vlm_inputs(
            images, img_masks, lang_tokens, lang_input_masks, lang_ar_masks, lang_token_type_mask, 
            autoregressive=True
        )

        shift_vlm_embs = []
        shift_vlm_pad_masks = []
        shift_vlm_att_masks = []
        for vlm_embs_, vlm_pad_masks_, vlm_att_masks_ in zip(vlm_embs, vlm_pad_masks, vlm_att_masks):
            # 对每个样本进行左对齐
            vlm_embs_, vlm_pad_masks_, vlm_att_masks_ = left_to_right_align_single(
                vlm_embs_, vlm_pad_masks_, vlm_att_masks_
            )
            # 更新vlm_embs, vlm_pad_masks, vlm_att_masks
            shift_vlm_embs.append(vlm_embs_)
            shift_vlm_pad_masks.append(vlm_pad_masks_)
            shift_vlm_att_masks.append(vlm_att_masks_)
        vlm_embs = torch.stack(shift_vlm_embs, dim=0)
        vlm_pad_masks = torch.stack(shift_vlm_pad_masks, dim=0)
        vlm_att_masks = torch.stack(shift_vlm_att_masks, dim=0)

        model = self.paligemma_with_expert.paligemma
        tokenizer = self.language_tokenizer
        max_length = self.config.max_decoding_steps
        embed_tokens = model.get_decoder().embed_tokens
        emded_dim = vlm_embs.shape[-1]

        past_key_values = None
        attention_mask = vlm_pad_masks
        end_act = False
        bridge_token = None

        dtype = vlm_embs.dtype
        device = vlm_embs.device

        fast_tokens = []

        for step in range(max_length):
            current_embeds = vlm_embs if step == 0 else next_token_embeds
            outputs = model(
                inputs_embeds=current_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True
            )

            current_kv_cache = outputs.past_key_values  

            next_token_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            if end_act:
                bridge_token = outputs.hidden_states[-1][:, -1, :]
                bridge_token = bridge_token[:, None, :]
                break

            if (next_token == tokenizer.eos_token_id).all():
                end_act = True

            fast_tokens.append(next_token[0].item())

            next_token_embeds = embed_tokens(next_token)

            if not end_act:
                attention_mask = torch.cat([attention_mask, torch.ones(1, 1, device=device, dtype=dtype)], dim=1)
            else:
                cls_token_embeds = self.cls_token.expand(bsize, -1, -1).to(dtype=dtype) / emded_dim**0.5
                next_token_embeds = torch.cat([next_token_embeds, cls_token_embeds], dim=1)
                attention_mask = torch.cat([attention_mask, torch.ones(1, 2, device=device, dtype=dtype)], dim=1)

            past_key_values = current_kv_cache

        if bridge_token is None:
            raise ValueError("Fail to obtain bridge_token.")

        # TODO: For DEBUG ONLY, use fast output
        if use_fast:
            return fast_tokens

        bridge_token = bridge_token.to(dtype=torch.float32)
        bridge_token = self.bridge_proj(bridge_token)
        bridge_token = bridge_token.to(dtype=torch.bfloat16)

        # begin_fast = time.perf_counter()
        
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_expert_inputs_prefix(
            images_for_fast, state_for_fast, bridge_token, delta_state
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        EMBED_TIME += (time.perf_counter() - start_time)
        start_time = time.perf_counter()

        _, past_key_values = self.paligemma_with_expert.forward(
            model_type=1,
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=prefix_embs,
            # use_cache=self.config.use_cache,
            use_cache=True,
            fill_kv_cache=True,
        )

        OBS_FORWARD_TIME += (time.perf_counter() - start_time)
        start_time = time.perf_counter()

        dt = -1.0 / self.config.num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time_step = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time_step >= -dt / 2:
            expanded_time = time_step.expand(bsize)
            v_t = self.denoise_step(
                prefix_pad_masks,
                past_key_values,
                x_t,    
                expanded_time,
            )
            x_t += dt * v_t
            time_step += dt
        
        return x_t

    def embed_suffix(self, noisy_actions, timestep, device, dtype):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )
        time_emb = time_emb.type(dtype=dtype)

        # Fuse timestep + action information using an MLP
        noisy_actions = noisy_actions.to(dtype=self.action_in_proj.weight.dtype)
        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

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
        att_masks += [1] + ([0] * (self.config.chunk_size_fast - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att_masks

    @torch.no_grad
    def predict_actions(
        self,
        images,
        img_masks,
        images_for_fast,
        img_masks_for_fast,
        state,
        tokenized_prompt: torch.Tensor,
        tokenized_prompt_mask: torch.BoolTensor,
        token_ar_mask: torch.BoolTensor,
        token_loss_mask: torch.BoolTensor,
        token_type_mask: torch.BoolTensor,
        noise: Tensor | None = None, 
        use_fast: bool = False,
        **kwargs,
    ) -> Tensor:
        self.eval()

        if use_fast:
            images_for_fast, img_masks_for_fast = images, img_masks
            state_for_fast = state

        delta_state = None
        if self.config.use_delta_state:
            delta_state = kwargs["delta_state"]
            print(f"use detla_state: {delta_state}")

        if not use_fast:
            pred_actions = self.sample_actions(
                images, img_masks, images_for_fast, img_masks_for_fast, tokenized_prompt, tokenized_prompt_mask, token_ar_mask,
                token_loss_mask, token_type_mask, state, state_for_fast, noise, delta_state
                )
        else:
            fast_action_tokens = self.sample_actions(
                images, img_masks, images_for_fast, img_masks_for_fast, tokenized_prompt, tokenized_prompt_mask, token_ar_mask,
                token_loss_mask, token_type_mask, state, state_for_fast, noise, delta_state, use_fast=use_fast
                )
            pred_actions = self.extract_fast_actions(fast_action_tokens, self.config.chunk_size, self.config.max_action_dim)
        return pred_actions
    
    def forward(
        self,
        images: torch.Tensor,
        img_masks: torch.BoolTensor,
        images_for_fast: torch.Tensor,
        img_masks_for_fast: torch.BoolTensor,
        state: torch.Tensor,
        state_for_fast: torch.Tensor,
        actions: torch.Tensor,
        actions_for_fast: torch.Tensor,
        tokenized_prompt: torch.Tensor,
        tokenized_prompt_mask: torch.BoolTensor,
        token_ar_mask: torch.BoolTensor,
        token_loss_mask: torch.BoolTensor,
        token_type_mask: torch.BoolTensor,
        noise: Optional[torch.Tensor] = None,
        time: Optional[torch.Tensor] = None,
        **kwargs,
        ):

        delta_state = None
        if self.config.use_delta_state:
            delta_state = kwargs["delta_state"]

        if noise is None:
            noise = self.sample_noise(actions_for_fast.shape, actions_for_fast.device)
        if time is None:
            time = self.sample_time(actions_for_fast.shape[0], actions_for_fast.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions_for_fast
        u_t = noise - actions_for_fast

        # token_type_masks: -2 for state, -1 for non-head img tokens, 0 for prefix tokens, 1 for bbox tokens, 
        # 2 for fast tokens, 3 for padding tokens, 4 for expert tokens, 5 for <cls> tokens, defined in src/models/tokenizer.py
        vlm_embs, vlm_pad_masks, vlm_att_masks, vlm_token_type_masks = self.embed_vlm_inputs(
            images, img_masks, tokenized_prompt, tokenized_prompt_mask, token_ar_mask, token_type_mask
        )

        batch_size = vlm_embs.shape[0]
        # TODO: 不应该直接concat，vlm会参考无效的EOS token，而EOS token的输出是没有监督的
        vlm_embs = torch.cat([vlm_embs, self.cls_token.expand(batch_size, -1, -1)], dim=1)
        vlm_pad_masks = torch.cat([vlm_pad_masks, torch.ones(batch_size, 1, dtype=torch.bool, device=vlm_pad_masks.device)], dim=1)
        vlm_att_masks = torch.cat([vlm_att_masks, torch.ones(batch_size, 1, dtype=torch.bool, device=vlm_att_masks.device)], dim=1)
        vlm_token_type_masks = torch.cat(
            [vlm_token_type_masks, torch.full((batch_size, 1), fill_value=5, dtype=torch.int, device=vlm_token_type_masks.device)],
        )

        # slow system
        pad_masks = vlm_pad_masks
        att_masks = vlm_att_masks

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        # Prepare attention masks
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        ## 消融：cls token不与fast tokens交互
        # src_types = vlm_token_type_masks[:, :, None]
        # tgt_types = vlm_token_type_masks[:, None, :]
        # ### cls token won't attention to fast tokens ###
        # expert_to_fast_bbox_mask = ~((src_types == 5) & (tgt_types == 2))
        # att_2d_masks = att_2d_masks & expert_to_fast_bbox_mask
        #######

        # Apply gradient checkpointing if enabled
        def forward_func(vlm_embs, expert_embs, att_2d_masks_4d, position_ids, adarms_cond):
            (prefix_out, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[vlm_embs, expert_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return prefix_out, suffix_out

        vlm_output, _ = self._apply_checkpoint(
            forward_func, vlm_embs, None, att_2d_masks_4d, position_ids, None
        )
        vlm_output = vlm_output[0]

        bridge_token = vlm_output[:, -1, :]  # (batch_size, 1, hidden_size)
        bridge_token = bridge_token.to(dtype=torch.float32)
        bridge_token = self.bridge_proj(bridge_token)
        bridge_token = bridge_token.to(dtype=torch.bfloat16)
        expert_embs, expert_pad_masks, expert_att_masks = self.embed_expert_inputs(images_for_fast, state_for_fast, bridge_token, x_t, time, delta_state)
        pad_masks = expert_pad_masks
        att_masks = expert_att_masks
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        _, expert_out = self._apply_checkpoint(
            forward_func, None, expert_embs, att_2d_masks_4d, position_ids, None
        )

        #### caculate vlm_loss = bbox_loss + action_loss ####
        targets = F.one_hot(
            tokenized_prompt[:, 1:],
            num_classes=self.paligemma_with_expert.paligemma.config.text_config.vocab_size)
        # each token predict next token,so skip last token's output and cls_token
        pre_vlm_logits = vlm_output[:,  :-2, :]
        # only decode target tokens to save memory
        vlm_logits = self.paligemma_with_expert.decode_language_tokens(pre_vlm_logits[:, -targets.shape[1]:, :])
        vlm_logp = F.log_softmax(vlm_logits, dim=-1)
        vlm_loss_mask = token_loss_mask[:, 1:]  # match with targets
        vlm_token_pplx = torch.sum(targets * vlm_logp, dim=-1)
        vlm_ar_loss = \
            -torch.sum(vlm_token_pplx * vlm_loss_mask, dim=-1) \
                / torch.clamp(torch.sum(vlm_loss_mask, dim=-1), min=1)

        #### compute expert loss ####
        expert_out = expert_out[:, -self.config.chunk_size_fast :]
        # Original openpi code, upcast attention output
        expert_out = expert_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(expert_out)

        expert_loss = F.mse_loss(u_t, v_t, reduction="none")

        actions_is_pad = kwargs.get("actions_is_pad")
        if actions_is_pad is not None:
            in_episode_bound = ~actions_is_pad
            expert_loss = expert_loss * in_episode_bound.unsqueeze(-1)

        #average loss over batch
        expert_loss = expert_loss.mean()
        vlm_ar_loss = vlm_ar_loss.mean()

        total_loss = vlm_ar_loss + self.config.expert_loss_weight * expert_loss

        return DualSystem_VLAOutput(
            loss=total_loss,
            extra_metrics={
                "vlm_act_loss": vlm_ar_loss,
                "action_loss": expert_loss,
            }
        )
    
    def denoise_step(
        self,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        device = past_key_values[0]['key_states'].device
        dtype = past_key_values[0]['key_states'].dtype
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep, device, dtype)

        # full_pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        # full_att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        # full_att_2d_masks = make_att_2d_masks(full_pad_masks, full_att_masks)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        expert_out, _ = self.paligemma_with_expert.forward(
            model_type=1,
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=suffix_embs,
            use_cache=True,
            fill_kv_cache=False,
            isolated_training=self.config.isolated_training,
        )
        suffix_out = expert_out
        suffix_out = suffix_out[:, -self.config.chunk_size_fast :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return v_t