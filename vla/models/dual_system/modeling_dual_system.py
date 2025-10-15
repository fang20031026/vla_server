# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import time
import numpy as np
import timm
import re
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F  # noqa: N812

from pytest import Cache
from typing import List, Optional, Union

from transformers import (
    AutoConfig,
    GemmaForCausalLM,
    PaliGemmaForConditionalGeneration,
    PretrainedConfig,
    PreTrainedModel,
    AutoTokenizer,
    PaliGemmaProcessor,
)

from .configuration_dual_system import DualSystemConfig
from transformers.models.auto import CONFIG_MAPPING


import torchvision.transforms as T

from src import constants
from src.utils.utils import get_safe_dtype
from src.models.tokenizer import Pi05Tokenizer


FAST_TIME, SLOW_TIME, NUMS = 0, 0, 0
EMBED_TIME, OBS_FORWARD_TIME, DENOISE_TIME = 0, 0, 0
JACOBI_INFER_NUMS, AR_INFER_NUMS, TOTAL_SAMPLES = 0, 0, 0

# The model always expects these images
IMAGE_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)
IMAGE_TOKEN = "<image>"


def apply_rope(x, positions, max_wavelength=10_000):
    """
    Applies RoPE positions [B, L] to x [B, L, H, D].

    数学推导：
    RoPE（旋转位置编码）通过将每个特征维度对映射为二维平面上的点，并对其施加旋转来编码位置信息。
    对于输入 x 的最后一维（特征维度 D），假设 D 为偶数，将其分为两组：x1 和 x2。
    对于每个位置 pos 和每个维度 i，定义旋转角度 θ = pos / 10000^{2i/D}。
    然后对 (x1, x2) 做二维旋转变换：
        x1' = x1 * cos(θ) - x2 * sin(θ)
        x2' = x2 * cos(θ) + x1 * sin(θ)
    这样每个 token 的 embedding 都根据其位置被旋转，增强了模型对序列顺序的感知能力。

    代码实现即上述公式的批量化版本。
    """
    d_half = x.shape[-1] // 2
    device = x.device
    dtype = x.dtype
    x = x.to(torch.float32)

    freq_exponents = (2.0 / x.shape[-1]) * torch.arange(d_half, dtype=torch.float32, device=device)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :].to(torch.float32)

    radians = radians[..., None, :]

    sin = torch.sin(radians)
    cos = torch.cos(radians)

    x1, x2 = x.split(d_half, dim=-1)
    res = torch.empty_like(x)
    res[..., :d_half] = x1 * cos - x2 * sin
    res[..., d_half:] = x2 * cos + x1 * sin

    return res.to(dtype)


class PaliGemmaWithExpertConfig(PretrainedConfig):
    model_type = "PaliGemmaWithExpertModel"
    sub_configs = {"paligemma_config": AutoConfig, "gemma_expert_config": AutoConfig}

    def __init__(
        self,
        paligemma_config: dict | None = None,
        gemma_expert_config: dict | None = None,
        freeze_vision_encoder: bool = True,
        train_expert_only: bool = True,
        attention_implementation: str = "eager",
        **kwargs,
    ):
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.attention_implementation = attention_implementation
        self.gemma_expert_config = gemma_expert_config

        if paligemma_config is None:
            # Default config from Pi0
            self.paligemma_config = CONFIG_MAPPING["paligemma"](
                transformers_version="4.48.1",
                _vocab_size=257152,
                bos_token_id=2,
                eos_token_id=1,
                hidden_size=2048,
                image_token_index=257152,
                model_type="paligemma",
                pad_token_id=0,
                projection_dim=2048,
                text_config={
                    "hidden_activation": "gelu_pytorch_tanh",
                    "hidden_size": 2048,
                    "intermediate_size": 16384,
                    "model_type": "gemma",
                    "num_attention_heads": 8,
                    "num_hidden_layers": 18,  # 设置慢系统的层数
                    "num_image_tokens": 256,
                    "num_key_value_heads": 1,
                    "torch_dtype": "float32",
                    "vocab_size": 257152,
                },
                vision_config={
                    "hidden_size": 1152,
                    "intermediate_size": 4304,
                    "model_type": "siglip_vision_model",
                    "num_attention_heads": 16,
                    "num_hidden_layers": 27,
                    "num_image_tokens": 256,
                    "patch_size": 14,
                    "projection_dim": 2048,
                    "projector_hidden_act": "gelu_fast",
                    "torch_dtype": "float32",
                    "vision_use_head": False,
                },
            )
        elif isinstance(self.paligemma_config, dict):
            # Override Pi0 default config for PaliGemma
            if "model_type" not in gemma_expert_config:
                paligemma_config["model_type"] = "paligemma"

            cfg_cls = CONFIG_MAPPING[paligemma_config["model_type"]]
            self.paligemma_config = cfg_cls(**paligemma_config)

        default_gemma_expert_config = dict(
            attention_bias=False,
            attention_dropout=0.0,
            bos_token_id=2,
            eos_token_id=1,
            head_dim=256,
            hidden_act="gelu_pytorch_tanh",
            hidden_activation="gelu_pytorch_tanh",
            hidden_size=1024,
            initializer_range=0.02,
            intermediate_size=4096,
            max_position_embeddings=8192,
            model_type="gemma",
            num_attention_heads=8,
            num_hidden_layers=18,  # 设置专家的层数
            num_key_value_heads=1,
            pad_token_id=0,
            rms_norm_eps=1e-06,
            rope_theta=10000.0,
            torch_dtype="float32",
            transformers_version="4.48.1",
            use_cache=True,
            vocab_size=257152,
        )

        if isinstance(gemma_expert_config, dict):
            default_gemma_expert_config.update(gemma_expert_config)
        
        cfg_cls = CONFIG_MAPPING[default_gemma_expert_config["model_type"]]
        self.gemma_expert_config = cfg_cls(**default_gemma_expert_config)

        super().__init__(**kwargs)

    def __post_init__(self):
        super().__post_init__()
        if self.train_expert_only and not self.freeze_vision_encoder:
            raise ValueError(
                "You set `freeze_vision_encoder=False` and `train_expert_only=True` which are not compatible."
            )

        if self.attention_implementation not in ["eager", "fa2", "flex"]:
            raise ValueError(
                f"Wrong value provided for `attention_implementation` ({self.attention_implementation}). Expected 'eager', 'fa2' or 'flex'."
            )


class PaliGemmaWithExpertModel(PreTrainedModel):
    config_class = PaliGemmaWithExpertConfig

    def __init__(self, config: PaliGemmaWithExpertConfig):
        super().__init__(config=config)
        self.config = config
        self.paligemma = PaliGemmaForConditionalGeneration(config=config.paligemma_config)
        self.gemma_expert = GemmaForCausalLM(config=config.gemma_expert_config)
        # Remove unused embed_tokens
        self.gemma_expert.model.embed_tokens = None

        self.to_bfloat16_like_physical_intelligence()
        self.set_requires_grad()

    def set_requires_grad(self):
        if self.config.freeze_vision_encoder:
            self.paligemma.vision_tower.eval()
            for params in self.paligemma.vision_tower.parameters():
                params.requires_grad = False 

        if self.config.train_expert_only:
            self.paligemma.eval()
            for params in self.paligemma.parameters():
                params.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)

        if self.config.freeze_vision_encoder:
            self.paligemma.vision_tower.eval()

        if self.config.train_expert_only:
            self.paligemma.eval()

    def to_bfloat16_like_physical_intelligence(self):
        self.paligemma = self.paligemma.to(dtype=torch.bfloat16)

        params_to_change_dtype = [
            "language_model.model.layers",
            "gemma_expert.model.layers",
            "vision_tower",
            "multi_modal",
        ]
        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_change_dtype):
                param.data = param.data.to(dtype=torch.bfloat16)

    def embed_image(self, image: torch.Tensor):
        return self.paligemma.get_image_features(image)

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.paligemma.language_model.model.embed_tokens(tokens)
    
    def decode_language_tokens(self, tokens: torch.Tensor):
        return self.paligemma.language_model.lm_head(tokens)

    def forward(
        self,
        model_type: int,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[List[torch.FloatTensor], Cache]] = None,
        inputs_embeds: torch.FloatTensor = None,
        use_cache: Optional[bool] = None,
        fill_kv_cache: Optional[bool] = None,
        isolated_training = False,
    ):
        # models = [self.paligemma.language_model.model, self.gemma_expert.model]
        if model_type == 0:
            models = self.paligemma.language_model.model
            num_layers = self.paligemma.config.text_config.num_hidden_layers
            # print(f"num_slow_layers: {num_layers}")
        elif model_type == 1:
            models = self.gemma_expert.model
            num_layers = self.config.gemma_expert_config.num_hidden_layers
            # print(f"num_fast_layers: {num_layers}")

        batch_size = inputs_embeds.shape[0]

        # RMSNorm
        head_dim = self.paligemma.config.text_config.head_dim
        for layer_idx in range(num_layers):
            query_states = []
            key_states = []
            value_states = []
            hidden_states = inputs_embeds
            layer = models.layers[layer_idx]
            # normalizer = torch.tensor(models[i].config.hidden_size**0.5, dtype=hidden_states.dtype)
            # hidden_states = hidden_states * normalizer
            hidden_states = layer.input_layernorm(hidden_states)

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)

            hidden_states = hidden_states.to(dtype=torch.bfloat16)
            query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape)
            key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape)
            value_state = layer.self_attn.v_proj(hidden_states).view(hidden_shape)

            query_states.append(query_state)
            key_states.append(key_state)
            value_states.append(value_state)

            # B,L,H,D with L sequence length, H number of heads, D head dim
            # concatenate on the number of embeddings/tokens
            query_states = torch.cat(query_states, dim=1)
            key_states = torch.cat(key_states, dim=1)
            value_states = torch.cat(value_states, dim=1)

            query_states = apply_rope(query_states, position_ids)
            key_states = apply_rope(key_states, position_ids)

            if use_cache and past_key_values is None:
                past_key_values = {}

            if use_cache:
                if fill_kv_cache:
                    past_key_values[layer_idx] = {
                        "key_states": key_states,
                        "value_states": value_states,
                    }
                else:
                    # TODO here, some optimization can be done - similar to a `StaticCache` we can declare the `max_len` before.
                    # so we create an empty cache, with just one cuda malloc, and if (in autoregressive case) we reach
                    # the max len, then we (for instance) double the cache size. This implementation already exists
                    # in `transformers`. (molbap)
                    key_states = torch.cat([past_key_values[layer_idx]["key_states"], key_states], dim=1)
                    value_states = torch.cat(
                        [past_key_values[layer_idx]["value_states"], value_states], dim=1
                    )

            attention_interface = self.get_attention_interface(isolated_training=isolated_training)
            att_output = attention_interface(
                    attention_mask, batch_size, head_dim, query_states, key_states, value_states
                )
            att_output = att_output.to(dtype=torch.bfloat16)

            # first part of att_output is prefix (up to sequence length, [:, 0:prefix_seq_len])
            outputs_embeds = []
            start = 0
            hidden_states = inputs_embeds
            layer = models.layers[layer_idx]

            end = start + hidden_states.shape[1]

            if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
            out_emb = layer.self_attn.o_proj(att_output[:, start:end])

            # TODO: first dropout (by default 0.0)

            # first residual
            out_emb += hidden_states
            after_first_residual = out_emb.clone()

            out_emb = layer.post_attention_layernorm(out_emb)
            out_emb = layer.mlp(out_emb)

            # TODO: second dropout (by default 0.0)

            # second residual
            out_emb += after_first_residual
            inputs_embeds = out_emb

        # final norm
        outputs_embeds = models.norm(inputs_embeds)

        return outputs_embeds, past_key_values

    def get_attention_interface(self, isolated_training: bool = False):
        if self.config.attention_implementation == "fa2":
            attention_interface = self.flash_attention_forward
        elif isolated_training:
            attention_interface = self.eager_attention_forward_isolated
        else:
            attention_interface = self.eager_attention_forward
        return attention_interface

    def flash_attention_forward(
        self, attention_mask, batch_size, head_dim, query_states, key_states, value_states
    ):
        raise NotImplementedError("FA2 is not implemented (yet)")

    # KI实现，expert梯度不传入paligemma
    def eager_attention_forward_isolated(
        self, attention_mask, batch_size, head_dim, query_states, key_states, value_states, backbone_expert_mask
    ):
        num_att_heads = self.config.paligemma_config.text_config.num_attention_heads
        num_key_value_heads = self.config.paligemma_config.text_config.num_key_value_heads
        num_key_value_groups = num_att_heads // num_key_value_heads

        # query_states: batch_size, sequence_length, num_att_head, head_dim
        # key_states: batch_size, sequence_length, num_key_value_head, head_dim
        # value_states: batch_size, sequence_length, num_key_value_head, head_dim
        sequence_length = key_states.shape[1]

        key_states = key_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )
        key_states = key_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )

        value_states = value_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )
        value_states = value_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )

        # Attention here is upcasted to float32 to match the original eager implementation.

        query_states = query_states.to(dtype=torch.float32)
        key_states = key_states.to(dtype=torch.float32)

        # bs, num_heads, seq_len_backbone or seq_len_expert, head_dim
        backbone_query_states = query_states[backbone_expert_mask==0] \
            .reshape(batch_size, -1, query_states.shape[-2], query_states.shape[-1]).transpose(1, 2)
        expert_query_states = query_states[backbone_expert_mask==1] \
            .reshape(batch_size, -1, query_states.shape[-2], query_states.shape[-1]).transpose(1, 2)
        backbone_key_states = key_states[backbone_expert_mask==0] \
            .reshape(batch_size, -1, key_states.shape[-2], key_states.shape[-1]).transpose(1, 2) 
        expert_key_states = key_states[backbone_expert_mask==1] \
            .reshape(batch_size, -1, key_states.shape[-2], key_states.shape[-1]).transpose(1, 2) 

        # [bs, num_att_head, sq_len_backbone, head_dim] * [bs, num_att_head, head_dim, sq_len_backbone+sq_len_expert]
        # bs, num_att_head, sq_len_backbone, sq_len_backbone+sq_len_expert
        backbone_others_att_weights = torch.matmul(
            backbone_query_states, torch.cat([backbone_key_states, expert_key_states], dim=2).transpose(2, 3))
        # stop gradient from expert to backbone
        expert_backbone_att_weights = torch.matmul(
            expert_query_states, backbone_key_states.transpose(2, 3).detach())
        expert_expert_att_weights = torch.matmul(
            expert_query_states, expert_key_states.transpose(2, 3))
        expert_others_att_weights = torch.cat(
            [expert_backbone_att_weights, expert_expert_att_weights], dim=3)
        att_weights = torch.cat(
            [backbone_others_att_weights, expert_others_att_weights], dim=2)
        att_weights *= head_dim**-0.5
        
        big_neg = -2.3819763e38  # See gemma/modules.py

        masked_att_weights = torch.where(attention_mask[:, None, :, :], att_weights, big_neg)

        probs = nn.functional.softmax(masked_att_weights, dim=-1)
        probs = probs.to(dtype=value_states.dtype)

        # probs: batch_size, num_key_value_head, num_att_head, sequence_length, sequence_length
        # value_states: batch_size, sequence_length, num_att_heads, head_dim
        backbone_value_states = value_states[backbone_expert_mask==0] \
            .reshape(batch_size, -1, value_states.shape[-2], value_states.shape[-1]).permute(0, 2, 1, 3)
        expert_value_states = value_states[backbone_expert_mask==1] \
            .reshape(batch_size, -1, value_states.shape[-2], value_states.shape[-1]).permute(0, 2, 1, 3)
        
        # bs, num_att_head, sq_len_backbone, sq_len_backbone+sq_len_expert
        backbone_others_probs = probs.transpose(1, 2)[backbone_expert_mask==0] \
            .reshape(batch_size, -1, probs.shape[1], probs.shape[-1]).transpose(1, 2)
        # bs, num_att_head, sq_len_expert, sq_len_backbone+sq_len_expert
        expert_others_probs = probs.transpose(1, 2)[backbone_expert_mask==1] \
            .reshape(batch_size, -1, probs.shape[1], probs.shape[-1]).transpose(1, 2)
        # bs, num_att_head, sq_len_backbone, head_dim
        backbone_att_output = torch.matmul(backbone_others_probs, value_states.permute(0, 2, 1, 3))
        # bs, num_att_head, sq_len_expert, head_dim
        expert_att_output = torch.matmul(expert_others_probs, torch.cat([backbone_value_states.detach(), expert_value_states], dim=2))
        att_output = torch.cat([backbone_att_output, expert_att_output], dim=2)
        # bs, sq_len, num_att_head, head_dim
        att_output = att_output.permute(0, 2, 1, 3)
        # we use -1 because sequence length can change
        att_output = att_output.reshape(batch_size, -1, num_key_value_heads * num_key_value_groups * head_dim)

        return att_output
    
    def eager_attention_forward(
        self, attention_mask, batch_size, head_dim, query_states, key_states, value_states
    ):
        num_att_heads = self.config.paligemma_config.text_config.num_attention_heads
        num_key_value_heads = self.config.paligemma_config.text_config.num_key_value_heads
        num_key_value_groups = num_att_heads // num_key_value_heads

        # query_states: batch_size, sequence_length, num_att_head, head_dim
        # key_states: batch_size, sequence_length, num_key_value_head, head_dim
        # value_states: batch_size, sequence_length, num_key_value_head, head_dim
        sequence_length = key_states.shape[1]

        key_states = key_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )
        key_states = key_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )

        value_states = value_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )
        value_states = value_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )

        # Attention here is upcasted to float32 to match the original eager implementation.

        query_states = query_states.to(dtype=torch.float32)
        key_states = key_states.to(dtype=torch.float32)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)

        att_weights = torch.matmul(query_states, key_states.transpose(2, 3))
        att_weights *= head_dim**-0.5
        
        big_neg = -2.3819763e38  # See gemma/modules.py

        masked_att_weights = torch.where(attention_mask[:, None, :, :], att_weights, big_neg)

        probs = nn.functional.softmax(masked_att_weights, dim=-1)
        probs = probs.to(dtype=value_states.dtype)

        # probs: batch_size, num_key_value_head, num_att_head, sequence_length, sequence_length
        # value_states: batch_size, sequence_length, num_att_heads, head_dim

        att_output = torch.matmul(probs, value_states.permute(0, 2, 1, 3))

        att_output = att_output.permute(0, 2, 1, 3)
        # we use -1 because sequence length can change
        att_output = att_output.reshape(batch_size, -1, num_key_value_heads * num_key_value_groups * head_dim)

        return att_output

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
    x = torch.from_numpy(np.random.gamma(alpha, 1.0, size=bsize)).to(device)   
    y = torch.from_numpy(np.random.gamma(beta,  1.0, size=bsize)).to(device)   
    return x / (x + y) 

def resize_with_pad(img, width, height, pad_value=-1):
    # assume no-op when width height fits already
    if img.ndim != 4:
        raise ValueError(f"(b,c,h,w) expected, but {img.shape}")

    cur_height, cur_width = img.shape[2:]

    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized_img = F.interpolate(
        img, size=(resized_height, resized_width), mode="bilinear", align_corners=False
    )

    pad_height = max(0, int(height - resized_height))
    pad_width = max(0, int(width - resized_width))

    # pad on left and top of image
    padded_img = F.pad(resized_img, (pad_width, 0, pad_height, 0), value=pad_value)
    return padded_img

def apply_augmentations(image, key):
    """Apply data augmentation to images
    
    Args:
        image: Input image tensor with shape [B, C, H, W]
        key: Image key name to determine which augmentations to apply
        rng: Random number generator (optional)
    """
    # Convert image range from [-1, 1] to [0, 1] for augmentation
    image = image / 2.0 + 0.5
    
    # Initialize list of transforms
    transforms = []
    
    # Apply spatial transformations only for non-wrist images
    if "wrist" not in key:
        height, width = image.shape[2:]  # Note: PyTorch uses [B, C, H, W] format
        
        # Random crop with 95% of original size
        crop_size = (int(height * 0.95), int(width * 0.95))
        transforms.append(T.RandomCrop(crop_size))
        
        # Resize back to original dimensions
        transforms.append(T.Resize((height, width)))
        
        # Random rotation within ±5 degrees
        transforms.append(T.RandomRotation(5))
    
    # Apply color augmentations to all images
    transforms.append(T.ColorJitter(
        brightness=0.3,
        contrast=0.4,
        saturation=0.5
    ))
    
    # Compose all transforms into a single transformation
    transform = T.Compose(transforms)
    
    # Apply transformations to each sample in the batch
    augmented_images = []
    for i in range(image.shape[0]):
        # Apply transform to individual sample
        augmented_img = transform(image[i])
        augmented_images.append(augmented_img)
    
    # Stack augmented samples back into a batch
    augmented_images = torch.stack(augmented_images)
    
    # Convert back to [-1, 1] range
    augmented_images = augmented_images * 2.0 - 1.0
    
    return augmented_images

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
    
class PI05(nn.Module):
    """
    π0: A Vision-Language-Action Flow Model for General Robot Control

    [Paper](https://www.physicalintelligence.company/download/pi0.pdf)
    [Jax code](https://github.com/Physical-Intelligence/openpi)

    Designed by Physical Intelligence. Ported from Jax by Hugging Face.
    ┌──────────────────────────────┐
    │               actions        │
    │               ▲              │
    │              ┌┴─────┐        │
    │  kv cache    │Gemma │        │
    │  ┌──────────►│Expert│        │
    │  │           │      │        │
    │ ┌┴────────┐  │x 10  │        │
    │ │         │  └▲──▲──┘        │
    │ │PaliGemma│   │  │           │
    │ │         │   │  robot state │
    │ │         │   noise          │
    │ └▲──▲─────┘                  │
    │  │  │                        │
    │  │  image(s)                 │
    │  language tokens             │
    └──────────────────────────────┘
    """

    def __init__(self, config: DSConfig):
        super().__init__()
        self.config = config
        self.use_delta_state = self.config.use_delta_state

        paligemma_with_expert_config = PaliGemmaWithExpertConfig(
            freeze_vision_encoder=self.config.freeze_vision_encoder,
            train_expert_only=self.config.train_expert_only,
            attention_implementation=self.config.attention_implementation,
            gemma_expert_config = self.config.gemma_expert_config
        )
        self.paligemma_with_expert = PaliGemmaWithExpertModel(paligemma_with_expert_config)
        self.slow_system_emb_dim = paligemma_with_expert_config.paligemma_config.projection_dim
        self.tokenizer = Pi05Tokenizer(max_len=self.config.tokenizer_max_length, fast_tokenizer_path=self.config.fast_tokenizer_path)
        self.language_tokenizer = AutoTokenizer.from_pretrained("google/paligemma-3b-mix-224", local_files_only=False)

        # Projections are float32
        # self.config.proj_width *= 2
        self.state_proj = nn.Linear(self.config.max_state_dim, self.config.proj_width)
        self.action_in_proj = nn.Linear(self.config.max_action_dim, self.config.proj_width)
        self.action_out_proj = nn.Linear(self.config.proj_width, self.config.max_action_dim)

        if self.use_delta_state: self.delta_state_proj = nn.Linear(self.config.max_state_dim, self.config.proj_width)

        self.action_time_mlp_in = nn.Linear(self.config.proj_width * 2, self.config.proj_width)
        self.action_time_mlp_out = nn.Linear(self.config.proj_width, self.config.proj_width)

        self.set_requires_grad()

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.slow_system_emb_dim))

        self.bridge_proj = nn.Linear(self.slow_system_emb_dim, self.config.proj_width)
        
        # The model always expects these images
        self.image_keys = (
            "base_0_rgb",
            "left_wrist_0_rgb",
            "right_wrist_0_rgb",
        )
        # Use custom fast image encoder
        if self.config.custom_fast_img_encoder:
            self.fast_encoder = nn.ModuleDict()
            self.img_proj = nn.ModuleDict()
            for key in self.image_keys:
                self.fast_encoder[key] = ViTEncoder()
                img_emb_dim = self.fast_encoder[key].out_channels
                self.img_proj[key] = nn.Linear(img_emb_dim, self.config.proj_width)
        else:
            self.img_proj = nn.Linear(self.slow_system_emb_dim, self.config.proj_width)

    def set_requires_grad(self):
        for params in self.state_proj.parameters():
            params.requires_grad = self.config.train_state_proj

    def sample_noise(self, shape, device):
        noise = torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )
        return noise

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)
    
    def debug_save_imgs(self, images):
        # save_images
        from torchvision.transforms import ToPILImage
        for idx, img in enumerate(images):
            img = img[0]
            img = ((img + 1.0) / 2.0 * 255.0).to(torch.uint8)
            to_pil = ToPILImage()
            to_pil(img).save(f"img_{idx}.png")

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
        # att_masks += [1] + ([0] * (self.config.chunk_size - 1))
        att_masks += [1] + ([0] * (self.config.chunk_size_fast - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks
    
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

    def forward(
        self, images, img_masks, images_for_fast, img_masks_for_fast, lang_tokens, lang_input_masks, lang_ar_masks,
        lang_loss_masks, lang_token_type_mask, state, state_for_fast, actions, actions_for_fast, noise=None, time=None, delta_state=None
    ) -> Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        # TODO: 临时方案，发现确实是这里导致了报错

        actions = actions.to(dtype=torch.float32)
        actions_for_fast = actions_for_fast.to(dtype=torch.float32)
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
            images, img_masks, lang_tokens, lang_input_masks, lang_ar_masks, lang_token_type_mask
        )

        batch_size = vlm_embs.shape[0]
        # TODO: 不应该直接concat，vlm会参考无效的EOS token，而EOS token的输出是没有监督的
        vlm_embs = torch.cat([vlm_embs, self.cls_token.expand(batch_size, -1, -1)], dim=1)
        vlm_pad_masks = torch.cat([vlm_pad_masks, torch.ones(batch_size, 1, dtype=torch.bool, device=vlm_pad_masks.device)], dim=1)
        vlm_att_masks = torch.cat([vlm_att_masks, torch.ones(batch_size, 1, dtype=torch.bool, device=vlm_att_masks.device)], dim=1)
        vlm_token_type_masks = torch.cat(
            [vlm_token_type_masks, torch.full((batch_size, 1), fill_value=5, dtype=torch.int, device=vlm_token_type_masks.device)],
            dim=1,
        )

        # slow system
        pad_masks = vlm_pad_masks
        att_masks = vlm_att_masks
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        ## 消融：cls token不与fast tokens交互
        # src_types = vlm_token_type_masks[:, :, None]
        # tgt_types = vlm_token_type_masks[:, None, :]
        # ### cls token won't attention to fast tokens ###
        # expert_to_fast_bbox_mask = ~((src_types == 5) & (tgt_types == 2))
        # att_2d_masks = att_2d_masks & expert_to_fast_bbox_mask
        #######

        vlm_output, _ = self.paligemma_with_expert.forward(
            model_type=0,
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=vlm_embs,
            use_cache=False,
            fill_kv_cache=False,
            isolated_training=self.config.isolated_training,
        )
        # vlm_output: (batch_size, seq_len, hidden_size)

        # fast system
        bridge_token = vlm_output[:, -1, :]  # (batch_size, 1, hidden_size)
        bridge_token = bridge_token.to(dtype=torch.float32)
        bridge_token = self.bridge_proj(bridge_token)
        bridge_token = bridge_token.to(dtype=torch.bfloat16)
        expert_embs, expert_pad_masks, expert_att_masks = self.embed_expert_inputs(images_for_fast, state_for_fast, bridge_token, x_t, time, delta_state)
        pad_masks = expert_pad_masks
        att_masks = expert_att_masks
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        expert_out, _ = self.paligemma_with_expert.forward(
            model_type=1,
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=expert_embs,
            use_cache=False,
            fill_kv_cache=False,
            isolated_training=self.config.isolated_training,
        )

        #### caculate vlm_loss = bbox_loss + action_loss ####
        targets = F.one_hot(
            lang_tokens[:, 1:],
            num_classes=self.paligemma_with_expert.paligemma.config.text_config.vocab_size)
        # each token predict next token,so skip last token's output and cls_token
        pre_vlm_logits = vlm_output[:,  :-2, :]
        # only decode target tokens to save memory
        vlm_logits = self.paligemma_with_expert.decode_language_tokens(pre_vlm_logits[:, -targets.shape[1]:, :])
        vlm_logp = F.log_softmax(vlm_logits, dim=-1)
        vlm_loss_mask = lang_loss_masks[:, 1:]  # match with targets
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

        return dict(vlm_ar_loss=vlm_ar_loss, expert_loss=expert_loss)

    # auto-regressive inference for VLM
    def predict_fast_action_tokens(
            self, images, img_masks, lang_tokens, lang_input_masks, lang_ar_masks, lang_token_type_mask
        ):
        # 应该只包含prefix tokens
        vlm_embs, vlm_pad_masks, vlm_att_masks, vlm_token_type_masks = self.embed_vlm_inputs(
            images, img_masks, lang_tokens, lang_input_masks, lang_ar_masks, lang_token_type_mask, autoregressive=True
        )
        
        batch_size = vlm_embs.shape[0]
        assert batch_size == 1, "Only support batch size 1 for inference"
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

        prefix_position_ids = torch.cumsum(vlm_pad_masks, dim=1) - 1

        # TODO: position_ids和use_cache不能同时使用
        # output token ids
        output_tokens = self.paligemma_with_expert.paligemma.generate(
            input_ids=None,
            attention_mask=vlm_pad_masks, # 指定哪些地方是有效输入
            # position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=vlm_embs,
            use_cache=True,
            max_new_tokens=self.config.max_decoding_steps,
            do_sample=False,
            num_beams=1,
        )
        
        return output_tokens
    
    def embed_suffix(self, noisy_actions, timestep, device, dtype):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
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
        att_masks += [1] + ([0] * (self.config.chunk_size_fast - 1))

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
    
    # def sample_actions_wo_fast_tokens(
    #         self, images, img_masks, images_for_fast, img_masks_for_fast, lang_tokens, lang_input_masks, lang_ar_masks,
    #     lang_loss_masks, lang_token_type_mask, state, state_for_fast, noise=None
    #     ) -> Tensor:
    #     """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
    #     bsize = state.shape[0]
    #     device = state.device

    #     if noise is None:
    #         actions_shape = (bsize, self.config.chunk_size_fast, self.config.max_action_dim)
    #         noise = self.sample_noise(actions_shape, device)

    #     import time
    #     slow_begin = time.time()

    #     vlm_embs, vlm_pad_masks, vlm_att_masks, vlm_token_type_masks = self.embed_vlm_inputs(
    #         images, img_masks, lang_tokens, lang_input_masks, lang_ar_masks, lang_token_type_mask,
    #     )

    #     # shift_vlm_embs = []
    #     # shift_vlm_pad_masks = []
    #     # shift_vlm_att_masks = []
    #     # for vlm_embs_, vlm_pad_masks_, vlm_att_masks_ in zip(vlm_embs, vlm_pad_masks, vlm_att_masks):
    #     #     # 对每个样本进行左对齐
    #     #     vlm_embs_, vlm_pad_masks_, vlm_att_masks_ = left_to_right_align_single(
    #     #         vlm_embs_, vlm_pad_masks_, vlm_att_masks_
    #     #     )
    #     #     # 更新vlm_embs, vlm_pad_masks, vlm_att_masks
    #     #     shift_vlm_embs.append(vlm_embs_)
    #     #     shift_vlm_pad_masks.append(vlm_pad_masks_)
    #     #     shift_vlm_att_masks.append(vlm_att_masks_)

    #     # import ipdb; ipdb.set_trace()

    #     # vlm_embs = torch.stack(vlm_embs, dim=0)
    #     # vlm_pad_masks = torch.stack(vlm_pad_masks, dim=0)
    #     # vlm_att_masks = torch.stack(vlm_att_masks, dim=0)
        
    #     emded_dim = vlm_embs.shape[-1]
    #     # vlm_embs = torch.cat([vlm_embs, self.cls_token.expand(bsize, -1, -1).to(vlm_embs.dtype) / emded_dim**0.5], dim=1)
    #     vlm_embs = torch.cat([vlm_embs, self.cls_token.expand(bsize, -1, -1)], dim=1)
    #     vlm_pad_masks = torch.cat([vlm_pad_masks, torch.ones(bsize, 1, dtype=torch.bool, device=vlm_pad_masks.device)], dim=1)
    #     vlm_att_masks = torch.cat([vlm_att_masks, torch.ones(bsize, 1, dtype=torch.bool, device=vlm_att_masks.device)], dim=1)
        
    #     pad_masks = vlm_pad_masks
    #     att_masks = vlm_att_masks
    #     att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
    #     position_ids = torch.cumsum(pad_masks, dim=1) - 1

    #     vlm_output, _ = self.paligemma_with_expert.forward(
    #         model_type=0,
    #         attention_mask=att_2d_masks,
    #         position_ids=position_ids,
    #         past_key_values=None,
    #         inputs_embeds=vlm_embs,
    #         use_cache=False,
    #         fill_kv_cache=False,
    #         isolated_training=self.config.isolated_training,
    #     )

    #     # import ipdb; ipdb.set_trace()

    #     bridge_token = vlm_output[:, -1, :]  # (batch_size, 1, hidden_size)
    #     bridge_token = bridge_token[:, None, :]
    #     bridge_token = bridge_token.to(dtype=torch.float32)
    #     bridge_token = self.bridge_proj(bridge_token)
    #     bridge_token = bridge_token.to(dtype=torch.bfloat16)

    #     slow_end = time.time()
    #     print(f"Slow system forward time: {slow_end - slow_begin:.4f} seconds")

    #     prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_expert_inputs_prefix(
    #         images_for_fast, state_for_fast, bridge_token
    #     )
    #     prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    #     prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

    #     _, past_key_values = self.paligemma_with_expert.forward(
    #         model_type=1,
    #         attention_mask=prefix_att_2d_masks,
    #         position_ids=prefix_position_ids,
    #         past_key_values=None,
    #         inputs_embeds=prefix_embs,
    #         # use_cache=self.config.use_cache,
    #         use_cache=True,
    #         fill_kv_cache=True,
    #     )

    #     dt = -1.0 / self.config.num_steps
    #     dt = torch.tensor(dt, dtype=torch.float32, device=device)
        
    #     denoise_begin = time.time()

    #     x_t = noise
    #     time_step = torch.tensor(1.0, dtype=torch.float32, device=device)
    #     while time_step >= -dt / 2:
    #         expanded_time = time_step.expand(bsize)
    #         v_t = self.denoise_step(
    #             prefix_pad_masks,
    #             past_key_values,
    #             x_t,    
    #             expanded_time,
    #         )
    #         x_t += dt * v_t
    #         time_step += dt

    #     return x_t

    # def sample_actions_wo_fast_tokens_2(
    #         self, images, img_masks, images_for_fast, img_masks_for_fast, lang_tokens, lang_input_masks, lang_ar_masks,
    #     lang_loss_masks, lang_token_type_mask, state, state_for_fast, noise=None
    #     ) -> Tensor:
    #     """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
    #     bsize = state.shape[0]
    #     device = state.device

    #     if noise is None:
    #         actions_shape = (bsize, self.config.chunk_size_fast, self.config.max_action_dim)
    #         noise = self.sample_noise(actions_shape, device)

    #     import time
    #     slow_begin = time.time()


    #     #####################################################################

    #     vlm_embs, vlm_pad_masks, vlm_att_masks, vlm_token_type_masks = self.embed_vlm_inputs(
    #         images, img_masks, lang_tokens, lang_input_masks, lang_ar_masks, lang_token_type_mask, autoregressive=True
    #     )

    #     shift_vlm_embs = []
    #     shift_vlm_pad_masks = []
    #     shift_vlm_att_masks = []
    #     for vlm_embs_, vlm_pad_masks_, vlm_att_masks_ in zip(vlm_embs, vlm_pad_masks, vlm_att_masks):
    #         # 对每个样本进行左对齐
    #         vlm_embs_, vlm_pad_masks_, vlm_att_masks_ = left_to_right_align_single(
    #             vlm_embs_, vlm_pad_masks_, vlm_att_masks_
    #         )
    #         # 更新vlm_embs, vlm_pad_masks, vlm_att_masks
    #         shift_vlm_embs.append(vlm_embs_)
    #         shift_vlm_pad_masks.append(vlm_pad_masks_)
    #         shift_vlm_att_masks.append(vlm_att_masks_)


    #     vlm_embs = torch.stack(shift_vlm_embs, dim=0)
    #     vlm_pad_masks = torch.stack(shift_vlm_pad_masks, dim=0)
    #     vlm_att_masks = torch.stack(shift_vlm_att_masks, dim=0)
    #     emded_dim = vlm_embs.shape[-1]

    #     model = self.paligemma_with_expert.paligemma
    #     tokenizer = self.language_tokenizer
    #     max_length = self.config.max_decoding_steps
    #     embed_tokens = model.get_decoder().embed_tokens

    #     past_key_values = None
    #     attention_mask = vlm_pad_masks
    #     end_act = False
    #     bridge_token = None

    #     dtype = vlm_embs.dtype
    #     device = vlm_embs.device

    #     fast_tokens = []

    #     for step in range(max_length):
    #         current_embeds = vlm_embs if step == 0 else next_token_embeds

    #         outputs = model(
    #             inputs_embeds=current_embeds,
    #             attention_mask=attention_mask,
    #             past_key_values=past_key_values,
    #             use_cache=True,
    #             output_hidden_states=True
    #         )

    #         current_kv_cache = outputs.past_key_values

    #         next_token_logits = outputs.logits[:, -1, :]
    #         next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

    #         if end_act:
    #             break

    #         if (next_token == tokenizer.eos_token_id).all():
    #             end_act = True

    #         fast_tokens.append(next_token[0].item())

    #         next_token_embeds = embed_tokens(next_token)

    #         if not end_act:
    #             attention_mask = torch.cat([attention_mask, torch.ones(1, 1, device=device, dtype=dtype)], dim=1)
    #         else:
    #             cls_token_embeds = self.cls_token.expand(bsize, -1, -1).to(dtype=dtype) / emded_dim**0.5
    #             # cls_token_embeds = self.cls_token.expand(bsize, -1, -1).to(dtype=dtype)
    #             next_token_embeds = torch.cat([next_token_embeds, cls_token_embeds], dim=1)
    #             attention_mask = torch.cat([attention_mask, torch.ones(1, 2, device=device, dtype=dtype)], dim=1)

    #         past_key_values = current_kv_cache
    #     #####################################################################

    #     vlm_embs, vlm_pad_masks, vlm_att_masks, vlm_token_type_masks = self.embed_vlm_inputs(
    #         images, img_masks, lang_tokens, lang_input_masks, lang_ar_masks, lang_token_type_mask,
    #     )

    #     vlm_embs = torch.cat([vlm_embs, self.cls_token.expand(bsize, -1, -1)], dim=1)
    #     vlm_pad_masks = torch.cat([vlm_pad_masks, torch.ones(bsize, 1, dtype=torch.bool, device=vlm_pad_masks.device)], dim=1)
    #     vlm_att_masks = torch.cat([vlm_att_masks, torch.ones(bsize, 1, dtype=torch.bool, device=vlm_att_masks.device)], dim=1)
        
    #     pad_masks = vlm_pad_masks
    #     att_masks = vlm_att_masks
    #     att_2d_masks = make_att_2d_masks(pad_masks, att_masks)

    #     cls_token_ids = torch.cumsum(attention_mask.to(torch.bool), dim=1) - 1
    #     position_ids = torch.cumsum(vlm_pad_masks, dim=1) - 1
    #     position_ids[0, -1] = cls_token_ids[0, -1]

    #     vlm_output, _ = self.paligemma_with_expert.forward(
    #         model_type=0,
    #         attention_mask=att_2d_masks,
    #         position_ids=position_ids,
    #         past_key_values=None,
    #         inputs_embeds=vlm_embs,
    #         use_cache=False,
    #         fill_kv_cache=False,
    #         isolated_training=self.config.isolated_training,
    #     )

    #     # import ipdb; ipdb.set_trace()

    #     bridge_token = vlm_output[:, -1, :]  # (batch_size, 1, hidden_size)
    #     bridge_token = bridge_token[:, None, :]
    #     bridge_token = bridge_token.to(dtype=torch.float32)
    #     bridge_token = self.bridge_proj(bridge_token)
    #     bridge_token = bridge_token.to(dtype=torch.bfloat16)

    #     slow_end = time.time()
    #     print(f"Slow system forward time: {slow_end - slow_begin:.4f} seconds")

    #     prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_expert_inputs_prefix(
    #         images_for_fast, state_for_fast, bridge_token
    #     )
    #     prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    #     prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

    #     _, past_key_values = self.paligemma_with_expert.forward(
    #         model_type=1,
    #         attention_mask=prefix_att_2d_masks,
    #         position_ids=prefix_position_ids,
    #         past_key_values=None,
    #         inputs_embeds=prefix_embs,
    #         # use_cache=self.config.use_cache,
    #         use_cache=True,
    #         fill_kv_cache=True,
    #     )

    #     dt = -1.0 / self.config.num_steps
    #     dt = torch.tensor(dt, dtype=torch.float32, device=device)
        
    #     denoise_begin = time.time()

    #     x_t = noise
    #     time_step = torch.tensor(1.0, dtype=torch.float32, device=device)
    #     while time_step >= -dt / 2:
    #         expanded_time = time_step.expand(bsize)
    #         v_t = self.denoise_step(
    #             prefix_pad_masks,
    #             past_key_values,
    #             x_t,    
    #             expanded_time,
    #         )
    #         x_t += dt * v_t
    #         time_step += dt

    #     fast_end = time.time()
    #     print(f"Fast system forward time: {fast_end - slow_end:.4f} seconds")
    #     print(f"Denoise forward time: {fast_end - denoise_begin:.4f} seconds")

    #     return x_t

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
        self.language_tokenizer = AutoTokenizer.from_pretrained("google/paligemma-3b-mix-224", local_files_only=False)
        self.processor = PaliGemmaProcessor.from_pretrained("google/paligemma-3b-mix-224", local_files_only=False)
    
        self.model = PI05(config)
        
        ## compile 提高推理速度
        self.model.sample_actions = torch.compile(self.model.sample_actions)

        self.tokenizer = Pi05Tokenizer(max_len=self.config.tokenizer_max_length, fast_tokenizer_path=self.config.fast_tokenizer_path)

        self.expert_loss_weight = self.config.expert_loss_weight




    def _act_tokens_to_paligemma_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        out = self.language_tokenizer.vocab_size - 1 - self.config.fast_skip_tokens - tokens
        return out
    
    def extract_fast_actions(self, tokens: torch.Tensor, action_horizon: int, action_dim: int) -> torch.Tensor:
        """
        Extracts actions from predicted output tokens using the FAST model.

        Args:
            tokens (torch.Tensor): The input tensor of tokenized outputs.
            action_horizon (int): The number of timesteps for actions.
            action_dim (int): The dimensionality of each action.

        Returns:
            torch.Tensor: The extracted actions as a tensor of shape (action_horizon, action_dim).
        """
        if not isinstance(tokens, torch.Tensor):
            tokens = torch.tensor(tokens)
        # Decode predicted output tokens
        decoded_tokens = self.language_tokenizer.batch_decode(tokens, skip_special_tokens=True)
        decoded_tokens = [''.join(decoded_tokens)]
        
        if type(self.tokenizer.fast_tokenizer_path) is str:
            cleaned_tokens = [
                tokens_sequence.split("Action: ")[1].strip().strip()
                for tokens_sequence in decoded_tokens
            ]
            raw_action_tokens = [
            self.processor.tokenizer.encode(sample_tokens, return_tensors="pt", padding=False)
            for sample_tokens in cleaned_tokens
            ]
            action_tokens_list = [
                self._act_tokens_to_paligemma_tokens(raw_action_token) for raw_action_token in raw_action_tokens
            ]
            # returns the tensor of decoded actions per sample in a list
            decoded_actions = [
                torch.tensor(data=self.tokenizer._fast_tokenizer.decode(
                    action_tokens.tolist(), time_horizon=action_horizon, action_dim=action_dim
                )[0], device=tokens.device)
                for action_tokens in action_tokens_list
            ]
        else:
            pattern = r"Action:(.*?)\[right\](.*?)\[left\](.*?)\[toso\]"
            cleaned_tokens = [
                re.search(pattern, tokens_sequence).groups()
                for tokens_sequence in decoded_tokens
            ]

            raw_action_tokens = []
            for token_list in cleaned_tokens:
                raw_action_tokens.append([self.processor.tokenizer.encode(sample_tokens.strip(), return_tensors="pt", padding=False) for sample_tokens in token_list])

            action_tokens_list = []
            for token_list in raw_action_tokens:
                action_tokens_list.append([self._act_tokens_to_paligemma_tokens(tokens=raw_action_token) for raw_action_token in token_list])

            decoded_actions = []
            action_dim_list = [10, 10, 9]  # TODO: 这里目前是按照right、left和toso写死的
            for token_list in action_tokens_list:
                _actions = torch.cat([
                    torch.tensor(data=self.tokenizer._fast_tokenizer[idx].decode(  # 注意这里是按照顺序获取tokenizer
                        token_list[idx].tolist(), time_horizon=action_horizon, action_dim=action_dim_list[idx]
                    )[0], device=tokens.device)
                    for idx in range(2, -1, -1)  # 直接反向，顺序 toso left right
                ], dim = -1)
                _actions = torch.cat([_actions, torch.zeros([_actions.shape[0], action_dim - _actions.shape[1]], device=tokens.device)], dim=-1)
                decoded_actions.append(_actions)

        return torch.stack(
            decoded_actions,
            dim=0,
        )
    
    def predict_fast_tokens(self, batch: dict[str, Tensor]):
        img_dict = batch["image"]
        # 将图像从[-1,1]转换到[0,255]
        for key in img_dict:
            img_dict[key] = (img_dict[key] + 1.0) / 2.0 * 255.0
            img_dict[key] = img_dict[key].to(torch.uint8)
        batch_size = img_dict["base_0_rgb"].shape[0]
        img_list = [
            [img_dict[key][i] for key in img_dict.keys()]
            for i in range(batch_size)
        ]
        num_images = len(img_list[0])

        state = batch[constants.OBS_ROBOT]
        bins = torch.linspace(-1, 1, 257, device=state.device)[:-1]
        discretized_state = torch.bucketize(state, bins, right=True) - 1
        state_strs = []
        for disc in discretized_state:
            state_str = " ".join(str(val.item()) for val in disc)
            state_strs.append(state_str)
        bos_token = self.processor.tokenizer.bos_token
        text_list = [
            IMAGE_TOKEN*num_images + bos_token + f"Task: {prompt}, State: {st_str};"
            for prompt, st_str in zip(batch["prompt"], state_strs)
        ]
        print("text_list", text_list)
        inputs = self.processor(
            images=img_list, text=text_list, return_tensors="pt", padding=True
        )
        inputs = inputs.to(device=state.device)
        prefix_len = inputs["input_ids"].shape[1]
        output_tokens = self.model.paligemma_with_expert.paligemma.generate(
            **inputs,
            max_new_tokens=self.config.max_decoding_steps,
            do_sample=False,
            num_beams=1,
        )
        # 只解码生成的动作tokens
        return output_tokens[:, prefix_len:]

    @torch.no_grad
    def select_action(self, batch: dict[str, Tensor], noise: Tensor | None = None, use_fast=False) -> Tensor:
        """Select a single action given environment observations.

        This method wraps `select_actions` in order to return one action at a time for execution in the
        environment. It works by managing the actions in a queue and only calling `select_actions` when the
        queue is empty.
        """
        self.eval()

        if self.config.adapt_to_pi_aloha:
            batch[constants.OBS_ROBOT] = self._pi_aloha_decode_state(batch[constants.OBS_ROBOT])

        # Action queue logic for chunk_size > 1. When the action_queue is depleted, populate it by
        # querying the policy.
        images, img_masks = self.prepare_images(batch["image"])
        state = batch[constants.OBS_ROBOT]

        if use_fast:
            images_for_fast, img_masks_for_fast = images, img_masks
            state_for_fast = state
        else:
            images_for_fast, img_masks_for_fast = self.prepare_images(batch["image_for_fast"])
            state_for_fast = batch[constants.OBS_ROBOT + '_for_fast']

        delta_state = None
        if self.config.use_delta_state:
            delta_state = batch["delta_state"]
            print(f"use detla_state: {delta_state}")

        lang_tokens, lang_input_masks, lang_ar_masks, lang_loss_masks, lang_token_type_mask = \
            self.prepare_language(batch)

        if not use_fast:
            pred_actions = self.model.sample_actions(
                images, img_masks, images_for_fast, img_masks_for_fast, lang_tokens, lang_input_masks, lang_ar_masks,
                lang_loss_masks, lang_token_type_mask, state, state_for_fast, noise, delta_state
                )
        else:
            fast_action_tokens = self.model.sample_actions(
                images, img_masks, images_for_fast, img_masks_for_fast, lang_tokens, lang_input_masks, lang_ar_masks,
                lang_loss_masks, lang_token_type_mask, state, state_for_fast, noise, delta_state, use_fast=use_fast
                )
            pred_actions = self.extract_fast_actions(fast_action_tokens, self.config.chunk_size, self.config.max_action_dim)
        
        return pred_actions
    

    # batch keys: tokenized_prompt, tokenized_prompt_mask, token_ar_mask, token_loss_mask
    def prepare_language(self, batch):
        return batch["tokenized_prompt"], batch["tokenized_prompt_mask"], batch["token_ar_mask"], batch["token_loss_mask"], batch["token_type_mask"]
    
    def forward(
        self,
        images: torch.Tensor,
        img_masks: torch.BoolTensor,
        images_for_fast: torch.Tensor,
        img_masks_for_fast: torch.BoolTensor,
        batch: dict[str, Tensor], noise=None, time=None):
        # images, img_masks = self.prepare_images(batch, train=True)

        images_for_fast, img_masks_for_fast = self.prepare_images(batch["image_for_fast"], train=self.config.apply_image_augmentation)
        state = batch[constants.OBS_ROBOT]
        state_for_fast = batch[constants.OBS_ROBOT + '_for_fast']
        
        delta_state = None
        if self.config.use_delta_state:
            delta_state = batch["delta_state"]

        lang_tokens, lang_input_masks, lang_ar_masks, lang_loss_masks, lang_token_type_mask \
            = self.prepare_language(batch)
        actions = batch[constants.ACTION]
        actions_for_fast = batch[constants.ACTION + '_for_fast']

        actions_is_pad = batch.get("actions_is_pad")

        loss_dict = self.model.forward(
            images, img_masks, images_for_fast, img_masks_for_fast, lang_tokens, lang_input_masks, lang_ar_masks,
            lang_loss_masks, lang_token_type_mask, state, state_for_fast, actions, actions_for_fast, noise, time, delta_state)

        vlm_ar_loss, expert_loss = loss_dict["vlm_ar_loss"], loss_dict["expert_loss"]

        if actions_is_pad is not None:
            in_episode_bound = ~actions_is_pad
            expert_loss = expert_loss * in_episode_bound.unsqueeze(-1)

        # mask samples without actions
        expert_loss = expert_loss[:, :, : self.config.max_action_dim] * batch["actions_mask"].view(-1, 1, 1)
        vlm_ar_loss = vlm_ar_loss * batch["actions_mask"].view(-1, 1)
        #average loss over batch
        expert_loss = expert_loss.mean()
        vlm_ar_loss = vlm_ar_loss.mean()

        total_loss = vlm_ar_loss + self.expert_loss_weight * expert_loss
        loss_dict = {
            "vlm_act_loss": vlm_ar_loss.item(),
            "action_loss": expert_loss.item(),
            "total_loss": total_loss.item(),
        }

        return total_loss, loss_dict
        
