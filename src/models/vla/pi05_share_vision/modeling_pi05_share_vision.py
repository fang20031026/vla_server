import logging
import math
from pathlib import Path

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

from contextlib import nullcontext

# [SV] 对比 loss 直接复用 stage-1 的实现，不复制。
# [推理侧补丁] info_nce 仅训练时需要（对比 loss），推理时用不到
try:
    from src.models.va.siglip_qfae.modeling_siglip_qfae import info_nce
except ImportError:
    info_nce = None  # 推理环境没有训练仓库的依赖，占位避免后续 NameError

from .configuration_pi05_share_vision import Pi05ShareVisionConfig
from .base_displacement_embedding import BaseDisplacementEmbedding
# [推理侧补丁] encoders 仅训练时需要（joint 模式自己编码），推理时用外部 latents 不构建
# from .encoders import build_latent_encoder
from transformers import PreTrainedModel

module_logger = logging.getLogger(__name__)

_VISION_TOWER_STATE_PREFIX = (
    "paligemma_with_expert.paligemma.model.vision_tower."
)


def _state_dict_without_frozen_vision_tower(state_dict):
    """Return the encoder-only save payload, retaining every non-tower tensor."""
    return {
        key: value
        for key, value in state_dict.items()
        if not key.startswith(_VISION_TOWER_STATE_PREFIX)
    }


def _load_prefixed_safetensors(checkpoint: Path, state_prefix: str):
    """Load one complete prefixed component from a local HF safetensors dir."""
    from safetensors import safe_open

    checkpoint = Path(checkpoint)
    unsharded = checkpoint / "model.safetensors"
    shards = [unsharded] if unsharded.is_file() else sorted(
        checkpoint.glob("model-*.safetensors")
    )
    if not shards:
        raise FileNotFoundError(
            f"No model safetensors found under {checkpoint}"
        )

    state = {}
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if not key.startswith(state_prefix):
                    continue
                short_key = key[len(state_prefix):]
                if short_key in state:
                    raise RuntimeError(
                        f"Duplicate tensor {key!r} while reading {checkpoint}"
                    )
                state[short_key] = handle.get_tensor(key)
    if not state:
        raise RuntimeError(
            f"Checkpoint {checkpoint} contains no {state_prefix}* tensors"
        )
    return state


def _local_checkpoint_contains_prefix(checkpoint: Path, state_prefix: str):
    """Return prefix presence for a local checkpoint, or None if not inspectable."""
    from safetensors import safe_open

    checkpoint = Path(checkpoint)
    unsharded = checkpoint / "model.safetensors"
    shards = [unsharded] if unsharded.is_file() else sorted(
        checkpoint.glob("model-*.safetensors")
    )
    if not shards:
        return None
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as handle:
            if any(key.startswith(state_prefix) for key in handle.keys()):
                return True
    return False


# ======================================================================
# 本文件是 src/models/vla/pi05/modeling_pi05.py 的独立副本（不继承），
# 在其上直接改造：额外吃一路外部视角，**在模型内**编码，与 pi0.5 联合训练。
#
# 与离线方案（src/models/vla/pi05_qfae/）的区别：那一份的 latent 由外部管线预先
# 算好、随 parquet 分发；本文件的编码器在模型里，所以 latent 能反传、能吃数据增强。
#
# 与原生 pi0.5 的全部差异，都用 `# [SV]` 标出，方便和原文件做 diff：
#   1. __init__                —— 建可插拔编码器；latent_proj / latent_pre_norm；
#                                 去掉 predict_actions 上的 torch.compile
#   2. set_requires_grad       —— vision tower 硬编码冻结；train_mode 三档
#   3. 三个 _init/_load 辅助   —— 拷贝式 projector 的权重播种与时序修正
#   4. _encode_external_view   —— **本次改造的核心**：共享冻结 tower 抽特征 ->
#                                 编码 -> 条件性 decode / 对比
#   5. _extract_siglip_feats   —— 走 vision_tower 拿 projector 之前的 1152 维特征
#   6. _project_latents        —— latent_dim -> paligemma width 的投影
#   7. _latent_pad_mask        —— 整块 dropout，走 pad_mask 通道
#   8. embed_prefix            —— 多两个入参，把 latent 切进语言块之前
#   9. forward                 —— 先编码；按 train_mode 三分支组合 loss
#  10. predict_actions         —— 先编码；不需要 decoder / 对比分支
# 其余部分（PaliGemmaWithExpertModel、掩码工具、flow matching、AR loss）
# 与原文件逐行一致。
# ======================================================================

@dataclass
class PI05_VLAOutput(ModelOutput):
    """
    Output class for PI0.5 Vision-Language-Action model.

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


class Pi05ShareVisionModel(PreTrainedModel):
    """pi0.5 + 一路在线编码的外部视角，共享 vision tower，联合训练。

    数据侧约定：
        ``images`` 列表里第 ``external_camera_index``（默认 3）路是外部视角。
        开启对比分支时，那一路是 ``[view0, view1]`` 两个增强视图；
        否则是单个张量。前三路是 pi0.5 原生的本体相机。

    模型侧四步：
        1. 外部视角的图像过 pi0.5 **自己那个** SigLIP vision tower 抽 patch 特征
           （共享，永久冻结）；
        2. 可插拔的 latent 编码器把特征压成 M 个 token；
        3. 投影到 PaliGemma 宽度（2048），切进 prefix —— 位置在原生相机 patch
           之后、语言 token 之前；
        4. 按 ``train_mode`` 组合 loss。

    **三种训练模式**（config.train_mode）：
        joint        —— VLA 与编码器都训，loss = fm + ar + recon + contrastive
        encoder_only —— **VLA 连前向都不跑**，loss = recon + contrastive。
                        这是 stage-1 的精确复现，省掉双塔 Gemma 的全部开销。
        vla_only     —— 编码器冻结且**整段跳过 decoder 与对比分支**，
                        loss = fm + ar。等价于在线版的"预编码 latent"。

    关键设计：``M`` 从编码器输出的 shape 现读，**从不写进 config**。
    所以换一个压缩率不同的编码器不需要改配置，也不需要重建 checkpoint。
    """
    config_class = Pi05ShareVisionConfig  # [SV] 本目录的 config
    supports_gradient_checkpointing = True

    _supports_flash_attn_2 = True
    _supports_sdpa = True

    _can_compile_fullgraph = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    
    def __init__(
        self,
        config: Pi05ShareVisionConfig
    ):
        super().__init__(config)
        self.config = config
        # Set by _load_from_state_dict while HF pours checkpoint tensors into the
        # freshly constructed module. They distinguish a full checkpoint from an
        # encoder_only checkpoint whose frozen tower was deliberately omitted.
        self._latent_proj_was_loaded = False
        self._latent_encoder_was_loaded = False
        self._vision_tower_was_loaded = False

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            config.paligemma_config,
            config.action_expert_config,
            use_adarms=[False, True],
        )

        self.action_in_proj = nn.Linear(32, config.action_expert_config.width)
        self.action_out_proj = nn.Linear(config.action_expert_config.width, 32)

        self.time_mlp_in = nn.Linear(config.action_expert_config.width, config.action_expert_config.width)
        self.time_mlp_out = nn.Linear(config.action_expert_config.width, config.action_expert_config.width)
        
        # [SV] ---- 新增：在线 latent 编码器 ----
        # 训练模式。三种取值的语义见 config 里的注释。这里先存成属性，
        # 下面几处分支都读它。
        self.train_mode = config.train_mode

        # 可插拔编码器。config 只给一个注册名 + 一个 kwargs 字典，本模型不解释
        # kwargs 的内容 —— 换压缩方案时只需改 yaml，modeling 一行不动。
        # [推理侧补丁] 推理时如果总是传 qfae_latents，encoder 永远不会被调用，
        # 延迟构建避免加载训练侧依赖。第一次调 _encode_external_view 时才构建。
        self.latent_encoder = None
        self._latent_encoder_config = (config.latent_encoder_type, config.latent_encoder_kwargs)

        # latent 宽度**从编码器读**，不从 config 读。这是"可插拔"的关键一环：
        # 换一个输出宽度不同的编码器，投影层自动跟着变。
        # [推理侧补丁] encoder 延迟构建，先从 config 读 latent_dim（训练时已写入）
        latent_dim = config.latent_encoder_kwargs.get("latent_dim", 1152)

        # PaliGemma 主塔（prefix 塔）的隐藏维度，pi0.5 里是 2048。
        # 这是 latent 投影的目标宽度：投完才能和图像 / 语言 token 拼成一条序列。
        width = config.paligemma_config.width

        # 可选的前置 LayerNorm。默认关闭 —— QFAE 编码器的输出本来就是末尾
        # LayerNorm 的结果，再归一化一次多半冗余。留这个开关是为了：换成别的
        # 编码器后输出尺度未必还落在同一量级，届时可以打开做校正而不用改代码。
        self.latent_pre_norm = (
            nn.LayerNorm(latent_dim) if config.latent_pre_norm else None
        )

        if config.latent_projector_mode == "share_projector":
            # 共享模式：不新建任何参数，直接复用原生的 multi_modal_projector。
            # None 是哨兵值，`_project_latents` 靠它在调用时分派到原生 projector。
            # 代价：latent 的梯度会同时改动原生图像通路的投影，baseline 不再干净。
            self.latent_proj = None
        else:
            # copy_projector / random 都需要一个独立 Linear。
            # 独立的好处：原生通路的计算图与 baseline 逐比特一致，
            # 掉点只可能来自 latent 本身，对比实验的结论才干净。
            self.latent_proj = nn.Linear(latent_dim, width)
            if config.latent_projector_mode == "copy_projector":
                # 用预训练的图像 projector 权重播种，详见该方法 docstring
                self._init_proj_from_multimodal_projector()

        # [SV] dropout 之后实际保留的样本比例，供 extra_metrics 记日志。
        # 必须在这里先初始化，否则第一次读会 AttributeError。
        self._latent_keep_frac = None

        # [SV] 对比分支是否启用。权重为 0 时**不跑**第二个增强视图的编码，
        # 省一半编码开销 —— 对比 loss 需要同一帧的两个 view。
        # vla_only 模式下编码器冻结，自监督 loss 一律不算。
        self.use_contrastive = (
            config.contrastive_loss_weight > 0.0 and config.train_mode != "vla_only"
        )
        # 重建同理。另外若编码器不支持重建（decode 返回 None），
        # _encode_external_view 里会再跳过一次 —— 那是编码器契约层面的判断。
        self.use_recon = (
            config.recon_loss_weight > 0.0 and config.train_mode != "vla_only"
        )

        # Base displacement embedding (4 tokens: self_dx, self_dy, peer_dx, peer_dy)
        if config.base_displacement_enabled:
            self.base_displacement_embedding = BaseDisplacementEmbedding(
                width=config.paligemma_config.width,
                hidden_dim=config.base_displacement_hidden_dim,
            )

        torch.set_float32_matmul_precision("high")
        # [推理侧补丁] 恢复 torch.compile（与 pi05_qfae 对齐）。
        # 训练侧关掉是因为多 checkpoint 实验时 M 可变会反复重编译，
        # 但推理侧单个 checkpoint 的 M 固定（joint ckpt M=48），compile 一次永久有效。
        # 首次推理慢（~30s），后续推理快（~100ms -> ~60ms）。
        self.predict_actions = torch.compile(self.predict_actions, mode="default")

        self.gradient_checkpointing = False

        msg = "transformers_replace is not installed correctly. Please install it with `pip install transformers==4.53.2` and `cp -r third_parts/transformers_replace/* your_conda_env/lib/python3.11/site-packages/transformers/`."
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

        self.post_init()

        # [SV] 载入 stage-A 训练好的编码器权重。
        # ⚠️ 这一次调用只对 **from_config** 路径有效（yaml 里 model_name_or_path
        # 填注册名的情形）。走 from_pretrained 时，base checkpoint 不含
        # latent_encoder.*，HF 会在灌权重阶段为这些参数重新分配存储，这里写进去
        # 的值会连着旧参数对象一起被丢弃 —— 所以 from_pretrained 里**又调了一次**，
        # 那才是带预训练主干时真正生效的那次。两处都留，缺一不可。
        # 必须在 post_init 之后：post_init 会做权重初始化，反了会被覆盖。
        # [推理侧补丁] encoder 延迟构建，加载也延迟到第一次需要时
        # self._maybe_load_latent_encoder_checkpoint()

        self.set_requires_grad()

    # [SV] 新增
    def _maybe_load_latent_encoder_checkpoint(self) -> None:
        """按 config.latent_encoder_checkpoint_path 载入 stage-A 编码器权重。

        为 None 时什么都不做（编码器保持随机初始化）。这对 encoder_only 从零训
        是合理的，但 vla_only / joint 都应该配上 —— 那两种模式的前提是"已经有一个
        训好的压缩器"，随机初始化的 latent 注进 prefix 只是噪声。
        所以这里对后两种模式留一条 warning，而不是静默通过。
        """
        path = getattr(self.config, "latent_encoder_checkpoint_path", None)
        if not path:
            if self.config.train_mode in ("vla_only", "joint"):
                module_logger.warning(
                    "train_mode='%s' but latent_encoder_checkpoint_path is not set -- "
                    "the latent encoder stays randomly initialized. That is almost "
                    "certainly not intended: both modes assume a trained compressor "
                    "from stage-A. Random latents spliced into the prefix are just "
                    "noise (and under vla_only they never improve, since the encoder "
                    "is frozen).",
                    self.config.train_mode,
                )
            return

        loader = getattr(self.latent_encoder, "load_stage1_weights", None)
        if not callable(loader):
            raise ValueError(
                f"latent_encoder_checkpoint_path is set but encoder "
                f"'{self.config.latent_encoder_type}' does not implement "
                "load_stage1_weights(). Either drop the config field or add that "
                "method to the encoder."
            )
        loader(path)

    def set_requires_grad(self):
        # [SV] vision tower **永久冻结**，不看 config.freeze_vision_encoder。
        # 理由：它现在被两条路共用（pi0.5 原生图像路 + 外部视角编码路），
        # 而两边本来都是冻的。硬编码冻结消掉了"两处配置对同一份参数持不同认知"
        # 这类静默错误 —— 例如一边以为它冻着、另一边在训它，编码器就会在一个
        # 不断漂移的特征分布上学重建，且不报错，只是 recon loss 迟迟不收敛。
        self.paligemma_with_expert.paligemma.model.vision_tower.eval()
        for params in self.paligemma_with_expert.paligemma.model.vision_tower.parameters():
            params.requires_grad = False

        if self.config.train_expert_only:
            self.paligemma_with_expert.paligemma.eval()
            for params in self.paligemma_with_expert.paligemma.parameters():
                params.requires_grad = False

        # [SV] train_mode 决定哪一半接收梯度。
        # 注意这里只管 requires_grad；"跳过前向计算"那部分在 forward 和
        # _encode_external_view 里 —— 两者缺一不可：光设 requires_grad=False
        # 仍然会白跑一遍 decoder 的前向。
        if self.config.train_mode == "vla_only":
            # 编码器冻结。推理侧独立 encoder 架构下 latent_encoder 可能为 None。
            if self.latent_encoder is not None:
                self.latent_encoder.eval()
                for params in self.latent_encoder.parameters():
                    params.requires_grad = False
        elif self.config.train_mode == "encoder_only":
            # 只训编码器：VLA 整个冻结。注意 VLA 在这个模式下**连前向都不跑**
            # （见 forward），所以这里设 requires_grad=False 主要是为了让
            # optimizer 不把它们收进参数组、也让 param count 的日志如实反映。
            for params in self.paligemma_with_expert.parameters():
                params.requires_grad = False
            for module in (
                self.action_in_proj, self.action_out_proj,
                self.time_mlp_in, self.time_mlp_out,
            ):
                for params in module.parameters():
                    params.requires_grad = False

        if self.config.freeze_latent_projector:
            for params in self.latent_parameters():
                params.requires_grad = False

    # ==================================================================
    # [SV] 以下 6 个方法全部是新增的，原生 pi0.5 里没有
    # ==================================================================
    def latent_parameters(self):
        """本改造新引入的全部参数（可能为空）。

        share_projector 模式下 latent_proj 是 None、latent_pre_norm 默认也是 None，
        此时这个生成器什么都不产出 —— 新参数量为 0，这是预期行为。
        """
        mods = [m for m in (self.latent_proj, self.latent_pre_norm) if m is not None]
        for m in mods:
            yield from m.parameters()

    @property
    def _native_projector(self) -> nn.Module:
        """原生的 SigLIP(1152) -> Gemma(2048) 图像投影层。

        属性路径很长，单独抽出来是因为下面三处都要用：
        拷权重、share 模式转发、形状校验。
        """
        return self.paligemma_with_expert.paligemma.model.multi_modal_projector

    def _init_proj_from_multimodal_projector(self) -> None:
        """用预训练的图像 projector 权重初始化 latent 投影。

        为什么能这么干：QFAE 的重建目标就是 SigLIP 的 ``last_hidden_state``，
        所以它的 latent 活在（或接近）同一个 1152 维空间里 —— 而预训练的
        ``multi_modal_projector`` 恰好就是被训练来把这个空间映射进 Gemma 嵌入
        空间的，形状正是 [2048, 1152]。拷过来之后，latent token 从第 0 步就落在
        与原生图像 token **同一子空间、同一尺度**上；换成随机初始化的话，激活
        量级可能差几个数量级，早期训练会被这一路带偏。

        注意这只是"同维度 + 训练目标相关"，**不等于同分布** —— 重建 loss 约束
        的是 decoder 的输出像 SigLIP，并不直接约束 latent 自身。这一条待实测；
        若差异大，这个初始化会退化成普通初始化（红利归零，但不会更糟）。
        """
        src = getattr(self._native_projector, "linear", None)

        # 两种情况放弃拷贝、保留随机初始化：
        #   1. 原生 projector 没有 .linear 子模块（上游换了实现）；
        #   2. 形状不匹配（编码器声明的 latent_dim 不是 1152）。
        # 选 warning 而不是 raise —— 拷不成只是丢掉一个初始化红利，训练本身
        # 仍然正确，不该因此让整个任务起不来。
        if src is None or tuple(src.weight.shape) != tuple(self.latent_proj.weight.shape):
            got = None if src is None else tuple(src.weight.shape)
            module_logger.warning(
                "latent_projector_mode='copy_projector' but multi_modal_projector.linear "
                "is unavailable or shape-mismatched (want %s, got %s); "
                "keeping random init.",
                tuple(self.latent_proj.weight.shape),
                got,
            )
            return

        # no_grad：这是初始化赋值，不该被 autograd 记录。
        # copy_ 是原地拷贝，保留 latent_proj.weight 自己的 dtype / device，
        # 不会让两个模块共享同一块显存 —— 这正是 copy 和 share 的区别所在。
        with torch.no_grad():
            self.latent_proj.weight.copy_(src.weight)
            if self.latent_proj.bias is not None:
                if src.bias is not None:
                    self.latent_proj.bias.copy_(src.bias)
                else:
                    # 原生 projector 无 bias 时把我们的 bias 归零，
                    # 这样整个仿射变换与原生逐值一致（否则多一个随机偏移）。
                    self.latent_proj.bias.zero_()

    def _post_load_init(self) -> None:
        """`from_pretrained` 之后重新播种一次拷贝式 projector。

        时序陷阱：``__init__`` 在权重加载**之前**执行。从一个纯 pi05 的
        checkpoint 恢复时，``latent_proj.*`` 是 missing key，会保持 __init__ 里
        拷来的值 —— 但那一刻被拷的 *源*（multi_modal_projector）还是随机的。
        所以必须在加载完之后再拷一次，这时源才是真正的预训练权重。
        """
        if (
            self.config.latent_projector_mode == "copy_projector"
            and self.latent_proj is not None
        ):
            self._init_proj_from_multimodal_projector()

    def _restore_frozen_vision_tower(self) -> None:
        """Restore the tower omitted from an encoder_only checkpoint."""
        source = getattr(
            self.config, "frozen_vision_tower_checkpoint_path", None
        )
        if not source:
            raise RuntimeError(
                "This checkpoint does not contain the frozen SigLIP vision tower, "
                "but config.frozen_vision_tower_checkpoint_path is missing. "
                "Load it through the original base model before resuming, or use "
                "a checkpoint produced by the updated encoder_only save logic."
            )
        source_path = Path(source).expanduser()
        tower_state = _load_prefixed_safetensors(
            source_path, _VISION_TOWER_STATE_PREFIX
        )
        tower = self.paligemma_with_expert.paligemma.model.vision_tower
        expected = set(tower.state_dict())
        found = set(tower_state)
        if expected != found:
            raise RuntimeError(
                "Frozen vision tower tensor mismatch while restoring from "
                f"{source_path}: missing={sorted(expected - found)[:5]}, "
                f"unexpected={sorted(found - expected)[:5]}"
            )
        tower.load_state_dict(tower_state, strict=True)
        self._vision_tower_was_loaded = True
        module_logger.info(
            "restored frozen vision tower from %s", source_path
        )

    def save_pretrained(self, save_directory, *args, **kwargs):
        """Apply mode-specific checkpoint packaging.

        encoder_only omits only the frozen SigLIP tower. joint first writes the
        normal full checkpoint, then exports all fine-tuned per-camera encoders
        into its qfae_encoder subdirectory.
        """
        if self.config.train_mode != "encoder_only":
            is_main_process = kwargs.get("is_main_process", True)
            result = super().save_pretrained(
                save_directory, *args, **kwargs
            )
            if self.config.train_mode == "joint" and is_main_process:
                # Lazy import avoids making the model module depend on the
                # precompute toolchain during construction or forward passes.
                from scripts.tools.export_qfae_encoder import (
                    export_qfae_encoder,
                )

                export_dir = Path(save_directory) / "qfae_encoder"
                export_qfae_encoder(
                    Path(save_directory), export_dir, overwrite=True
                )
                module_logger.info(
                    "automatically exported joint QFAE encoders to %s",
                    export_dir,
                )
            return result

        # Do not override state_dict() globally: optimizers, distributed
        # wrappers and BEMA still need the complete in-memory model. Filtering
        # here changes checkpoint files only.
        source = getattr(
            self.config, "frozen_vision_tower_checkpoint_path", None
        )
        if not source:
            raise RuntimeError(
                "Refusing to save an encoder_only checkpoint without "
                "config.frozen_vision_tower_checkpoint_path: the omitted frozen "
                "SigLIP tower would not be recoverable."
            )

        state_dict = kwargs.pop("state_dict", None)
        if state_dict is None:
            state_dict = self.state_dict()
        filtered = _state_dict_without_frozen_vision_tower(state_dict)
        removed = len(state_dict) - len(filtered)
        if removed == 0:
            raise RuntimeError(
                "encoder_only checkpoint filtering found no frozen vision tower "
                f"keys with prefix {_VISION_TOWER_STATE_PREFIX!r}"
            )
        module_logger.info(
            "encoder_only checkpoint: omitted %d frozen SigLIP tensors; "
            "all other model tensors are retained",
            removed,
        )
        return super().save_pretrained(
            save_directory, *args, state_dict=filtered, **kwargs
        )

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        """包一层，处理上面说的"加载后重新播种"以及冻结。"""
        source = (
            args[0]
            if args
            else kwargs.get("pretrained_model_name_or_path")
        )
        local_source = None
        checkpoint_components = {}
        if source is not None:
            candidate = Path(source).expanduser()
            if candidate.is_dir():
                local_source = candidate
                checkpoint_components = {
                    "vision": _local_checkpoint_contains_prefix(
                        candidate, _VISION_TOWER_STATE_PREFIX
                    ),
                    "encoder": _local_checkpoint_contains_prefix(
                        candidate, "latent_encoder."
                    ),
                    "projector": _local_checkpoint_contains_prefix(
                        candidate, "latent_proj."
                    ),
                }
        model = super().from_pretrained(*args, **kwargs)

        # Some low-memory HF loading paths bypass Module._load_from_state_dict.
        # Safetensors metadata is authoritative for local training checkpoints.
        if checkpoint_components.get("vision"):
            model._vision_tower_was_loaded = True
        if checkpoint_components.get("encoder"):
            model._latent_encoder_was_loaded = True
        if checkpoint_components.get("projector"):
            model._latent_proj_was_loaded = True

        # A full local checkpoint becomes the recovery source for later
        # encoder_only saves. Existing encoder_only checkpoints already carry
        # this field and take the restore branch below.
        if getattr(model, "_vision_tower_was_loaded", False):
            if not getattr(
                model.config, "frozen_vision_tower_checkpoint_path", None
            ):
                source_path = local_source
                if source_path is not None and source_path.is_dir():
                    model.config.frozen_vision_tower_checkpoint_path = str(
                        source_path.resolve()
                    )
        else:
            model._restore_frozen_vision_tower()

        # 只有在 checkpoint **没有**带训好的 latent_proj 时才重新播种，
        # 否则会把上一轮训练的成果覆盖成图像 projector 的初始值。
        if not getattr(model, "_latent_proj_was_loaded", False):
            model._post_load_init()

        # [SV] stage-A 编码器权重必须在这里再载一次，理由与上面的重新播种相同，
        # 但后果更严重。__init__ 里那次调用会写进一个**临时**参数对象：base
        # checkpoint 不含 latent_encoder.*（HF 会报 "newly initialized"），
        # 于是 from_pretrained 在灌权重时为这些参数重新分配存储，__init__ 里写
        # 进去的值连着旧对象一起被丢弃，留下未初始化内存 —— 实测读出来是
        # 2.1e36 / NaN，训练第一步就炸。
        # 这条路径只在 from_pretrained 时出问题；from_config（yaml 填注册名）
        # 没有"灌权重"这一步，所以 __init__ 里那次是有效的、不能删。
        # 但 joint/encoder_only checkpoint 已经带着继续训练后的 latent_encoder；
        # 此时绝不能再用初始 stage-A 权重覆盖它。
        # [推理侧补丁] encoder 延迟构建，跳过加载
        # if not getattr(model, "_latent_encoder_was_loaded", False):
        #     model._maybe_load_latent_encoder_checkpoint()

        # 冻结要在加载后再做一次：加载过程可能重建过参数对象，
        # __init__ 里设的 requires_grad 不保证还挂在同一个 tensor 上。
        # 用完整的 set_requires_grad 而不是只处理 freeze_latent_projector ——
        # train_mode 决定的冻结（vla_only 冻编码器 / encoder_only 冻 VLA）同样
        # 会因参数对象被重建而失效。
        model.set_requires_grad()

        # 保留这一段：set_requires_grad 内部已经处理了 freeze_latent_projector，
        # 这里是冗余的，但留着无害且行为一致。
        # 冻结的用途：把"stage-1 的 latent 本身是否已可用"和
        # "一个可学的投影能不能把它救回来"这两件事分开量。
        if model.config.freeze_latent_projector:
            for p in model.latent_parameters():
                p.requires_grad = False
        return model

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """HF 加载权重时每个 module 都会走这里，借它埋一个标记。

        记录 checkpoint 是否真的带了训练过的 projector，好让 `from_pretrained`
        知道不要用重新拷贝去把它冲掉。用 prefix 拼前缀是因为 state_dict 的 key
        是全限定名（例如 "latent_proj.weight"，嵌套时可能还有更长的前缀）。
        """
        if any(k.startswith(f"{prefix}latent_proj.") for k in state_dict):
            self._latent_proj_was_loaded = True
        if any(k.startswith(f"{prefix}latent_encoder.") for k in state_dict):
            self._latent_encoder_was_loaded = True
        if any(
            k.startswith(f"{prefix}{_VISION_TOWER_STATE_PREFIX}")
            for k in state_dict
        ):
            self._vision_tower_was_loaded = True
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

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

    # [SV] 新增：本次改造的核心方法
    def _encode_external_view(self, images, image_masks):
        """把外部视角编码成 latent，并算出自监督辅助 loss。

        Returns:
            (latents, latent_masks, aux):
                latents      —— (B, M, latent_dim)，或 None（没有外部视角这一路）
                latent_masks —— (B,) bool，那一路相机的有效性掩码
                aux          —— dict，可能含 "recon" / "contrastive" /
                                "recon_cos" / "contrastive_acc"

        数据布局：外部视角是 ``images[idx : idx + external_num_cameras]`` 这个
        连续切片，每一路要么是单个 (B,3,H,W) 张量，要么在开启对比分支时是
        ``[view0, view1]``（同一帧的两个增强视图）。

        latent 的组织方式由编码器决定 —— stage-A 的 per_camera 模式给每路一套
        独立 query（[32,8,8]）后在 M 维拼成 48 个 latent，所以这里只负责按相机
        顺序把特征交出去，不做拼接。

        **vision tower 是 pi0.5 自己那个，共享且冻结**，所以这里用 no_grad 包住
        特征提取 —— 省下 so400m 的激活显存，且不会影响 pi0.5 原生图像路
        （那是另一次独立调用）。
        """
        # [推理侧补丁] encoder 延迟构建改为直接返回 None（推理侧不需要 encoder）
        # 训练时 latents 由自己编码，推理时由外部传入或退化为原生 pi05。
        # 如果走到这里说明 obs 里没有 latents，直接退化即可，不应触发构建。
        if self.latent_encoder is None:
            # 推理侧：返回 None 表示"没有外部视角"，模型退化为原生 pi05
            self._latent_keep_frac = None
            return None, None, {}

        idx = self.config.external_camera_index
        n_ext = self.config.external_num_cameras
        if images is None or len(images) < idx + n_ext:
            # 没有外部视角（或路数不够）：退化成原生 pi0.5。
            self._latent_keep_frac = None
            return None, None, {}

        ext_raw = images[idx : idx + n_ext]
        if any(cam is None for cam in ext_raw):
            self._latent_keep_frac = None
            return None, None, {}

        # 每路相机都可能是单 view 或 [view0, view1]。统一成
        # views_per_cam[cam] = [view...]，这样下面按 view 重组时两种情况同路。
        views_per_cam = [
            list(cam) if isinstance(cam, (list, tuple)) else [cam] for cam in ext_raw
        ]

        mask = None
        if image_masks is not None and len(image_masks) >= idx + n_ext:
            ext_masks = []
            for m in image_masks[idx : idx + n_ext]:
                # 对比分支时 mask 那一路可能也是嵌套的，取第一个即可 ——
                # 两个 view 来自同一帧，有效性必然相同。
                ext_masks.append(m[0] if isinstance(m, (list, tuple)) else m)
            # 整块 latent 的有效性：任一路相机有效就算这个样本有外部视角。
            # 与 stage-A 的 frame_valid 语义一致（那边也是 masks.any(dim=1)）。
            mask = torch.stack(
                [mm.to(dtype=torch.bool) for mm in ext_masks], dim=1
            ).any(dim=1)

        # ---- 1. 共享的冻结 vision tower 抽特征 ----
        # 只有第一个 view 的 latent 会进 prefix；第二个 view 纯粹服务于对比 loss。
        # 要求每一路相机都提供了第二个 view —— 只有部分相机有的话，对比分支
        # 会拿到不完整的相机组，跨相机融合的语义就变了。
        need_second = self.use_contrastive and all(
            len(v) >= 2 for v in views_per_cam
        )
        # 防呆：模型这边打算算对比 loss，但数据侧没给够第二视图。
        # 原先是静默退化 —— 整个 run 不带对比 loss 训到底，日志里连
        # contrastive_loss 这个 key 都不出现，是最难查的那类失败。
        # 常见原因是 processor 把双视图**平铺**了（应按相机嵌套，见
        # processor 的 __call__ 里那个 zip(*cams) 转置）。
        if self.use_contrastive and not need_second:
            raise ValueError(
                "contrastive loss is enabled (contrastive_loss_weight > 0 and "
                f"train_mode='{self.train_mode}') but the external view provides "
                f"{[len(v) for v in views_per_cam]} view(s) per camera -- every camera "
                "needs 2. Check that the processor has emit_second_view=True and that "
                "it appends one entry per camera with both views nested inside "
                "(images[idx+c] = [view0, view1]), not a flat list of view0s "
                "followed by view1s. Set contrastive_loss_weight=0.0 to train "
                "without the contrastive branch."
            )
        num_views = 2 if need_second else 1

        # 按 view 重组：feats_by_view[view][cam] —— 编码器的契约是按相机分路
        # 收 list，所以这里的内层顺序必须是相机顺序。
        feats_by_view = []
        for v_i in range(num_views):
            with torch.no_grad():
                feats_by_view.append(
                    [
                        self._extract_siglip_feats(views_per_cam[c][v_i])
                        for c in range(n_ext)
                    ]
                )

        # ---- 2. 编码 ----
        # vla_only 模式下编码器冻结，用 no_grad 省掉整个编码器的激活显存。
        # 注意这和 requires_grad=False 不同：后者仍会建计算图。
        enc_ctx = torch.no_grad() if self.train_mode == "vla_only" else nullcontext()
        with enc_ctx:
            latents_list = [
                self.latent_encoder.encode(feats) for feats in feats_by_view
            ]

        latents = latents_list[0]
        aux = {}

        # ---- 3. 重建 loss（可选）----
        # 三重条件：模式允许、权重 > 0、且编码器**支持**重建。
        # 第三个条件是可插拔契约的一部分 —— decode() 返回 None 表示这个编码器
        # 不是 autoencoder（例如纯 pooling 方案），此时静默跳过而不是报错。
        if self.use_recon:
            recon_list = self.latent_encoder.decode(latents)
            if recon_list is not None:
                # decode 的返回值与 encode 的入参逐路对应，按位置配对算 MSE。
                # 各路分别算再平均（而不是 cat 起来算一次），这样每路相机的权重
                # 相同 —— 否则 patch 数多的相机会被隐式加权。
                if len(recon_list) != n_ext:
                    raise ValueError(
                        f"encoder '{self.config.latent_encoder_type}' decode() returned "
                        f"{len(recon_list)} tensors but encode() was given {n_ext}. "
                        "The two must correspond one-to-one per camera."
                    )
                targets = feats_by_view[0]
                per_cam_mse = []
                per_cam_cos = []
                for rec, tgt in zip(recon_list, targets):
                    tgt = tgt.to(dtype=rec.dtype)
                    per_cam_mse.append(F.mse_loss(rec, tgt))
                    with torch.no_grad():
                        per_cam_cos.append(
                            F.cosine_similarity(rec, tgt, dim=-1).mean()
                        )
                aux["recon"] = torch.stack(per_cam_mse).mean()
                with torch.no_grad():
                    aux["recon_cos"] = torch.stack(per_cam_cos).mean()

        # ---- 4. 对比 loss（可选）----
        # 需要同一帧的两个增强视图互为正样本，batch 内其余样本为负样本。
        # frame_repr 内部负责按相机分组池化、跨相机融合、过 projection head
        # （见 encoders/qfae.py），这里只管把两个 view 的 z 交给 info_nce。
        if need_second:
            z0 = self.latent_encoder.frame_repr(latents_list[0])
            z1 = self.latent_encoder.frame_repr(latents_list[1])
            c_loss, c_acc = info_nce(z0, z1, self.config.contrastive_temperature)
            aux["contrastive"] = c_loss
            aux["contrastive_acc"] = c_acc.detach()

        return latents, mask, aux

    # [SV] 新增
    def _extract_siglip_feats(self, pixel_values: Tensor) -> Tensor:
        """(B, 3, H, W) -> (B, N_patch, siglip_dim)，走 pi0.5 自己的 vision tower。

        与 pi0.5 原生图像路的关键差异：原生路走
        ``paligemma.model.get_image_features``，那里**包含** multi_modal_projector
        （1152 -> 2048）。这里要的是 projector **之前**的 1152 维 patch 特征 ——
        因为 latent 编码器工作在 SigLIP 空间，且我们自己那个 latent_proj 才负责
        投影到 2048。所以直接调 vision_tower。

        ⚠️ **这里刻意不做 ``remove_image_padding`` 裁剪**，与原生图像路不同。
        两条路的需求相反：
          * 本体相机的 patch 直接进 prefix，黑边 patch 白占 token 预算，所以要裁；
          * 外部视角要喂给一个在**完整 256 patch** 上训出来的编码器 ——
            stage-A 的 SiglipFeatureExtractor.forward 直接返回
            last_hidden_state，全程不裁（见 modeling_siglip_qfae.py），所以它的
            ``decoders.*.pos_queries`` 是 [256, 1152]。
        裁到 160 会造成一个只在 recon 时才暴露的错配：QueryEncoder 是
        cross-attention，输入多长都能吃，所以 encode 不报错；但 decoder 按 256
        重建，和 160 的 target 在 MSE 处对不上。离线方案（pi05_qfae）也是这个
        约定 —— 那边 remove_image_padding 只用在 embed_prefix 处理本体相机，
        latent 那一路完全不碰。
        """
        tower = self.paligemma_with_expert.paligemma.model.vision_tower
        # dtype 对齐：keep_selected_params_float32 把 patch_embedding 钉成了 fp32，
        # 而输入图像通常是 bf16/fp32，不转会报 dtype mismatch。
        param_dtype = tower.get_parameter(
            "vision_model.embeddings.patch_embedding.weight"
        ).dtype
        return tower(
            pixel_values=pixel_values.to(dtype=param_dtype)
        ).last_hidden_state

    def _project_latents(self, latents: Tensor) -> Tensor:
        """(B, M, latent_dim) -> (B, M, paligemma_width)。

        注意 Linear 只作用在**最后一维**上，N 这一维是被当作 batch 维广播过去的
        —— 这就是为什么 N 可变而这里完全不用改。
        """
        if self.latent_pre_norm is not None:
            # .to(dtype) 是必要的：bf16 训练下 latent 可能是 bf16，而 LayerNorm
            # 的 weight 是 fp32，dtype 不一致会直接报
            # "expected m1 and m2 to have the same dtype"。
            latents = self.latent_pre_norm(latents.to(self.latent_pre_norm.weight.dtype))

        if self.latent_proj is None:  # share_projector 模式
            proj = self._native_projector
            target_dtype = proj.linear.weight.dtype
            # 调原生 projector 模块本身（而不是它的 .linear），
            # 因为原生实现里除了 linear 可能还有别的处理步骤。
            return proj(latents.to(target_dtype))

        return self.latent_proj(latents.to(self.latent_proj.weight.dtype))

    # [SV] 新增
    def _latent_pad_mask(
        self,
        latents: Tensor,
        latent_masks: Optional[Tensor],
    ) -> Tensor:
        """构造 latent 块的 (B, N) pad mask。

        接受 per-sample 的 (B,) 掩码或 per-token 的 (B, N) 掩码，并在训练时
        施加整块 dropout。

        **为什么 dropout 走 pad_mask 而不是把 embedding 乘 0** —— 这是整个
        改造里最需要解释的一处：
          * 零向量**仍然是一个有效的 attention key**。softmax 里 q·0 = 0，
            exp(0) = 1，它会实打实分走一份概率质量；
          * 零向量进 RMSNorm 会数值退化（x / sqrt(mean(0))）；
          * `position_ids = cumsum(pad_masks) - 1`（见下面 forward）照样会把它
            计数，导致后面语言 token 的 RoPE 下标整体后移。
        走 pad_mask 则三个问题同时消失：被丢的块会被 `make_att_2d_masks` 里的
        `pad_2d_masks` 排除，也会被那个 cumsum 跳过，于是该样本的注意力矩阵和
        RoPE 位置与 baseline pi0.5 **逐比特相等**，而不只是"接近 0"。
        （verify 脚本第 3 组断言的正是这一点。）
        """
        bsize, num_latents = latents.shape[:2]
        device = latents.device

        if latent_masks is None:
            # 没给掩码 = 全部有效。这是最常见的路径。
            pad_mask = torch.ones(bsize, num_latents, dtype=torch.bool, device=device)
        elif latent_masks.ndim == 1:
            # (B,) 语义是"这个样本到底有没有外部视角"。
            # [:, None] 加一维再 expand 到 (B, N)：整块要么全有效要么全无效。
            # expand 不复制显存，只改 stride —— 所以最后要 contiguous()。
            pad_mask = latent_masks.to(device=device, dtype=torch.bool)[:, None].expand(
                bsize, num_latents
            )
        elif latent_masks.ndim == 2:
            # (B, N) 语义是逐 token 有效性，留给"padding 到定长 N"的场景。
            if latent_masks.shape[1] != num_latents:
                # 这个错配通常意味着 collate 阶段 latent 和 mask 用了不同的
                # padding 长度，静默下去会让部分 latent 被错误屏蔽。
                raise ValueError(
                    f"latent_masks has {latent_masks.shape[1]} tokens but "
                    f"latents has {num_latents}."
                )
            pad_mask = latent_masks.to(device=device, dtype=torch.bool)
        else:
            raise ValueError(
                f"latent_masks must be (B,) or (B, N), got shape {tuple(latent_masks.shape)}."
            )

        if self.training and self.config.latent_drop_prob > 0.0:
            # 关键：rand 的形状是 (bsize,) 而不是 (bsize, num_latents) ——
            # 我们做的是**整块** dropout，一个样本的 N 个 latent 同生共死。
            # 逐 token 丢没有意义：外部视角是"有或没有"，不存在半个视角。
            # 目的是让模型不能过度依赖这一路；同时 eval 时把 drop_prob 设成 1.0
            # 就免费得到一个消融实验。
            keep = (
                torch.rand(bsize, device=device) >= self.config.latent_drop_prob
            )
            pad_mask = pad_mask & keep[:, None]

        # 记录实际保留比例，经 extra_metrics 进日志。
        # `.any(dim=1)` 是"这个样本还剩至少一个有效 latent 吗"，再对 batch 取均值。
        # 这个指标是防静默失败的：latent 列接错、或整列无效时 keep_frac 会掉到 0，
        # 在 wandb 上一眼可见，而不是安静地训练在空块上。
        self._latent_keep_frac = pad_mask.any(dim=1).float().mean()

        # expand 出来的是非连续视图，下游 cat / 索引对连续性有要求，这里落实一次。
        return pad_mask.contiguous()

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks,
        # [SV] 新增两个可选入参。注意这里收的是**已经算好的** latent
        # （由 _encode_external_view 产出），不是原始图像 —— 编码发生在
        # forward 里，因为辅助 loss 也要在那里汇总。
        # 默认 None 时，本方法与原生 pi0.5 完全等价。
        latents: Optional[Tensor] = None,
        latent_masks: Optional[Tensor] = None,
        base_displacement: Optional[Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for PaliGemma transformer processing.

        [SV] prefix 的布局变成：[本体相机 patch] + [外部视角 latent] + [语言]。

        ⚠️ 传进来的 ``images`` **只应包含本体相机**（前 3 路）。外部视角那一路
        由调用方先摘出去交给 ``_encode_external_view``，否则它会被当成第 4 路
        本体相机走原生通路，白占 160 个 token。

        **为什么 latent 插在这个位置**（两条都是硬约束，不是偏好）：
          * 不能放语言 token **之后** —— AR loss 用尾部切片定位语言块
            （`prefix_out[:, -labels_len:]`、
            `prefix_att_masks[:, -labels_len:] |= action_mask`，以及
            `mask_ar_tokens_from_suffix`）。往后追加会让这三处静默错位，不报错。
          * 不能放 suffix —— suffix 每个去噪步都要重算（见 denoise_step）
            且不进 KV cache，而 prefix 只编码一次。
        至于 prefix **内部**的具体位置，是注意力等价的：整个 prefix 是单一双向块
        （att_masks 全 0 -> cumsum 全 0 -> 两两互见）。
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

        # [SV] ============ 外部视角 latent 插在这里 ============
        # 因为本文件是独立副本，可以直接往三个 list 里 append，不需要像子类
        # 方案那样在拼好的张量上做切片再拼回 —— 这是整份复制换来的最大好处。
        if latents is not None:
            # 一道形状校验。离线方案在这里还要防 parquet 的转置陷阱
            # （(N,D) 和 (D,N) 字节相同，写反了不报错），在线版没有那个问题 ——
            # latent 直接来自编码器，不过磁盘。留下的只是接口契约检查：
            # 自定义编码器的 encode() 若返回了错误的维数，这里当场响。
            if latents.ndim != 3:
                raise ValueError(
                    "latents must be (B, M, latent_dim); got shape "
                    f"{tuple(latents.shape)}. Check the encode() implementation of "
                    f"latent encoder '{self.config.latent_encoder_type}'."
                )
            # [推理侧补丁] encoder 延迟构建，从 config 读 latent_dim 验证
            expected = (
                self.latent_encoder.latent_dim
                if self.latent_encoder is not None
                else self.config.latent_encoder_kwargs.get("latent_dim", 1152)
            )
            if latents.shape[-1] != expected:
                raise ValueError(
                    f"latents last dim is {latents.shape[-1]} but encoder "
                    f"'{self.config.latent_encoder_type}' declares latent_dim="
                    f"{expected}. The declared attribute and encode() output must agree "
                    "-- latent_proj was built from the declared value."
                )

            # M 在这里现读 —— 这一行就是"变长 M"的全部实现。
            num_latents = latents.shape[1]

            # 投影到 2048。dtype 对齐到图像 embedding，bf16 训练下二者可能不同。
            latent_emb = self._project_latents(latents)
            if len(embs) > 0:
                latent_emb = latent_emb.to(dtype=embs[0].dtype)

            embs.append(latent_emb)
            pad_masks.append(self._latent_pad_mask(latents, latent_masks))

            # att_masks 是"块起始标记"：0 = 延续当前块，1 = 开一个新块。
            # prefix 整体是一个双向块，所以 latent 也填 0，跟其他 prefix token
            # 一样与图像 / 语言双向互见。
            att_masks += [0] * num_latents

            # 注意**不**累加进 num_img_embs_sum：那个值是给原生图像通路的
            # 统计/切片用的，混进 latent 会污染下游对图像 token 数的假设。
        else:
            # 显式置 None，避免 extra_metrics 读到上一个 batch 的残留值。
            self._latent_keep_frac = None
        # [SV] ====================================================

        # [SV] ============ Base Displacement 插在这里 ============
        # 位置：本体图像 → 对方视觉latent → 四个位移token → 语言
        # 不能放语言之后（AR loss的尾部切片会错位）
        # 不能放suffix（每步重算且不进KV cache）
        if getattr(self.config, "base_displacement_enabled", False):
            if base_displacement is None:
                raise ValueError(
                    "base_displacement input is required when "
                    "config.base_displacement_enabled=True"
                )

            displacement_emb = self.base_displacement_embedding(base_displacement)

            # dtype对齐到已有embedding
            if embs:
                displacement_emb = displacement_emb.to(dtype=embs[0].dtype)

            # batch size校验
            if displacement_emb.shape[0] != lang_tokens.shape[0]:
                raise ValueError(
                    f"base_displacement batch size {displacement_emb.shape[0]} != "
                    f"lang_tokens batch size {lang_tokens.shape[0]}"
                )

            embs.append(displacement_emb)

            # pad_mask: 4个token全部有效
            pad_masks.append(torch.ones(
                displacement_emb.shape[:2],
                device=displacement_emb.device,
                dtype=torch.bool,
            ))

            # att_masks: 4个0表示延续当前双向块
            att_masks += [0] * 4

        elif base_displacement is not None:
            raise ValueError(
                "base_displacement supplied but config.base_displacement_enabled=False"
            )
        # [SV] ====================================================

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
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )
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
        # [SV] 吞掉多余的 key，这样 dataloader 多产出几列也不会崩
        **kwargs,
    ) -> PI05_VLAOutput:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)

        Args:
            images: [SV] 前 external_camera_index 路是本体相机；紧接着的
                external_num_cameras 路是外部视角（默认 3 路，对应 stage-A 的
                head / left_wrist / right_wrist）。开启对比分支时**每一路**
                外部相机都是 [view0, view1] 两个增强视图。
            image_masks: List of image masks（结构与 images 对应）
            state: State tensor
            actions: Action tensor for flow matching
            input_ids: Token ids (prompt + action_tokens if AR training)
            attention_mask: Attention mask for input_ids
            labels: Optional labels for AR training (-100 for ignored positions)
            noise: Optional noise for flow matching
            time: Optional time for flow matching
        """
        extra_metrics = {}

        # [SV] ---- 第一步：编码外部视角，顺带算出自监督辅助 loss ----
        # 放在最前面，因为 encoder_only 模式要在这之后直接 return，
        # 完全不碰下面的 flow matching / 双塔前向。
        # 同时把外部视角从 images 里摘出去 —— 否则它会被 embed_prefix 当成
        # 第 4 路本体相机走原生通路，白占 160 个 token。
        latents, latent_masks, aux = self._encode_external_view(images, image_masks)
        # 本体相机是 images[:idx]，外部视角是 images[idx : idx+n_ext]。
        # 只切前 idx 路交给原生通路 —— 外部视角已由编码器处理，若混进来会被
        # 当成额外的本体相机白占 160×n_ext 个 token。
        idx = self.config.external_camera_index
        body_images = images[:idx] if images is not None and len(images) > idx else images
        body_masks = (
            image_masks[:idx]
            if image_masks is not None and len(image_masks) > idx
            else image_masks
        )

        for k in ("recon", "contrastive"):
            if k in aux:
                extra_metrics[f"{k}_loss"] = aux[k].detach()
        for k in ("recon_cos", "contrastive_acc"):
            if k in aux:
                extra_metrics[k] = aux[k]

        def _aux_total():
            """recon_w * recon + contrastive_w * contrastive，缺项按 0 处理。"""
            total = None
            if "recon" in aux:
                total = self.config.recon_loss_weight * aux["recon"]
            if "contrastive" in aux:
                c = self.config.contrastive_loss_weight * aux["contrastive"]
                total = c if total is None else total + c
            return total

        # [SV] ---- encoder_only：VLA 连前向都不跑，这里直接 return ----
        # 这是 stage-1 的精确复现。不是"跑了但不回传" —— 双塔 Gemma 的全部
        # 开销都省掉了，所以比 joint 快很多。
        if self.train_mode == "encoder_only":
            total_loss = _aux_total()
            if total_loss is None:
                raise ValueError(
                    "train_mode='encoder_only' but neither recon nor contrastive loss "
                    "is active -- there is nothing to train on. Check "
                    "recon_loss_weight / contrastive_loss_weight, and whether the "
                    f"encoder '{self.config.latent_encoder_type}' implements decode()."
                )
            if latents is not None:
                with torch.no_grad():
                    extra_metrics["num_latents"] = torch.tensor(
                        float(latents.shape[1]), device=latents.device
                    )
            return PI05_VLAOutput(loss=total_loss, extra_metrics=extra_metrics)

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        u_t = u_t.to(dtype=self.action_out_proj.weight.dtype) 

        # embed_prefix now handles full input_ids (prompt + action_tokens if AR training)
        # [SV] 这一行是整份复制的**唯一动机**：多传两个参数。
        # 继承方案里因为父类写死了 4 个位置参数，只能靠实例上的暗格中转。
        # 注意传的是 body_images（已摘掉外部视角）和算好的 latents。
        prefix_embs, prefix_pad_masks, prefix_att_masks, _ = self.embed_prefix(
            body_images, body_masks, input_ids, attention_mask,
            latents=latents,
            latent_masks=latent_masks,
        )

        # Set causal attention for AR tokens via att_masks
        if labels is not None:
            labels_len = labels.size(1)
            action_mask = (labels != -100)  # (batch, labels_len)
            prefix_att_masks = prefix_att_masks.clone()
            prefix_att_masks[:, -labels_len:] = prefix_att_masks[:, -labels_len:] | action_mask

        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)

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
            total_loss = fm_loss + ar_loss_weight * ar_loss
        else:
            total_loss = fm_loss

        # [SV] 叠加自监督辅助 loss。joint 模式下这里是四项相加：
        #   fm + ar_w * ar + recon_w * recon + contrastive_w * contrastive
        # vla_only 模式下 aux 是空的（_encode_external_view 整段跳过了
        # decoder 与对比分支），所以自然退化成纯策略 loss。
        aux_total = _aux_total()
        if aux_total is not None:
            total_loss = total_loss + aux_total.to(dtype=total_loss.dtype)

        # [SV] 两个诊断指标塞进已有的日志通道（trainer 会记到 wandb）。
        # 目的还是防静默失败：外部视角接错、或全被 mask 掉，这里看得见。
        if latents is not None:
            with torch.no_grad():
                # 记成 tensor 而非 python 标量，因为 extra_metrics 下游会做 dist 聚合。
                extra_metrics["num_latents"] = torch.tensor(
                    float(latents.shape[1]), device=latents.device
                )
                extra_metrics["latent_keep_frac"] = (
                    self._latent_keep_frac.detach()
                    if self._latent_keep_frac is not None
                    else torch.tensor(1.0, device=latents.device)
                )

        return PI05_VLAOutput(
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
        denoise_num_steps: int = 10,
        qfae_latents: Optional[torch.Tensor] = None,  # [推理侧补丁] 外部传入的 latents（来自 A 的 encoder）
        base_displacement: Optional[torch.Tensor] = None,  # Base displacement: [B, 4] normalized
        **kwargs,
        ) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)

        [SV] 下面会跑 denoise_num_steps 次去噪，但 prefix（含 latent）只在
        第一步编码一次并进 KV cache，后续步骤复用 —— 所以外部视角的编码开销与
        去噪步数无关，只付一次。

        推理时不需要 decoder 与对比分支：整个方法在 @torch.no_grad() 下，
        且 _encode_external_view 的 aux 结果在这里被丢弃。

        [推理侧补丁] qfae_latents 参数：当提供时，跳过内置的 encoder，直接使用
        外部传入的 latents（A 侧已编码好）。此时 images 只需包含 B 自己的相机
        （通常前 3 路），不需要 A 的外部视角图像。训练侧代码无此分支。
        """
        device = state.device
        bsize = state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        # [推理侧补丁] 分支：外部 latents vs 自己编码
        if qfae_latents is not None:
            # 推理模式：使用 A 发来的 latents，跳过 encoder
            latents = qfae_latents
            # latent_masks 全 True（所有 token 都有效）
            latent_masks = torch.ones(
                bsize, latents.shape[1], dtype=torch.bool, device=device
            )
            # 外部 latents 时，images 只包含 B 的本体相机，不含外部视角。
            # 必须保留全部 images：A 的 latent 是对 B 视觉的补充，不是替代。
            # 旧实现把 idx 设成 0 后又执行 images[:idx]，结果会把 B 的三路
            # 图像全部丢掉，prefix 只剩 A latent + language。
            body_images = images
            body_masks = image_masks
        else:
            # 原有逻辑：从 images[external_camera_index:] 提取外部相机并编码
            latents, latent_masks, _ = self._encode_external_view(images, image_masks)
            idx = self.config.external_camera_index
            body_images = (
                images[:idx] if images is not None and len(images) > idx else images
            )
            body_masks = (
                image_masks[:idx]
                if image_masks is not None and len(image_masks) > idx
                else image_masks
            )

        prefix_embs, prefix_pad_masks, prefix_att_masks, num_img_embs_sum = self.embed_prefix(
            body_images, body_masks, input_ids, attention_mask,
            latents=latents,
            latent_masks=latent_masks,
            base_displacement=base_displacement,
        )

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

        dt = -1.0 / denoise_num_steps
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
            x_t = x_t + dt * v_t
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
