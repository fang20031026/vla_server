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

from .configuration_pi05_qfae import Pi05QfaeConfig
from transformers import PreTrainedModel

module_logger = logging.getLogger(__name__)

# ======================================================================
# 本文件是 src/models/vla/pi05/modeling_pi05.py 的独立副本（不继承），
# 在其上直接改造，额外吃一路"离线预编码好的外部视角 latent"。
#
# 与原生 pi0.5 的全部差异，都用 `# [QFAE]` 标出，方便和原文件做 diff：
#   1. Pi05QfaeModel.__init__      —— 新增 qfae_proj / qfae_pre_norm，去掉
#                                     predict_actions 上的 torch.compile
#   2. 三个 _init/_load 辅助方法    —— 拷贝式 projector 的权重播种与时序修正
#   3. _project_latents            —— 1152 -> paligemma width 的投影
#   4. _latent_pad_mask            —— 整块 dropout，走 pad_mask 通道
#   5. embed_prefix                —— 多两个入参，把 latent 切进语言块之前
#   6. forward                     —— 多两个入参，显式传给 embed_prefix
#   7. predict_actions             —— 同上
# 其余部分（PaliGemmaWithExpertModel、掩码工具、flow matching）与原文件逐行一致。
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


class Pi05QfaeModel(PreTrainedModel):
    """pi0.5 + 一路离线预编码的外部视角 latent。

    数据侧约定：
        batch 里多出一列 ``qfae_latents``，形状 (B, N, qfae_latent_dim)；
        可选再带 ``qfae_latent_masks``，形状 (B,) 或 (B, N) 表示有效性。

    模型侧只做两步：
        1. 把 1152 维 latent 投影到 PaliGemma 宽度（2048）；
        2. 把这 N 个 token 切进 prefix —— 位置在"原生相机 patch 之后、
           语言 token 之前"。

    关键设计：``N`` 从 tensor 的 shape 现读，**从不写进 config**。
    所以同一个 checkpoint 能吃 8 / 16 / 48 个 latent，不需要重训。
    """
    config_class = Pi05QfaeConfig  # [QFAE] 子类 config，带 qfae_* 字段
    supports_gradient_checkpointing = True

    _supports_flash_attn_2 = True
    _supports_sdpa = True

    _can_compile_fullgraph = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    
    def __init__(
        self,
        config: Pi05QfaeConfig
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
        
        # [QFAE] ---- 新增：latent 投影层 ----
        # PaliGemma 主塔（prefix 塔）的隐藏维度，pi0.5 里是 2048。
        # 这是 latent 投影的目标宽度：投完才能和图像 / 语言 token 拼成一条序列。
        width = config.paligemma_config.width

        # 可选的前置 LayerNorm。默认关闭 —— QFAE 的 latent 本来就是
        # QueryEncoder 末尾 LayerNorm 的输出，再归一化一次多半冗余。
        # 留这个开关是为了：万一实测 latent 尺度和 SigLIP patch 特征差很多，
        # 可以打开做尺度校正，而不用改代码。
        self.qfae_pre_norm = (
            nn.LayerNorm(config.qfae_latent_dim) if config.qfae_pre_norm else None
        )

        if config.qfae_projector_mode == "share_projector":
            # 共享模式：不新建任何参数，直接复用原生的 multi_modal_projector。
            # None 是哨兵值，`_project_latents` 靠它在调用时分派到原生 projector。
            # 代价：latent 的梯度会同时改动原生图像通路的投影，baseline 不再干净。
            self.qfae_proj = None
        else:
            # copy_projector / random 都需要一个独立 Linear。
            # 独立的好处：原生通路的计算图与 baseline 逐比特一致，
            # 掉点只可能来自 latent 本身，对比实验的结论才干净。
            self.qfae_proj = nn.Linear(config.qfae_latent_dim, width)
            if config.qfae_projector_mode == "copy_projector":
                # 用预训练的图像 projector 权重播种，详见该方法 docstring
                self._init_proj_from_multimodal_projector()

        # [QFAE] dropout 之后实际保留的样本比例，供 extra_metrics 记日志。
        # 必须在这里先初始化，否则第一次读会 AttributeError。
        self._latent_keep_frac = None

        torch.set_float32_matmul_precision("high")
        # [QFAE] 与原生 pi0.5 (modeling_pi05.py) 对齐，恢复 torch.compile。
        #
        # 训练侧曾去掉这行，理由是 N 可变 —— 每换一个 latent 数就是一次新输入形状，
        # 会反复触发重编译，收益被编译开销吃掉。该顾虑对推理不成立：N 由 checkpoint
        # 的 qfae_num_latents 与数据集共同固定（本 run 为 48），一次编译之后一直命中。
        #
        # 代价有界的两种额外重编译：client 有时不发 latents（prefix 少 48 个 token，
        # 共两种形状），以及 denoise_num_steps 变化（server 启动时即固定）。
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

    # ==================================================================
    # [QFAE] 以下 6 个方法全部是新增的，原生 pi0.5 里没有
    # ==================================================================
    def qfae_parameters(self):
        """本改造新引入的全部参数（可能为空）。

        share_projector 模式下 qfae_proj 是 None、qfae_pre_norm 默认也是 None，
        此时这个生成器什么都不产出 —— 新参数量为 0，这是预期行为。
        """
        mods = [m for m in (self.qfae_proj, self.qfae_pre_norm) if m is not None]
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
        #   2. 形状不匹配（比如 qfae_latent_dim 配错，不是 1152）。
        # 选 warning 而不是 raise —— 拷不成只是丢掉一个初始化红利，训练本身
        # 仍然正确，不该因此让整个任务起不来。
        if src is None or tuple(src.weight.shape) != tuple(self.qfae_proj.weight.shape):
            got = None if src is None else tuple(src.weight.shape)
            module_logger.warning(
                "qfae_projector_mode='copy_projector' but multi_modal_projector.linear "
                "is unavailable or shape-mismatched (want %s, got %s); "
                "keeping random init.",
                tuple(self.qfae_proj.weight.shape),
                got,
            )
            return

        # no_grad：这是初始化赋值，不该被 autograd 记录。
        # copy_ 是原地拷贝，保留 qfae_proj.weight 自己的 dtype / device，
        # 不会让两个模块共享同一块显存 —— 这正是 copy 和 share 的区别所在。
        with torch.no_grad():
            self.qfae_proj.weight.copy_(src.weight)
            if self.qfae_proj.bias is not None:
                if src.bias is not None:
                    self.qfae_proj.bias.copy_(src.bias)
                else:
                    # 原生 projector 无 bias 时把我们的 bias 归零，
                    # 这样整个仿射变换与原生逐值一致（否则多一个随机偏移）。
                    self.qfae_proj.bias.zero_()

    def _post_load_init(self) -> None:
        """`from_pretrained` 之后重新播种一次拷贝式 projector。

        时序陷阱：``__init__`` 在权重加载**之前**执行。从一个纯 pi05 的
        checkpoint 恢复时，``qfae_proj.*`` 是 missing key，会保持 __init__ 里
        拷来的值 —— 但那一刻被拷的 *源*（multi_modal_projector）还是随机的。
        所以必须在加载完之后再拷一次，这时源才是真正的预训练权重。
        """
        if (
            self.config.qfae_projector_mode == "copy_projector"
            and self.qfae_proj is not None
        ):
            self._init_proj_from_multimodal_projector()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        """包一层，处理上面说的"加载后重新播种"以及冻结。"""
        model = super().from_pretrained(*args, **kwargs)

        # 只有在 checkpoint **没有**带训好的 qfae_proj 时才重新播种，
        # 否则会把上一轮训练的成果覆盖成图像 projector 的初始值。
        if not getattr(model, "_qfae_proj_was_loaded", False):
            model._post_load_init()

        # 冻结要在加载后再做一次：加载过程可能重建过参数对象，
        # __init__ 里设的 requires_grad 不保证还挂在同一个 tensor 上。
        # 冻结的用途：把"stage-1 的 latent 本身是否已可用"和
        # "一个可学的投影能不能把它救回来"这两件事分开量。
        if model.config.freeze_qfae_projector:
            for p in model.qfae_parameters():
                p.requires_grad = False
        return model

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """HF 加载权重时每个 module 都会走这里，借它埋一个标记。

        记录 checkpoint 是否真的带了训练过的 projector，好让 `from_pretrained`
        知道不要用重新拷贝去把它冲掉。用 prefix 拼前缀是因为 state_dict 的 key
        是全限定名（例如 "qfae_proj.weight"，嵌套时可能还有更长的前缀）。
        """
        if any(k.startswith(f"{prefix}qfae_proj.") for k in state_dict):
            self._qfae_proj_was_loaded = True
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

    # [QFAE] 新增
    def _project_latents(self, latents: Tensor) -> Tensor:
        """(B, N, qfae_latent_dim) -> (B, N, paligemma_width)。

        注意 Linear 只作用在**最后一维**上，N 这一维是被当作 batch 维广播过去的
        —— 这就是为什么 N 可变而这里完全不用改。
        """
        if self.qfae_pre_norm is not None:
            # .to(dtype) 是必要的：bf16 训练下 latent 可能是 bf16，而 LayerNorm
            # 的 weight 是 fp32，dtype 不一致会直接报
            # "expected m1 and m2 to have the same dtype"。
            latents = self.qfae_pre_norm(latents.to(self.qfae_pre_norm.weight.dtype))

        if self.qfae_proj is None:  # share_projector 模式
            proj = self._native_projector
            target_dtype = proj.linear.weight.dtype
            # 调原生 projector 模块本身（而不是它的 .linear），
            # 因为原生实现里除了 linear 可能还有别的处理步骤。
            return proj(latents.to(target_dtype))

        return self.qfae_proj(latents.to(self.qfae_proj.weight.dtype))

    # [QFAE] 新增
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
                    f"qfae_latent_masks has {latent_masks.shape[1]} tokens but "
                    f"qfae_latents has {num_latents}."
                )
            pad_mask = latent_masks.to(device=device, dtype=torch.bool)
        else:
            raise ValueError(
                f"qfae_latent_masks must be (B,) or (B, N), got shape {tuple(latent_masks.shape)}."
            )

        if self.training and self.config.qfae_drop_prob > 0.0:
            # 关键：rand 的形状是 (bsize,) 而不是 (bsize, num_latents) ——
            # 我们做的是**整块** dropout，一个样本的 N 个 latent 同生共死。
            # 逐 token 丢没有意义：外部视角是"有或没有"，不存在半个视角。
            # 目的是让模型不能过度依赖这一路；同时 eval 时把 drop_prob 设成 1.0
            # 就免费得到一个消融实验。
            keep = (
                torch.rand(bsize, device=device) >= self.config.qfae_drop_prob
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
        # [QFAE] 新增两个可选入参。默认 None 时，本方法与原生 pi0.5 完全等价。
        qfae_latents: Optional[Tensor] = None,
        qfae_latent_masks: Optional[Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for PaliGemma transformer processing.

        [QFAE] prefix 的布局变成：[相机 patch] + [外部视角 latent] + [语言]。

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

        # [QFAE] ============ 外部视角 latent 插在这里 ============
        # 因为本文件是独立副本，可以直接往三个 list 里 append，不需要像子类
        # 方案那样在拼好的张量上做切片再拼回 —— 这是整份复制换来的最大好处。
        if qfae_latents is not None:
            # ---- 两道显式校验，针对一类具体的静默失败 ----
            # parquet 里 latent 常以 flat 列存储，reshape 成 (N,D) 还是 (D,N)
            # **字节完全一样**。写反了模型照跑、loss 照降，最后会得出
            # "多视角没用"的假结论。所以宁可抛异常。
            if qfae_latents.ndim != 3:
                raise ValueError(
                    "qfae_latents must be (B, N, D); got shape "
                    f"{tuple(qfae_latents.shape)}. A flat parquet column needs an "
                    "explicit reshape to (N, D) in the processor."
                )
            if qfae_latents.shape[-1] != self.config.qfae_latent_dim:
                # 报错文案刻意指向修复位置（写入端 / processor），
                # 而不只是说"不匹配"。
                raise ValueError(
                    f"qfae_latents last dim is {qfae_latents.shape[-1]} but config "
                    f"qfae_latent_dim is {self.config.qfae_latent_dim}. If the source "
                    "column is flat, the reshape is likely transposed."
                )

            # N 在这里现读 —— 这一行就是"变长 N"的全部实现。
            num_latents = qfae_latents.shape[1]

            # 投影到 2048。dtype 对齐到图像 embedding，bf16 训练下二者可能不同。
            latent_emb = self._project_latents(qfae_latents)
            if len(embs) > 0:
                latent_emb = latent_emb.to(dtype=embs[0].dtype)

            embs.append(latent_emb)
            pad_masks.append(self._latent_pad_mask(qfae_latents, qfae_latent_masks))

            # att_masks 是"块起始标记"：0 = 延续当前块，1 = 开一个新块。
            # prefix 整体是一个双向块，所以 latent 也填 0，跟其他 prefix token
            # 一样与图像 / 语言双向互见。
            att_masks += [0] * num_latents

            # 注意**不**累加进 num_img_embs_sum：那个值是给原生图像通路的
            # 统计/切片用的，混进 latent 会污染下游对图像 token 数的假设。
        else:
            # 显式置 None，避免 extra_metrics 读到上一个 batch 的残留值。
            self._latent_keep_frac = None
        # [QFAE] ====================================================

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
        # [QFAE] 新增两个可选入参
        qfae_latents: Optional[torch.Tensor] = None,
        qfae_latent_masks: Optional[torch.Tensor] = None,
        # [QFAE] 吞掉多余的 key，这样 dataloader 多产出几列也不会崩
        **kwargs,
    ) -> PI05_VLAOutput:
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
            qfae_latents: [QFAE] (B, N, qfae_latent_dim) 预编码的外部视角 latent
            qfae_latent_masks: [QFAE] (B,) 或 (B, N) 有效性掩码
        """
        extra_metrics = {}

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        u_t = u_t.to(dtype=self.action_out_proj.weight.dtype) 

        # embed_prefix now handles full input_ids (prompt + action_tokens if AR training)
        # [QFAE] 这一行是整份复制的**唯一动机**：多传两个参数。
        # 子类方案里因为父类写死了 4 个位置参数，只能靠实例上的暗格中转。
        prefix_embs, prefix_pad_masks, prefix_att_masks, _ = self.embed_prefix(
            images, image_masks, input_ids, attention_mask,
            qfae_latents=qfae_latents,
            qfae_latent_masks=qfae_latent_masks,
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

        # [QFAE] 两个诊断指标塞进已有的日志通道（trainer 会记到 wandb）。
        # 目的还是防静默失败：latent 接错列 / 全被 mask 掉，这里看得见。
        if qfae_latents is not None:
            with torch.no_grad():
                # 记成 tensor 而非 python 标量，因为 extra_metrics 下游会做 dist 聚合。
                extra_metrics["qfae_num_latents"] = torch.tensor(
                    float(qfae_latents.shape[1]), device=qfae_latents.device
                )
                extra_metrics["qfae_keep_frac"] = (
                    self._latent_keep_frac.detach()
                    if self._latent_keep_frac is not None
                    else torch.tensor(1.0, device=qfae_latents.device)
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
        # [QFAE] 新增两个可选入参
        qfae_latents: Optional[torch.Tensor] = None,
        qfae_latent_masks: Optional[torch.Tensor] = None,
        **kwargs,
        ) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)

        [QFAE] 下面会跑 denoise_num_steps 次去噪，但 prefix（含 latent）只在
        第一步编码一次并进 KV cache，后续步骤复用 —— 所以 latent 的开销与
        去噪步数无关。
        """
        device = state.device
        bsize = state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        # [QFAE] 与 forward 同理，多传两个参数
        prefix_embs, prefix_pad_masks, prefix_att_masks, num_img_embs_sum = self.embed_prefix(
            images, image_masks, input_ids, attention_mask,
            qfae_latents=qfae_latents,
            qfae_latent_masks=qfae_latent_masks,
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
