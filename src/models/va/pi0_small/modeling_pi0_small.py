import math
import einops
import torch
import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F
from typing import Dict, Literal, Tuple, List, Optional, Sequence
from dataclasses import dataclass
from transformers import PreTrainedModel, AutoConfig, AutoModel
from transformers.modeling_outputs import ModelOutput

from .configuration_pi0_small import Pi0SmallConfig


@dataclass
class PI0Small_VAOutput(ModelOutput):
    """
    Output class for PI0Small Vision-Action model.

    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*):
            The main training loss.
        extra_metrics (`Dict[str, torch.FloatTensor]`, *optional*):
            Dictionary containing additional loss terms and metrics for logging.
    """
    loss: Optional[torch.FloatTensor] = None
    extra_metrics: Optional[Dict[str, torch.FloatTensor]] = None

Variant = Literal["small"]

LN_EPS = 1e-6

def get_variant(variant: Variant, encoder: bool, **kwargs) -> Tuple[nn.Module, int]:
    if variant == "small":
        if encoder:
            return TransformerEncoder(
                num_layers=12,
                num_heads=6,
                emb_dim=384,
                mlp_dim=1536, 
                **kwargs,
            ), 384
        else:
            return TransformerDecoder(
                num_layers=12,
                num_heads=6,
                emb_dim=384,
                cond_dim=384,
                mlp_dim=1536, 
                **kwargs,
            ), 384

    raise ValueError(f"Unsupported transformer variant: {variant}. Only 'small' is supported.")


# -------------------- 工具小函数 --------------------
def posemb_sincos(timestep: torch.Tensor, dim: int, min_period: float = 4e-3, max_period: float = 4.0):
    assert dim % 2 == 0
    device = timestep.device
    half = dim // 2
    freqs = torch.exp(
        torch.linspace(
            math.log(max_period), 
            math.log(min_period), 
            half,
            device=device, 
            dtype=torch.float32
        )
    )
    args = timestep.unsqueeze(-1) * freqs.unsqueeze(0)          # [B, half]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [B, dim]
    return emb



def lecun_normal_(tensor: torch.Tensor):
    """In-place LeCun normal initialization (var = 1/fan_in)."""
    fan_in = nn.init._calculate_correct_fan(tensor, 'fan_in')
    std = math.sqrt(1.0 / fan_in)
    nn.init.normal_(tensor, mean=0.0, std=std)



class ViTEncoder(nn.Module):
    def __init__(
        self,
        drop_rate: float,
        attn_drop_rate: float,
        vit_model_name: str = "facebook/dinov2-small",
        vit_use_pretrained: bool = True,
        remove_cls_token: bool = True,
        spatial_downsample: bool = False,
        downsample_factor: int = 2,
    ):
        super().__init__()
        self.remove_cls_token = remove_cls_token
        self.spatial_downsample = spatial_downsample
        self.downsample_factor = downsample_factor

        # Use HuggingFace Transformers instead of timm
        if vit_use_pretrained:
            self.vit = AutoModel.from_pretrained(
                vit_model_name,
                hidden_dropout_prob=drop_rate,
                attention_probs_dropout_prob=attn_drop_rate,
            )
        else:
            # Load without pretrained weights
            config = AutoConfig.from_pretrained(vit_model_name)
            config.hidden_dropout_prob = drop_rate
            config.attention_probs_dropout_prob = attn_drop_rate
            self.vit = AutoModel.from_config(config)

        self.out_channels = self.vit.config.hidden_size

        # Optional spatial downsampling to reduce sequence length
        if self.spatial_downsample:
            self.downsample_pool = nn.AvgPool2d(
                kernel_size=downsample_factor,
                stride=downsample_factor
            )

    def forward(self, x):
        # HuggingFace ViT expects input in [0, 1] range
        x = (x + 1.0) / 2.0

        outputs = self.vit(pixel_values=x)
        tokens = outputs.last_hidden_state  # [B, 1+N, E]

        if self.remove_cls_token:
            tokens = tokens[:, 1:]  # Remove CLS token, [B, N, E]

        # Apply spatial downsampling if enabled
        if self.spatial_downsample:
            B, N, E = tokens.shape
            # Calculate spatial dimensions from number of tokens
            H = W = int(N ** 0.5)

            # Reshape to spatial grid: [B, N, E] -> [B, E, H, W]
            tokens = tokens.reshape(B, H, W, E).permute(0, 3, 1, 2)

            # Apply pooling: [B, E, H, W] -> [B, E, H//factor, W//factor]
            tokens = self.downsample_pool(tokens)

            # Reshape back to sequence: [B, E, H', W'] -> [B, N', E]
            _, _, H_new, W_new = tokens.shape
            tokens = tokens.permute(0, 2, 3, 1).reshape(B, H_new * W_new, E)

        return tokens   # [B, N, E] or [B, N', E] if downsampled



@dataclass
class TokenSequence:
    tokens: torch.Tensor   # (b, seq, emb)
    pos: torch.Tensor      # (b, seq, emb) or (seq, emb)
    mask: Optional[torch.Tensor] = None  # (b, seq) or None

    def __len__(self):
        return self.tokens.shape[1]

    @property
    def emb_dim(self):
        return self.tokens.shape[-1]

    @staticmethod
    def concatenate(*sequences: "TokenSequence") -> "TokenSequence":
        tokens = torch.cat([seq.tokens for seq in sequences], dim=1)  # 拼接 tokens (batch, seq, emb)

        # 如果任何 pos 有 batch 维度，则广播其他 pos
        if any(seq.pos.ndim == 3 for seq in sequences):
            batch_size = next(seq.pos.shape[0] for seq in sequences if seq.pos.ndim == 3)
            pos = torch.cat(
                [
                    seq.pos if seq.pos.ndim == 3
                    else seq.pos.unsqueeze(0).expand(batch_size, *seq.pos.shape)
                    for seq in sequences
                ],
                dim=1,
            )
        else:
            pos = torch.cat([seq.pos for seq in sequences], dim=0)

        # 如果任何 sequence 有 mask，则为其他创建全 True 的 mask
        if any(seq.mask is not None for seq in sequences):
            mask = torch.cat(
                [
                    seq.mask
                    if seq.mask is not None
                    else torch.ones((seq.tokens.shape[0], seq.tokens.shape[1]), dtype=torch.bool, device=seq.tokens.device)
                    for seq in sequences
                ],
                dim=1,
            )
        else:
            mask = None

        return TokenSequence(tokens=tokens, pos=pos, mask=mask)


# ----------------------------------------------------------------- att -----------------------------------------------------------------
class AttentionBlock(nn.Module):

    def __init__(self, num_heads: int, embed_dim: int, normalize_qk: bool = True, use_bias:bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.normalize_qk = normalize_qk
        self.head_dim = embed_dim // num_heads

        self.scale = math.sqrt(self.head_dim)  

        if normalize_qk:
            self.qn_weight = nn.Parameter(torch.ones(self.head_dim))
            self.kn_weight = nn.Parameter(torch.ones(self.head_dim))

        # Q,K,V,Out 投影
        self.q_proj = nn.Linear(embed_dim, num_heads * self.head_dim, bias=use_bias) 
        self.k_proj = nn.Linear(embed_dim, num_heads * self.head_dim, bias=use_bias) 
        self.v_proj = nn.Linear(embed_dim, num_heads * self.head_dim, bias=use_bias) 

        self.out_proj = nn.Linear(num_heads * self.head_dim, embed_dim, bias=use_bias)

        self.apply(self._init_lecun)

    def _init_lecun(self, module):
        if isinstance(module, nn.Linear):
            fan_in = module.weight.size(1)           # 输入维度
            std = math.sqrt(1.0 / fan_in)            # LeCun 标准差
            init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                init.zeros_(module.bias)

    def forward(self, q, kv, q_pos, kv_pos, mask=None) -> torch.Tensor:
        # ---- 线性映射 ----
        q = self.q_proj(q + q_pos)
        k = self.k_proj(kv + kv_pos)
        v = self.v_proj(kv)

        # ---- reshape 成多头 ----
        q = einops.rearrange(q, "b q (h d) -> b h q d", h=self.num_heads)
        k = einops.rearrange(k, "b kv (h d) -> b h kv d", h=self.num_heads)
        v = einops.rearrange(v, "b kv (h d) -> b h kv d", h=self.num_heads)

        if self.normalize_qk:
            q = F.layer_norm(q, (q.size(-1),), weight=self.qn_weight, bias=None) 
            k = F.layer_norm(k, (k.size(-1),), weight=self.kn_weight, bias=None) 

        # ---- 计算注意力 logits ----
        logits = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        if mask is not None:
            mask = einops.repeat(mask, "b q kv -> b h q kv", h=self.num_heads)
            logits = logits.masked_fill(mask == 0, float("-inf"))

        # ---- softmax 权重 ----
        attn_weights = F.softmax(logits, dim=-1)

        # ---- 加权求和 ----
        out = torch.matmul(attn_weights, v)  # shape: (b, h, q, d)

        # ---- 拼回 (b, q, d) ----
        out = einops.rearrange(out, "b h q d -> b q (h d)")
        out = self.out_proj(out)

        return out


class SelfAttentionLnBlock(nn.Module):
    def __init__(self, num_heads: int, embed_dim: int, normalize_qk: bool = True, use_bias: bool = False):
        super().__init__()
        self.attention = AttentionBlock(
            num_heads, 
            embed_dim, 
            normalize_qk=normalize_qk, 
            use_bias=use_bias
        )

        self.norm = nn.LayerNorm(embed_dim, eps=LN_EPS)

    def forward(self, x, x_pos, mask) -> torch.Tensor:
        norm_x = self.norm(x)
        out = self.attention(
            q=norm_x,
            kv=norm_x,
            q_pos=x_pos,
            kv_pos=x_pos,
            mask=mask
        )

        return out + x


class SelfAttentionAdaLnBlock(nn.Module):
    def __init__(self, num_heads, embed_dim, cond_dim, normalize_qk=True, use_bias=False):
        super().__init__()
        self.attention = AttentionBlock(
            num_heads, 
            embed_dim, 
            normalize_qk=normalize_qk, 
            use_bias=use_bias
        )

        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=LN_EPS)

        self.emb_dim = embed_dim
        self.cond_dim = cond_dim

        self.adaln_proj = nn.Linear(cond_dim, 3 * embed_dim)

        nn.init.zeros_(self.adaln_proj.weight)
        nn.init.zeros_(self.adaln_proj.bias)

    def forward(self, x, x_pos, mask, cond) -> torch.Tensor:
        if cond.ndim == 3 and cond.shape[1] == 1:
            cond = cond.squeeze(1)  # (b, cond_dim)

        adaln = self.adaln_proj(F.silu(cond))  # (b, 3*embed_dim)
        scale, shift, gate = adaln.chunk(3, dim=-1)  # each: (b, embed_dim)

        scale = scale.unsqueeze(1)  # (b, 1, embed_dim)
        shift = shift.unsqueeze(1)
        gate = gate.unsqueeze(1)

        norm_x = self.norm(x)  # (b, seq, embed_dim)
        norm_x = torch.addcmul(shift, norm_x, 1 + scale)

        out = self.attention(
            q=norm_x,
            kv=norm_x,
            q_pos=x_pos,
            kv_pos=x_pos,
            mask=mask
        )

        return x + out * gate


class CrossAttentionAdaLnBlock(nn.Module):
    def __init__(self, num_heads, embed_dim, cond_dim, normalize_qk=True, use_bias=False):
        super().__init__()
        self.attention = AttentionBlock(
            num_heads, 
            embed_dim, 
            normalize_qk=normalize_qk, 
            use_bias=use_bias
        )
        self.emb_dim = embed_dim

        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=LN_EPS)
        self.adaln_proj = nn.Linear(cond_dim, 3 * embed_dim)

        # initialize with zeros, so output starts equal to LN(x)
        nn.init.zeros_(self.adaln_proj.weight)
        nn.init.zeros_(self.adaln_proj.bias)

    def forward(self, q, q_pos, kv, kv_pos, cond, mask) -> torch.Tensor:
        if cond.ndim == 3 and cond.shape[1] == 1:
            cond = cond.squeeze(1)  # (b, cond_dim)

        adaln = self.adaln_proj(F.silu(cond))  # (b, 3*embed_dim)
        scale, shift, gate = adaln.chunk(3, dim=-1)  # each: (b, embed_dim)
        
        scale = scale.unsqueeze(1)  # (b, 1, embed_dim)
        shift = shift.unsqueeze(1)
        gate = gate.unsqueeze(1)

        norm_q = self.norm(q)  # (b, seq, embed_dim)

        norm_q = torch.addcmul(shift, norm_q, 1 + scale)

        out = self.attention(
            q=norm_q,
            kv=kv,
            q_pos=q_pos,
            kv_pos=kv_pos,
            mask=mask
        )

        return q + out * gate


# ------------------------------------------------------------------- mlp ---------------------------------------------------------------

class MLPBlock(nn.Module):
    def __init__(self, dim: int, embed_dim: int):
        super().__init__()
        self.dim = dim
        self.embed_dim = embed_dim

        # 这里相当于 Flax 的 DenseGeneral((2, self.dim))
        self.fc1 = nn.Linear(embed_dim, dim, bias=False)  # .to(dtype=torch.bfloat16)
        self.fc_gate = nn.Linear(embed_dim, dim, bias=False)  # .to(dtype=torch.bfloat16)
        self.fc2 = nn.Linear(dim, embed_dim, bias=False)  # .to(dtype=torch.bfloat16)
    
        self.apply(self._init_lecun)

    def _init_lecun(self, module):
        if isinstance(module, nn.Linear):
            fan_in = module.weight.size(1)           # 输入维度
            std = math.sqrt(1.0 / fan_in)            # LeCun 标准差
            init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (b, seq, emb)
        hidden = self.fc1(x)  # (b, seq, 2*dim)
        gating = self.fc_gate(x)
        # gating, hidden = out.chunk(2, dim=-1)  # 分成两份 (b, seq, dim)

        # SwiGLU: swish(gating) * hidden
        out = F.silu(gating) * hidden
        out = self.fc2(out)  # (b, seq, embed_dim)
        return out

class MLPLnBlock(nn.Module):
    def __init__(self, dim: int, embed_dim: int):
        super().__init__()

        self.mlp = MLPBlock(dim=dim, embed_dim=embed_dim)
        self.norm = nn.LayerNorm(embed_dim, eps=LN_EPS)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = self.norm(x)
        out = self.mlp(norm_x)
        return out + x

class MLPAdaLnBlock(nn.Module):
    def __init__(self, dim: int, embed_dim: int, cond_dim: int):
        super().__init__()

        self.mlp = MLPBlock(dim=dim, embed_dim=embed_dim)
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False, eps=LN_EPS)

        self.emb_dim = embed_dim

        self.adaln_proj = nn.Linear(cond_dim, 3 * embed_dim)

        # initialize with zeros, so output starts equal to LN(x)
        nn.init.zeros_(self.adaln_proj.weight)
        nn.init.zeros_(self.adaln_proj.bias)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if cond.ndim == 3 and cond.shape[1] == 1:
            cond = cond.squeeze(1)  # (b, cond_dim)

        adaln = self.adaln_proj(F.silu(cond))  # (b, 3*embed_dim)
        scale, shift, gate = adaln.chunk(3, dim=-1)  # each: (b, embed_dim)

        scale = scale.unsqueeze(1)  # (b, 1, embed_dim)
        shift = shift.unsqueeze(1)
        gate = gate.unsqueeze(1)

        norm_x = self.norm(x)  # (b, seq, embed_dim)
        norm_x = torch.addcmul(shift, norm_x, 1 + scale)

        out = self.mlp(norm_x)

        return  x + out * gate

# ----------------------------------------------------------------  norm -----------------------------------------------------------
class AdaLN(nn.Module):
    def __init__(self, emb_dim, cond_dim):  
        super().__init__()
        self.emb_dim = emb_dim
        self.cond_dim = cond_dim
        self.adaln_proj = nn.Linear(cond_dim, 2 * emb_dim)

        nn.init.zeros_(self.adaln_proj.weight)
        nn.init.zeros_(self.adaln_proj.bias)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor)-> TokenSequence:

        if cond.ndim == 3 and cond.shape[1] == 1:
            cond = cond.squeeze(1)  # (b, cond_dim)

        adaln = self.adaln_proj(F.silu(cond))  
        scale, shift = adaln.chunk(2, dim=-1)  # each: (b, embed_dim)

        scale = scale.unsqueeze(1)  # (b, 1, embed_dim)
        shift = shift.unsqueeze(1)

        norm_x = F.layer_norm(x, (self.emb_dim,), weight=None, bias=None)
    
        norm_x = torch.addcmul(shift, norm_x, 1 + scale)

        return norm_x


# ----------------------------------------------------------------- block -------------------------------------------------------------
class TransformerEncoderBlock(nn.Module):
    def __init__(self, emb_dim, num_heads, mlp_dim, normalize_qk=True, use_bias=False): 
        super().__init__()
        self.attn_block = SelfAttentionLnBlock(embed_dim=emb_dim, num_heads=num_heads, normalize_qk=normalize_qk, use_bias=use_bias)
        self.mlp_block = MLPLnBlock(dim=mlp_dim, embed_dim=emb_dim)
    
    def forward(self, x: TokenSequence) -> torch.Tensor:
        x_tokens, x_pos, x_mask = x.tokens, x.pos, x.mask

        if x_mask is not None:
            if x_mask.ndim == 2:      # (b, seq) -> (b, seq, seq)
                self_attn_mask = x_mask[:, None, :] & x_mask[:, :, None]
            else:
                self_attn_mask = x_mask
        else:
            self_attn_mask = None

        tokens = self.attn_block(x_tokens, x_pos, self_attn_mask)
        tokens = self.mlp_block(tokens)

        return tokens

class TransformerDecoderBlock(nn.Module):
    def __init__(self, emb_dim, num_heads, mlp_dim, cond_dim, normalize_qk=True, use_bias=False):
        super().__init__()
        self.attn_block = SelfAttentionAdaLnBlock(embed_dim=emb_dim, num_heads=num_heads, cond_dim=cond_dim, normalize_qk=normalize_qk, use_bias=use_bias) 
        self.xattn_block = CrossAttentionAdaLnBlock(embed_dim=emb_dim, num_heads=num_heads, cond_dim=cond_dim, normalize_qk=normalize_qk, use_bias=use_bias)
        self.mlp_block = MLPAdaLnBlock(dim=mlp_dim, embed_dim=emb_dim, cond_dim=cond_dim)   

    def forward(
        self,
        x: TokenSequence,
        xattn_cond: TokenSequence,
        adaln_cond: torch.Tensor,
    ) -> torch.Tensor:
        x_tokens, x_pos, x_mask = x.tokens, x.pos, x.mask
        xattn_tokens, xattn_pos, xattn_mask = xattn_cond.tokens, xattn_cond.pos, xattn_cond.mask
        b, seq, _ = x_tokens.shape

        # ------------------ Self-Attention ------------------
        if x_mask is not None:
            if x_mask.ndim == 2:      # (b, seq) -> (b, seq, seq)
                self_attn_mask = x_mask[:, None, :] & x_mask[:, :, None]
            else:
                self_attn_mask = x_mask
        else:
            self_attn_mask = None

        tokens = self.attn_block(x=x_tokens, x_pos=x_pos, mask=self_attn_mask, cond=adaln_cond)

        # ------------------ Cross-Attention ------------------

        xattn_mask = xattn_mask.unsqueeze(1).expand(b, seq, xattn_tokens.shape[1])
        tokens = self.xattn_block(q=tokens, q_pos=x_pos, kv=xattn_tokens, kv_pos=xattn_pos, mask=xattn_mask, cond=adaln_cond)

        # ------------------ MLP ------------------
        tokens = self.mlp_block(tokens, cond=adaln_cond)

        return tokens

#  ------------------------------------------------------------------------- net -----------------------------------------------------------
class TransformerEncoder(nn.Module):
    def __init__(
        self,
        num_layers: int = 12,
        num_heads: int = 6,
        mlp_dim: int = 1536, 
        emb_dim: int = 384,
        normalize_qk: bool = True, 
        use_bias: bool = False,
        self_attn_posemb_strategy="ADD_AT_BEGINNING",
    ):
        super().__init__()
        self.num_layers = num_layers
        self.self_attn_posemb_strategy = self_attn_posemb_strategy
        self.emb_dim = emb_dim

        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                emb_dim=emb_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim, 
                normalize_qk=normalize_qk, 
                use_bias=use_bias
            ) 
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(emb_dim)  # LayerNorm


    def forward(self, x: TokenSequence) -> TokenSequence:
        orig_pos = x.pos.clone()

        # ------------------ Self-Attention PosEmb ------------------
        if self.self_attn_posemb_strategy == "ADD_AT_BEGINNING":
            x.tokens = x.tokens + x.pos
        if self.self_attn_posemb_strategy != "ADD_AT_ATTN":
            x.pos = torch.zeros_like(x.pos)  

        tokens, pos, mask = x.tokens, x.pos, x.mask

        # ---------------- Transformer Layers ----------------
        for layer_idx in range(self.num_layers):
            tokens = self.layers[layer_idx](TokenSequence(tokens=tokens, pos=pos, mask=mask))

        # ---------------- Final AdaLN ----------------
        tokens = self.final_norm(tokens)

        # ---------------- Restore orig pos ----------------
        out = TokenSequence(tokens=tokens, pos=orig_pos, mask=mask)

        return out


class TransformerDecoder(nn.Module):
    def __init__(
        self,
        num_layers: int = 12,
        num_heads: int = 6,
        mlp_dim: int = 1536, 
        emb_dim: int = 384,
        cond_dim: int = 384,
        normalize_qk: bool = True, 
        use_bias: bool = False,
        self_attn_posemb_strategy: str = "ADD_AT_BEGINNING",
        xattn_posemb_strategy: str = "NONE",
    ):
        super().__init__()
        self.num_layers = num_layers
        self.self_attn_posemb_strategy = self_attn_posemb_strategy
        self.xattn_posemb_strategy = xattn_posemb_strategy
        self.emb_dim = emb_dim

        self.layers = nn.ModuleList([
            TransformerDecoderBlock(
                emb_dim=emb_dim,
                cond_dim=cond_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim, 
                normalize_qk=normalize_qk, 
                use_bias=use_bias
            ) 
            for _ in range(num_layers)
        ]) 

        self.final_norm = AdaLN(emb_dim, cond_dim=cond_dim)  # AdaLN

    def forward(
        self,
        x: TokenSequence,
        xattn_cond: TokenSequence,
        adaln_cond: torch.Tensor, 
    ) -> TokenSequence:
        orig_pos = x.pos.clone()

        # ------------------ Self-Attention PosEmb ------------------
        if self.self_attn_posemb_strategy == "ADD_AT_BEGINNING":
            x.tokens = x.tokens + x.pos
        if self.self_attn_posemb_strategy != "ADD_AT_ATTN":
            x.pos = torch.zeros_like(x.pos)  

        # ------------------ Cross-Attention PosEmb ------------------
        if self.xattn_posemb_strategy == "ADD_AT_BEGINNING":
            xattn_cond.tokens = xattn_cond.tokens + xattn_cond.pos
        if self.xattn_posemb_strategy != "ADD_AT_ATTN":
            xattn_cond.pos = torch.zeros_like(xattn_cond.pos) 

        tokens, pos, mask = x.tokens, x.pos, x.mask

        # ---------------- Transformer Layers ----------------
        for layer_idx in range(self.num_layers):
            tokens = self.layers[layer_idx](
                TokenSequence(tokens=tokens, pos=pos, mask=mask),
                xattn_cond=xattn_cond,
                adaln_cond=adaln_cond,
            )

        # ---------------- Final AdaLN ----------------
        tokens = self.final_norm(tokens, cond=adaln_cond)

        # ---------------- Restore orig pos ----------------
        out = TokenSequence(tokens=tokens, pos=orig_pos, mask=mask)

        return out

# ------------------------------------------------------------------- DIT ----------------------------------------------------------------------  
class Encoder(nn.Module):
    def __init__(
        self,
        variant: Variant,
        state_dim: int,
        state_split_dims: tuple,
        state_split: bool,
        drop_rate: float,
        attn_drop_rate: float,
        num_image_inputs: int,
        vit_model_name: str = "facebook/dinov2-small",
        vit_use_pretrained: bool = True,
        vit_spatial_downsample: bool = False,
        vit_downsample_factor: int = 2,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.state_split_dims = state_split_dims
        self.state_split= state_split
        self.num_image_inputs = num_image_inputs
        self.transformer, self.embed_dim = get_variant(variant, encoder=True)

        # Image encoders
        self.backbones = nn.ModuleDict()
        self.projs = nn.ModuleDict()
        self.posembs = nn.ParameterDict()


        for i in range(self.num_image_inputs):
            key = f"image_{i}"
            self.backbones[key] = ViTEncoder(
                drop_rate=drop_rate,
                attn_drop_rate=attn_drop_rate,
                vit_model_name=vit_model_name,
                vit_use_pretrained=vit_use_pretrained,
                spatial_downsample=vit_spatial_downsample,
                downsample_factor=vit_downsample_factor,
            )

            backbone_dim = self.backbones[key].out_channels
            self.projs[key] = nn.Linear(backbone_dim, self.embed_dim)
            self.posembs[key] = nn.Parameter(torch.randn(self.embed_dim) * 0.02)

            lecun_normal_(self.projs[key].weight)
            nn.init.zeros_(self.projs[key].bias)

        # State projection
        if self.state_split:
            self.state_proj = nn.ModuleList([nn.Linear(d, self.embed_dim) for d in self.state_split_dims])
            self.state_pos = nn.ParameterList([nn.Parameter(torch.randn(self.embed_dim) * 0.02) for _ in self.state_split_dims])

            # Initialize weights for each projection
            for proj in self.state_proj:
                lecun_normal_(proj.weight)
                nn.init.zeros_(proj.bias)
        else:
            self.state_proj = nn.Linear(self.state_dim, self.embed_dim)
            self.state_pos = nn.Parameter(torch.randn(self.embed_dim) * 0.02)

            lecun_normal_(self.state_proj.weight)
            nn.init.zeros_(self.state_proj.bias)


    def forward(
        self,
        images: Sequence[torch.Tensor],
        image_masks: Sequence[torch.BoolTensor],
        state: torch.Tensor,
    ) -> TokenSequence:
        """
        输入：
            - images: Sequence[Tensor]，每项为 (B, 3, H, W)
            - image_masks: Sequence[BoolTensor]，每项为 (B,) 或 (B, N)
            - state: Tensor (B, state_dim)
        """
        image_tokens: List[TokenSequence] = []
        state_tokens: List[TokenSequence] = []
    
        for i in range(self.num_image_inputs):
            name = f"image_{i}"
            img = images[i]
            mask = image_masks[i]
            
            zimg = self.backbones[name](img)

            zimg = self.projs[name](zimg)
            pos = self.posembs[name]
            pos = pos.expand_as(zimg)

            if mask.dtype != torch.bool:
                mask = mask.to(dtype=torch.bool)
            if mask.ndim == 0:
                mask = mask.expand(zimg.size(0))
            if mask.ndim == 2 and mask.shape[1] == 1:
                mask = mask.squeeze(1)

            if mask.ndim == 1:
                token_mask = mask[:, None].expand(zimg.size(0), zimg.size(1))  # (B, N)
            elif mask.ndim == 2 and mask.shape == (zimg.size(0), zimg.size(1)):
                token_mask = mask  # (B, N)
            else:
                raise ValueError(f"image_masks[{i}] 期望形状为 (B,) 或 (B, N)，实际为 {tuple(mask.shape)}")

            image_tokens.append(TokenSequence(zimg, pos, token_mask))

        if self.state_split:
            start = 0
            for idx, d in enumerate(self.state_split_dims):
                end = start + d
                s = state[:, start:end]
                st = self.state_proj[idx](s).unsqueeze(1)  # (B,1,D)
                pos = self.state_pos[idx].unsqueeze(0).unsqueeze(0).expand(st.size(0), 1, -1)
                state_tokens.append(TokenSequence(st, pos))
                start = end
        else:
            st = self.state_proj(state).unsqueeze(1)  # (B,1,D)

            pos = self.state_pos.unsqueeze(0).unsqueeze(0).expand(st.size(0), 1, -1)
            state_tokens.append(TokenSequence(st, pos))
        
        tokens = TokenSequence.concatenate(*image_tokens, *state_tokens)

        out = self.transformer(tokens)
        return out  # (B, N_total, D)


# -------------------- Decoder --------------------
class Decoder(nn.Module):
    def __init__(
        self, 
        variant: Variant, 
        action_dim: int, 
        chunk_size: int,        
    ):
        super().__init__()

        # TODO fix here by config
        self.action_dim = action_dim
        self.chunk_size = chunk_size

        self.transformer, self.embed_dim = get_variant(variant, encoder=False)

        self.time_mlp_in = nn.Linear(self.embed_dim, self.embed_dim)
        self.time_mlp_out = nn.Linear(self.embed_dim, self.embed_dim)

        self.in_proj = nn.Linear(self.action_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.action_dim)

        self.posemb_actions = nn.Parameter(torch.randn(self.chunk_size, self.embed_dim) * 0.02)  


        lecun_normal_(self.time_mlp_in.weight)
        nn.init.zeros_(self.time_mlp_in.bias)

        lecun_normal_(self.time_mlp_out.weight)
        nn.init.zeros_(self.time_mlp_out.bias)

        lecun_normal_(self.in_proj.weight)
        nn.init.zeros_(self.in_proj.bias)

        lecun_normal_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)


    def forward(
        self,
        noisy_actions: torch.Tensor,               # [B, A, D]
        timestep: torch.Tensor,                    # [B]
        cond_tokens: TokenSequence
    ) -> torch.Tensor:
        # input
        tokens = self.in_proj(noisy_actions)  # (b, ah, embed_dim)
        tokens = TokenSequence(tokens=tokens, pos=self.posemb_actions)

        # time embed
        time_emb = posemb_sincos(timestep, self.embed_dim)  # [B, D]
        time_emb = self.time_mlp_in(time_emb)
        time_emb = F.silu(time_emb)
        time_emb = self.time_mlp_out(time_emb)              # [B, D]

        # infer
        output_tokens = self.transformer(tokens, xattn_cond=cond_tokens, adaln_cond=time_emb)

        pred = self.out_proj(output_tokens.tokens)

        return pred


def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


class Pi0SmallModel(PreTrainedModel):
    """
    A wrapper class for Pi0 Small model.
    """
    config_class = Pi0SmallConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True

    _supports_flash_attn_2 = True
    _supports_sdpa = True

    _can_compile_fullgraph = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def __init__(
        self,
        config: Pi0SmallConfig
    ):
        super().__init__(config)
        self.config = config

        self.encoder = Encoder(
            variant=config.variant,
            state_dim=config.max_state_dim,
            state_split_dims=config.state_split_dims,
            state_split=config.state_split,
            drop_rate=config.drop_rate,
            attn_drop_rate=config.attn_drop_rate,
            num_image_inputs=config.num_image_inputs,
            vit_model_name=config.vit_model_name,
            vit_use_pretrained=config.vit_use_pretrained,
            vit_spatial_downsample=config.vit_spatial_downsample,
            vit_downsample_factor=config.vit_downsample_factor,
        )

        self.decoder = Decoder(
            variant=config.variant,
            action_dim=config.max_action_dim,
            chunk_size=config.chunk_size
        )

        self.predict_actions = torch.compile(self.predict_actions, mode="default") # mode="max-autotune"

        self.gradient_checkpointing = False
        self.post_init()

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

    def forward(
        self,
        images: Sequence[torch.Tensor],
        image_masks: Sequence[torch.BoolTensor],
        state: torch.Tensor,
        actions: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        time: Optional[torch.Tensor] = None,
    ):
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        cond_tokens = self.encoder(images, image_masks, state)

        v_t = self.decoder(x_t, time, cond_tokens=cond_tokens)

        loss = F.mse_loss(u_t, v_t, reduction="mean")

        return PI0Small_VAOutput(
            loss=loss,
            extra_metrics={}
        )

    def predict_actions(
        self,
        images: Sequence[torch.Tensor],
        image_masks: Sequence[torch.BoolTensor],
        state: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        time: Optional[torch.Tensor] = None,
        denoise_num_steps: int = 10,
        **kwargs,
    ):
        device = state.device
        bsize = state.shape[0]

        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        cond_tokens = self.encoder(images, image_masks, state)

        dt = -1.0 / denoise_num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.decoder(x_t, expanded_time, cond_tokens)

            # Euler step
            x_t += dt * v_t
            time += dt
        return x_t
