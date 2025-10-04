import re
import math
import numpy as np
from collections import OrderedDict
from typing import List, Tuple, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.distributions import LogisticNormal

from timm.models.vision_transformer import Mlp
from .configuration_rdt2 import RDT2Config
from vla.models.rdt2.vqvae.multivqvae import MultiVQVAE
from vla.models.rdt2.normalizer import LinearNormalizer
from vla.utils.hub import CompatiblePyTorchModelHubMixin

from transformers import (
    AutoProcessor, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLConfig, PreTrainedModel
)

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Norm
class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm) module.
    
    Paper:
    https://arxiv.org/abs/1910.07467
    
    Source:
    https://github.com/meta-llama/llama3/blob/main/llama/model.py
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

# Attention
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )


class Attention(nn.Module):
    """
    A self-attention layer with flash attention.
    
    Paper:
    https://arxiv.org/abs/1706.03762
    
    Reference:
    https://github.com/meta-llama/llama3/blob/main/llama/model.py
    """
    def __init__(self, config: dict):
        super().__init__()
        self.n_heads = config["num_heads"]
        self.n_kv_heads = self.n_heads if config["num_kv_heads"] is None else config["num_kv_heads"]
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError('num_heads should be divisible by num_kv_heads')
        self.n_rep = self.n_heads // self.n_kv_heads
        self.hidden_size = config["hidden_size"]
        if self.hidden_size % self.n_heads != 0:
            raise ValueError('hidden_size should be divisible by num_heads')
        self.head_size = self.hidden_size // self.n_heads

        self.wq = nn.Linear(
            self.hidden_size, 
            self.n_heads * self.head_size, 
            bias=False
        )
        self.wkv = nn.Linear(
            self.hidden_size, 
            self.n_kv_heads * self.head_size * 2, 
            bias=False
        )
        self.wo = nn.Linear(
            self.n_heads * self.head_size, 
            self.hidden_size, 
            bias=False
        )

        self.norm_eps = config["norm_eps"]
        self.norm_q = RMSNorm(self.head_size, eps=self.norm_eps)
        self.norm_k = RMSNorm(self.head_size, eps=self.norm_eps)

        self.use_flash_attn = config["use_flash_attn"]

        self.attn_scale = 1.0 / math.sqrt(self.head_size)

    def forward(
        self,
        x: torch.Tensor
    ):
        bs, seq_len, _ = x.shape   # (bs, seq_len, hidden_size), batch size, sequence length, hidden size

        xq = self.wq(x)
        xq = xq.view(bs, seq_len, self.n_heads, self.head_size)

        xkv = self.wkv(x)
        xkv = xkv.view(bs, seq_len, self.n_kv_heads, self.head_size, 2)
        xk, xv = xkv.unbind(-1)

        xq, xk = self.norm_q(xq), self.norm_k(xk)

        # Repeat k/v heads if n_kv_heads < n_heads
        xk = repeat_kv(
            xk, self.n_rep
        )  # (bs, seq_len, n_heads, head_size)
        xv = repeat_kv(
            xv, self.n_rep
        )  # (bs, seq_len, n_heads, head_size)

        xq = xq.transpose(1, 2)  # (bs, n_heads, seq_len, head_size)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        if self.use_flash_attn:
            output = F.scaled_dot_product_attention(
                query=xq,
                key=xk,
                value=xv,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=self.attn_scale,
            )
        else:
            scores = torch.matmul(xq, xk.transpose(2, 3)) * self.attn_scale
            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            output = torch.matmul(scores, xv)   # (bs, n_heads, seq_len, head_size)

        output = output.transpose(1, 2).contiguous().view(bs, seq_len, -1)
        return self.wo(output)


class CrossAttention(nn.Module):
    """
    A cross-attention layer with flash attention.
    
    Paper:
    https://arxiv.org/abs/1706.03762
    
    Reference:
    https://github.com/meta-llama/llama3/blob/main/llama/model.py
    """
    def __init__(self, config: dict):
        super().__init__()
        self.n_heads = config["num_heads"]
        self.n_kv_heads = self.n_heads if config["num_kv_heads"] is None else config["num_kv_heads"]
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError('num_heads should be divisible by num_kv_heads')
        self.n_rep = self.n_heads // self.n_kv_heads
        self.hidden_size = config["hidden_size"]
        if self.hidden_size % self.n_heads != 0:
            raise ValueError('hidden_size should be divisible by num_heads')
        self.head_size = self.hidden_size // self.n_heads

        self.wq = nn.Linear(
            self.hidden_size, 
            self.n_heads * self.head_size, 
            bias=False
        )
        self.wkv = nn.Linear(
            self.hidden_size, 
            self.n_kv_heads * self.head_size * 2, 
            bias=False
        )
        self.wo = nn.Linear(
            self.n_heads * self.head_size, 
            self.hidden_size, 
            bias=False
        )

        self.norm_eps = config["norm_eps"]
        self.norm_q = RMSNorm(self.head_size, eps=self.norm_eps)
        self.norm_k = RMSNorm(self.head_size, eps=self.norm_eps)

        self.use_flash_attn = config["use_flash_attn"]

        self.attn_scale = 1.0 / math.sqrt(self.head_size)

    def forward(
        self,
        x: torch.Tensor,
        c: Optional[torch.Tensor] = None,
        ck: Optional[torch.Tensor] = None,
        cv: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ):
        bs, seq_len, _ = x.shape   # (bs, seq_len, hidden_size), batch size, sequence length, hidden size
        
        xq = self.wq(x)
        xq = xq.view(bs, seq_len, self.n_heads, self.head_size)
        xq = self.norm_q(xq)

        if c is not None:
            _, c_len, _ = c.shape     # (bs, c_len, hidden_size), batch size, condition length, hidden size

            ckv = self.wkv(c)
            ckv = ckv.view(bs, c_len, self.n_kv_heads, self.head_size, 2)
            ck, cv = ckv.unbind(-1)

            ck = self.norm_k(ck)

        # Repeat k/v heads if n_kv_heads < n_heads
        ck = repeat_kv(
            ck, self.n_rep
        )  # (bs, c_len, n_heads, head_size)
        cv = repeat_kv(
            cv, self.n_rep
        )  # (bs, c_len, n_heads, head_size)

        xq = xq.transpose(1, 2)  # (bs, n_heads, seq_len, head_size)
        ck = ck.transpose(1, 2)  # (bs, n_heads, c_len, head_size)
        cv = cv.transpose(1, 2)  # (bs, n_heads, c_len, head_size)

        # Prepare attn mask (bs, c_len) to mask the condition
        if mask is not None:
            mask = mask.reshape(bs, 1, 1, -1)
            mask = mask.expand(-1, -1, seq_len, -1)

        if self.use_flash_attn:
            output = F.scaled_dot_product_attention(
                query=xq,
                key=ck,
                value=cv,
                attn_mask=mask,
                dropout_p=0.0,
                is_causal=False,
                scale=self.attn_scale,
            )
        else:
            scores = torch.matmul(xq, ck.transpose(2, 3)) * self.attn_scale
            if mask is not None:
                attn = attn.masked_fill_(mask.logical_not(), float('-inf'))
            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            output = torch.matmul(scores, cv)   # (bs, n_heads, seq_len, head_size)

        output = output.transpose(1, 2).contiguous().view(bs, seq_len, -1)
        return self.wo(output)

# Blocks
def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.

    Source:
    https://github.com/facebookresearch/DiT/blob/main/models.py
    """
    def __init__(self, hidden_size, frequency_embedding_size=256, dtype=torch.bfloat16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.dtype = dtype

    def timestep_embedding(self, t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(
                start=0, end=half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.to(self.dtype)

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class FeedForward(nn.Module):
    """
    A feed-forward network with SiLU activation.

    Reference:
    https://github.com/meta-llama/llama3/blob/main/llama/model.py
    """
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        multiple_of: int,
        ffn_dim_multiplier: Optional[float],
    ):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        # custom dim factor multiplier
        if ffn_dim_multiplier is not None:
            hidden_dim = int(ffn_dim_multiplier * hidden_dim)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(
            dim, hidden_dim, bias=False
        )
        self.w2 = nn.Linear(
            hidden_dim, dim, bias=False
        )
        self.w3 = nn.Linear(
            dim, hidden_dim, bias=False
        )

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class RDTBlock(nn.Module):
    """
    A RDT block with cross-attention conditioning.

    Reference:
    https://github.com/meta-llama/llama3/blob/main/llama/model.py
    """
    def __init__(self, layer_idx: int, config: dict):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config["hidden_size"]
        self.norm_eps = config["norm_eps"]

        self.attn_norm = RMSNorm(
            self.hidden_size, eps=self.norm_eps)
        self.attn = Attention(config)

        self.cross_norm = RMSNorm(
            self.hidden_size, eps=self.norm_eps)
        self.cond_norm = RMSNorm(
            self.hidden_size, eps=self.norm_eps)
        self.cross_attn = CrossAttention(config)

        self.ffn_norm = RMSNorm(
            self.hidden_size, eps=self.norm_eps)
        self.ffn = FeedForward(
            dim=self.hidden_size,
            hidden_dim=4*self.hidden_size,
            multiple_of=config["multiple_of"],
            ffn_dim_multiplier=config["ffn_dim_multiplier"],
        )

        adaLN_from = self.hidden_size
        adaLN_from += self.hidden_size # proprio state

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(adaLN_from, 9*self.hidden_size, bias=True)
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: Optional[torch.Tensor] = None,
        ck: Optional[torch.Tensor] = None,
        cv: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            t: (B, D * 2)
        """
        assert t.shape[1] == 2 * self.hidden_size, \
            f"Expected t shape to be (B, {2 * self.hidden_size}), " \

        # Adaptive Layer Normalization
        shift_attn, scale_attn, gate_attn, \
            shift_cross, scale_cross, gate_cross, \
            shift_mlp, scale_mlp, gate_mlp \
            = self.adaLN_modulation(t).chunk(9, dim=1)
        # Self-attention
        h = x + gate_attn.unsqueeze(1) * self.attn(
            modulate(self.attn_norm(x), shift_attn, scale_attn))
        # Cross-attention
        if c is not None:
            h = h + gate_cross.unsqueeze(1) * self.cross_attn(
                modulate(self.cross_norm(h), shift_cross, scale_cross),
                c=self.cond_norm(c), mask=mask)
        else:
            h = h + gate_cross.unsqueeze(1) * self.cross_attn(
                modulate(self.cross_norm(h), shift_cross, scale_cross),
                ck=ck, cv=cv, mask=mask)
        # Feed-forward
        out = h + gate_mlp.unsqueeze(1) * self.ffn(
            modulate(self.ffn_norm(h), shift_mlp, scale_mlp))
        return out


class FinalLayer(nn.Module):
    """
    The final layer of RDT.
    """
    def __init__(self, output_size, config):
        super().__init__()
        self.hidden_size = config["hidden_size"]
        self.norm_eps = config["norm_eps"]
        self.output_size = output_size

        self.ffn_norm = RMSNorm(
            self.hidden_size, eps=self.norm_eps)
        self.ffn = Mlp(
            in_features=self.hidden_size,
            hidden_features=self.hidden_size*4,
            out_features=self.output_size,
            act_layer=nn.SiLU, drop=0.0
        )

        adaLN_from = self.hidden_size
        adaLN_from += self.hidden_size # proprio state

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(adaLN_from, 2*self.hidden_size, bias=True)
        )

    def forward(
            self,
            x: torch.Tensor,
            t: torch.Tensor
        ):
        """
        Args:
            t: (B, D + hidden_size)
        """
        shift, scale = self.adaLN_modulation(t).chunk(2, dim=1)
        x = modulate(self.ffn_norm(x), shift, scale)
        x = self.ffn(x)
        return x

# Pos_emb
def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos):
    """
    Get 1D positional embedding in the form of sin and cos.
    
    Paper:
    https://arxiv.org/abs/1706.03762
    
    Source:
    https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py
    
    Args:
        embed_dim (int): output dimension for each position.
        pos (ndarray | list): a list of positions to be encoded, size (M,).
    Returns:
        out (ndarray): resulting positional embedding, size (M, D).
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


def get_nd_sincos_pos_embed_from_grid(embed_dim: int, grid_sizes):
    """
    Get ND positional embedding from grid sizes.
    All dimensions are summed up for factorization.
    
    Paper:
    https://arxiv.org/abs/2307.06304
    
    Args:
        embed_dim (int): output dimension for each position.
        grid_sizes (tuple): grids sizes in each dimension, length = K.
            If some grid size is lower than 1, we do not add any positional embedding.
    Returns:
        out (ndarray): resulting positional embedding, size (grid_sizes[0], ..., grid_sizes[K-1], D).
    """
    # We sum up all dimensions for factorization
    emb = np.zeros(grid_sizes + (embed_dim,))
    for size_idx, grid_size in enumerate(grid_sizes):
        # For grid size of 1, we do not need to add any positional embedding
        if grid_size <= 1:
            continue
        pos = np.arange(grid_size)
        posemb_shape = [1] * len(grid_sizes) + [embed_dim]
        posemb_shape[size_idx] = -1
        emb += get_1d_sincos_pos_embed_from_grid(embed_dim, pos).reshape(posemb_shape)
    return emb


def get_multimodal_pos_embed(embed_dim: int, mm_lens: OrderedDict):
    """
    Generate position embeddings for multimodal inputs. 
    
    Args:
        mm_lens (OrderedDict): an OrderedDict containing 
            (modality name, modality token length) pairs.
            For `"image"` modality, the value can be a multi-dimensional tuple.
            If the length < 0, it means there is no position embedding for the modality or grid.
    Returns:
        out (ndarray): positional embeddings for multimodal inputs, size (seq_len, embed_dim).
    """
    # Get total length
    tot_len = 0
    for modality, cond_len in mm_lens.items():
        if modality == "image" and \
            (isinstance(cond_len, tuple) or isinstance(cond_len, list)):
            tot_len += np.prod([abs(x) for x in cond_len])
        else:
            tot_len += abs(cond_len)
    
    num_modalities = len(mm_lens)
    if num_modalities > 1:
        # Embed modality information
        modality_pos_embed = get_1d_sincos_pos_embed_from_grid(
            embed_dim, np.arange(num_modalities))
        
    # Get embeddings for positions inside each modality
    pos_emb = np.zeros((tot_len, embed_dim))
    start_pos = 0
    for idx, (modality, cond_len) in enumerate(mm_lens.items()):
        if modality == "image" and \
            (isinstance(cond_len, tuple) or isinstance(cond_len, list)):
            all_grid_sizes = tuple([abs(x) for x in cond_len])
            embed_grid_sizes = tuple([x if x > 0 else 1 for x in cond_len])
            pos_embed_i_ = get_nd_sincos_pos_embed_from_grid(
                embed_dim, embed_grid_sizes)
            pos_embed_i = np.zeros(all_grid_sizes + (embed_dim,))
            pos_embed_i += pos_embed_i_
            pos_embed_i = pos_embed_i.reshape((-1, embed_dim))
        else:
            pos_embed_i_ = get_1d_sincos_pos_embed_from_grid(
                embed_dim, np.arange(cond_len)) if cond_len > 1 else 0
            pos_embed_i = np.zeros((abs(cond_len), embed_dim))
            pos_embed_i += pos_embed_i_
        
        if num_modalities > 1:
            pos_embed_i += modality_pos_embed[idx]
        # Aggregate the positional embeddings
        pos_emb[start_pos:start_pos + len(pos_embed_i)] = pos_embed_i
        start_pos += len(pos_embed_i)
    
    return pos_emb


# RDT model
class RDT(nn.Module):
    """
    Class for Robotics Diffusion Transformers.
    """
    def __init__(
        self,
        horizon: int,
        output_size: int,
        config: dict,
        x_pos_emb_config: List[Tuple],
        lang_pos_emb_config: List[Tuple],
        max_lang_len: int,
        img_pos_emb_config: List[Tuple],
        max_img_len: int,
        dtype=torch.bfloat16
    ):
        super().__init__()
        self.horizon = horizon
        self.hidden_size = config["hidden_size"]
        self.n_heads = config["num_heads"]
        self.dtype = dtype

        self.t_embedder = TimestepEmbedder(self.hidden_size, dtype=dtype)

        # Create each RDT layer
        self.depth = config["depth"]
        self.blocks = nn.ModuleList([
            RDTBlock(layer_idx, config=config)
            for layer_idx in range(self.depth)
        ])
        self.final_layer = FinalLayer(output_size, config=config)

        # Append learnable tokens to the input action sequence
        self.num_register_tokens = config.get(
            "num_register_tokens", 4
        )
        self.register_tokens = nn.Parameter(
            torch.randn(1, self.num_register_tokens, self.hidden_size)
        )

        # Required: positional embeddings for action
        self.x_pos_emb_config = x_pos_emb_config
        
        # Optional: positional embeddings for language
        # self.lang_pos_emb_config = lang_pos_emb_config
        # self.lang_pos_emb = nn.Parameter(torch.zeros(
        #     1, max_lang_len, self.hidden_size)) \
        #         if lang_pos_emb_config is not None else None
        
        # Optional: positional embeddings for image
        self.img_pos_emb_config = img_pos_emb_config
        self.img_pos_emb = nn.Parameter(torch.zeros(
            1, max_img_len, self.hidden_size)) \
                if img_pos_emb_config is not None else None
        
        # Required: positional embeddings for state
        self.state_pos_emb_config = [
            ("state", 1)
        ]
        self.x_pos_emb = nn.Parameter(torch.zeros(
            1, self.horizon + self.num_register_tokens, self.hidden_size))
        
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize linear layers
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize pos_emb by sin-cos embeddings
        x_pos_emb = get_multimodal_pos_embed(
            embed_dim=self.hidden_size,
            mm_lens=OrderedDict(self.x_pos_emb_config)
        )
        self.x_pos_emb.data.copy_(
            torch.from_numpy(x_pos_emb).float().unsqueeze(0))

        # if self.lang_pos_embed is not None:
        #     lang_pos_emb = get_multimodal_pos_embed(
        #         embed_dim=self.hidden_size,
        #         mm_lens=OrderedDict(self.lang_pos_emb_config)
        #     )
        #     self.lang_pos_emb.data.copy_(
        #         torch.from_numpy(lang_pos_emb).float().unsqueeze(0))

        if self.img_pos_emb is not None:
            img_pos_embed = get_multimodal_pos_embed(
                embed_dim=self.hidden_size,
                mm_lens=OrderedDict(self.img_pos_emb_config)
            ) # (L_img, D)
            self.img_pos_emb.data.copy_(
                torch.from_numpy(img_pos_embed).float().unsqueeze(0))

        state_pos_emb = get_multimodal_pos_embed(
            embed_dim=self.hidden_size,
            mm_lens=OrderedDict(self.state_pos_emb_config)
        )
        self.state_pos_emb = nn.Parameter(
            torch.from_numpy(state_pos_emb).float().unsqueeze(0)
        ) # (1, D)

        # Initialize timestep embedding MLP
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in RDT blocks
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.ffn.fc2.weight, 0)
        nn.init.constant_(self.final_layer.ffn.fc2.bias, 0)

        # Move all the params to given data type
        self.to(self.dtype)

    def forward(
        self, 
        x: torch.Tensor, 
        t: torch.Tensor, 
        lang_c: Optional[torch.Tensor] = None, 
        lang_c_kv: Optional[List[Tuple[torch.Tensor]]] = None, 
        img_c: Optional[torch.Tensor] = None, 
        state_c: Optional[torch.Tensor] = None, 
        lang_mask: Optional[torch.Tensor] = None, 
        img_mask: Optional[torch.Tensor] = None
    ):
        """
        Forward pass of RDT.

        Args:
            x: (B, T + 1, D)
                T means action_chunk_size
            t: (B,) or (1,), diffusion timesteps.
            lang_c: (B, depth, L_lang, D) or None, language condition tokens (variable length),
                dimension D is assumed to be the same as the hidden size.
            lang_c_kv: (B, depth, L_lang, 2, D) or None, language condition key and value tokens (variable length),
                dimension D is assumed to be the same as the hidden size.
            img_c: (B, L_img, D) or None, image condition tokens (fixed length),
                dimension D is assumed to be the same as the hidden size.
            state_c: (B, 1, D) or None, state condition tokens (fixed length),
            lang_mask: (B, L_lang) or None, language condition mask (True for valid).
            img_mask: (B, L_img) or None, image condition mask (True for valid).
        """
        t = self.t_embedder(t) # (B, D) or (1, D)
        if t.shape[0] == 1:
            t = t.expand(x.shape[0], -1)    # (B, D)

        assert state_c is not None, "State condition must be provided."
        state_c = state_c + self.state_pos_emb # (B, 1, D)

        t = torch.cat([t.unsqueeze(1), state_c], dim=1).reshape(x.shape[0], self.hidden_size * 2) # (B, D * 2)

        r = self.register_tokens.expand(x.shape[0], -1, -1)
        # Pack [x, r]
        x = torch.cat([x, r], dim=1)

        # Add positional embeddings
        x = x + self.x_pos_emb
        # Note that the lang is of variable length
        # Since postion id is added by the Qwen2.5-VL-7B-Instruct
        # we don't need to add it here
        # lang_c = lang_c + self.lang_pos_emb[:, :lang_c.shape[1]]
        if img_c is not None and self.img_pos_emb is not None:
            img_c = img_c + self.img_pos_emb
        
        conds = [lang_c_kv or lang_c]
        masks = [lang_mask]
        if self.img_pos_emb is not None:
            conds.append(img_c)
            masks.append(img_mask)
        
        num_conds = len(conds)
        for i, block in enumerate(self.blocks):
            c, mask = conds[i % num_conds], masks[i % num_conds]
            ck, cv = None, None
            if isinstance(c, List):
                ck, cv = c[i % len(c)]
                c = None
                ck = ck.transpose(1, 2) # (bs, n_kv_heads, seq_len, head_size)
                cv = cv.transpose(1, 2) # (bs, n_kv_heads, seq_len, head_size)
            elif c.dim() == 4:
                # its per layer language condition
                c = c[:, i]
            x = block(x, t, c, ck, cv, mask=mask)
        x = self.final_layer(x, t)

        # Unpack [x, r]
        x = x[:, :-self.num_register_tokens]

        return x

class RDTRunner(
        nn.Module,
        CompatiblePyTorchModelHubMixin,
        repo_url="https://huggingface.co/robotics-diffusion-transformer/rdt-1b"
    ):
    def __init__(
        self,
        action_dim: int,
        pred_horizon: int,
        config: dict,
        act_pos_emb_config: list[tuple],
        lang_token_dim: Optional[int] = None,
        img_token_dim: Optional[int] = None,
        lang_pos_emb_config: Optional[list[tuple]] = None,
        max_lang_len: Optional[int] = None,
        img_pos_emb_config: Optional[list[tuple]] = None,
        max_img_len: Optional[int] = None,
        state_dim: Optional[int] = None,
        dtype=torch.bfloat16
    ):
        super(RDTRunner, self).__init__()
        # Create the diffusion model
        hidden_size = config['rdt']['hidden_size']
        self.model = RDT(
            horizon=pred_horizon,
            output_size=action_dim,
            config=config['rdt'],
            x_pos_emb_config=act_pos_emb_config,
            lang_pos_emb_config=lang_pos_emb_config,
            max_lang_len=max_lang_len,
            img_pos_emb_config=img_pos_emb_config,
            max_img_len=max_img_len,
            dtype=dtype,
        )

        # If you directly use the embeds from VLM
        # then you don't need to adapt the conditional inputs
        self.lang_adaptor = self.img_adaptor = None 
        if config.get('lang_adaptor', None) is not None:
            # Create adpators for various conditional inputs
            self.lang_adaptor = self.build_condition_adapter(
                config['lang_adaptor'],
                in_features=lang_token_dim,
                out_features=hidden_size
            )
        if config.get('img_adaptor', None) is not None:
            self.img_adaptor = self.build_condition_adapter(
                config['img_adaptor'],
                in_features=img_token_dim,
                out_features=hidden_size
            )

        # For RDT as action expert,
        # the action and state adaptor are stull required
        self.act_adaptor = self.build_condition_adapter(
            config['act_adaptor'],
            in_features=action_dim,
            out_features=hidden_size
        )

        self.state_adaptor = self.build_condition_adapter(
            config['state_adaptor'],
            in_features=state_dim, # no mask actually
            out_features=hidden_size
        )

        # Create the noise scheduler
        noise_scheduler_config = config['noise_scheduler']
        self.num_inference_timesteps = noise_scheduler_config['num_inference_timesteps']
        # We use logit-normal as it works better in practice
        self.timestep_sampler = LogisticNormal(0, 1)

        self.pred_horizon = pred_horizon
        self.action_dim = action_dim

        print(f"RDT params: {sum([p.numel() for p in self.model.parameters()])}")
        print("Diffusion params: %e" % sum(
            [p.numel() for p in self.model.parameters()] +
            [p.numel() for p in self.lang_adaptor.parameters()] \
                if self.lang_adaptor is not None else [] +
            [p.numel() for p in self.img_adaptor.parameters()] \
                if self.img_adaptor is not None else [] +
            [p.numel() for p in self.act_adaptor.parameters()] +
            [p.numel() for p in self.state_adaptor.parameters()]
        ))
    
    def sample_timesteps(self, batch_size, device):
        # We only use y0 since y0 + y1 = 1
        return self.timestep_sampler.sample((batch_size,))[:, 0].to(device)

    def build_condition_adapter(
        self, projector_type, in_features, out_features):
        projector = None
        if projector_type == 'linear':
            projector = nn.Linear(in_features, out_features)
        else:
            mlp_silu_match = re.match(r'^mlp(\d+)x_silu$', projector_type)
            if mlp_silu_match:
                mlp_depth = int(mlp_silu_match.group(1))
                modules = [nn.Linear(in_features, out_features)]
                for _ in range(1, mlp_depth):
                    modules.append(nn.SiLU())
                    modules.append(nn.Linear(out_features, out_features))
                projector = nn.Sequential(*modules)

        if projector is None:
            raise ValueError(f'Unknown projector type: {projector_type}')

        return projector

    def adapt_conditions(self, lang_tokens, img_tokens, action_tokens, state_tokens):
        '''
        lang_tokens: (batch_size, depth, lang_len, lang_token_dim) or (batch_size, lang_len, lang_token_dim)
        img_tokens: (batch_size, img_len, img_token_dim)
        action_tokens: (batch_size, horizon, action_token_dim)

        return: adapted (..., hidden_size) for all input tokens
        '''
        adapted_lang = self.lang_adaptor(lang_tokens) \
            if lang_tokens is not None else None
        adapted_img = self.img_adaptor(img_tokens) \
            if img_tokens is not None else None
        
        adapted_action = self.act_adaptor(action_tokens) \
            if action_tokens is not None else None
        adapted_state = self.state_adaptor(state_tokens)

        return adapted_lang, adapted_img, adapted_action, adapted_state

    def _prepare_condition_inputs(
        self,
        lang_cond: Optional[torch.Tensor] = None,
        lang_kv_cache: Optional[torch.Tensor] = None,
        lang_attn_mask: Optional[torch.Tensor] = None,
        img_cond: Optional[torch.Tensor] = None,
        state_cond: Optional[torch.Tensor] = None,
    ):
        condition_inputs = {}
        
        # NOTE: ensure only one of lang_c or lang_c_kv is provided
        if lang_kv_cache is not None:
            condition_inputs["lang_c_kv"] = lang_kv_cache
        else:
            condition_inputs["lang_c"] = lang_cond
        
        condition_inputs["lang_mask"] = lang_attn_mask
        condition_inputs["img_c"] = img_cond
        condition_inputs["state_c"] = state_cond
        
        return condition_inputs

    def conditional_sample(
        self,
        state_cond: Optional[torch.Tensor],
        noisy_action: Optional[torch.Tensor] = None,
        lang_cond: Optional[torch.Tensor] = None,
        lang_kv_cache: Optional[torch.Tensor] = None,
        lang_attn_mask: Optional[torch.Tensor] = None,
        img_cond: Optional[torch.Tensor] = None,
    ):
        '''
        Args:
            lang_cond: language conditional data, (batch_size, lang_len, hidden_size).
            lang_attn_mask: (batch_size, lang_len), a mask for valid language tokens,
                which should be True-False bool tensor.
            img_cond: image conditional data, (batch_size, img_len, hidden_size).
            state_cond: state conditional data, (batch_size, 1, hidden_size).
            noisy_action: (batch_size, horizon, action_dim), optional,
                if provided, will be used as the initial noisy action for sampling.
                If not provided, a random noise will be generated.

        return: (batch_size, horizon, action_dim)
        '''
        batch_size = state_cond.shape[0]
        device = state_cond.device
        dtype = state_cond.dtype
        if noisy_action is None:
            noisy_action = torch.randn(
                size=(batch_size, self.pred_horizon, self.action_dim),
                dtype=dtype, device=device)

        condition_inputs = self._prepare_condition_inputs(
            lang_cond=lang_cond,
            lang_kv_cache=lang_kv_cache,
            lang_attn_mask=lang_attn_mask,
            img_cond=img_cond,
            state_cond=state_cond,
        )

        # Solve the ODE
        timestep = torch.tensor([0.0], dtype=dtype, device=device)
        step_size = 1.0 / self.num_inference_timesteps
        for _ in range(self.num_inference_timesteps):
            # Prepare action trajectory
            action_traj = self.act_adaptor(noisy_action)

            # Predict the model output
            model_output = self.model(
                x=action_traj,
                t=timestep,
                **condition_inputs
            )

            # 1-order Euler integration
            noisy_action = model_output * step_size + noisy_action
            timestep += step_size

        return noisy_action

    # ========= Train  ============
    def compute_loss(
        self,
        state_tokens: torch.Tensor,
        action_gt : torch.Tensor,
        lang_tokens: Optional[torch.Tensor] = None,
        lang_kv_cache: Optional[torch.Tensor] = None,
        lang_attn_mask: Optional[torch.Tensor] = None,
        img_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        '''
        Args:
            lang_tokens: (batch_size, depth, lang_len, lang_token_dim) or (batch_size, lang_len, lang_token_dim)
            lang_attn_mask: (batch_size, lang_len), a mask for valid language tokens,
                which should be True-False bool tensor.
            img_tokens: (batch_size, img_len, img_token_dim)
            state_tokens: (batch_size, 1, state_dim)
            action_gt: (batch_size, horizon, action_dim), ground-truth actions for supervision

        Returns:
            loss_value, a scalar tensor
        '''
        batch_size = action_gt.shape[0]
        dtype = action_gt.dtype
        device = action_gt.device

        # Sample noise that we'll add to the actions
        noise = torch.randn(
            action_gt.shape, dtype=dtype, device=device
        )
        # Sample random diffusion timesteps
        timesteps = self.sample_timesteps(batch_size, device)
        broadcasted_timesteps = timesteps.view(-1, 1, 1)
        # Add noise to the clean actions
        # (this is the forward diffusion process)
        noisy_action = (action_gt * broadcasted_timesteps
                        + noise * (1 - broadcasted_timesteps))
        noisy_action = noisy_action.to(dtype=dtype)

        # Append the action mask to the input sequence
        # Align the dimension with the hidden size
        lang_cond, img_cond, action_traj, state_cond = self.adapt_conditions(
            lang_tokens, img_tokens, noisy_action, state_tokens
        )
        condition_inputs = self._prepare_condition_inputs(
            lang_cond=lang_cond,
            lang_kv_cache=lang_kv_cache,
            lang_attn_mask=lang_attn_mask,
            img_cond=img_cond,
            state_cond=state_cond,
        )
        # Predict the denoised result
        pred = self.model(
            x=action_traj,
            t=timesteps,
            **condition_inputs
        )

        # Compute the ground-truth velocity
        target = action_gt - noise

        # print(f"pred shape: {pred.shape}, target shape: {target.shape}")

        loss = F.mse_loss(pred, target)
        return loss

    def predict_velocity(
        self,
        lang_tokens: torch.Tensor,
        lang_kv_cache: torch.Tensor,
        lang_attn_mask: torch.Tensor,
        img_tokens: torch.Tensor,
        state_tokens: torch.Tensor,
        noisy_action: torch.Tensor,
        timesteps: torch.Tensor
    ) -> torch.Tensor:
        '''
        Args:
            lang_tokens: (batch_size, depth, lang_len, lang_token_dim) or (batch_size, lang_len, lang_token_dim)
            lang_attn_mask: (batch_size, lang_len), a mask for valid language tokens,
                which should be True-False bool tensor.
            img_tokens: (batch_size, img_len, img_token_dim)
            state_tokens: (batch_size, state_history_len, hidden_size),
                state conditional data, if available.
            noisy_action: (batch_size, horizon, action_dim), noisy action sequence
            timesteps: (batch_size,), diffusion timesteps for the noisy action

        Returns:
            (batch_size, horizon, action_dim), predicted diffusion velocity
        '''
        lang_cond, img_cond, noisy_action_input, state_cond = self.adapt_conditions(
            lang_tokens, img_tokens, noisy_action, state_tokens
        )
        condition_inputs = self._prepare_condition_inputs(
            lang_cond=lang_cond,
            lang_kv_cache=lang_kv_cache,
            lang_attn_mask=lang_attn_mask,
            img_cond=img_cond,
            state_cond=state_cond,
        )
        return self.model(
            x=noisy_action_input,
            t=timesteps,
            **condition_inputs
        )

    # ========= Inference  ============
    @torch.no_grad()
    def predict_action(
        self,
        lang_tokens: Optional[torch.Tensor] = None,
        lang_kv_cache: Optional[torch.Tensor] = None,
        lang_attn_mask: Optional[torch.Tensor] = None,
        img_tokens: Optional[torch.Tensor] = None,
        state_tokens: Optional[torch.Tensor] = None,
        noisy_action: Optional[torch.Tensor] = None,
    ):
        '''
        Args:
            lang_tokens: (batch_size, depth, lang_len, lang_token_dim)
            lang_attn_mask: (batch_size, lang_len), a mask for valid language tokens,
                which should be True-False bool tensor.
            img_tokens: (batch_size, img_len, img_token_dim)
            state_tokens: (batch_size, state_history_len, hidden_size),
                state conditional data, if available.
            noisy_action: (batch_size, horizon, action_dim), optional,
                if provided, will be used as the initial noisy action for sampling.
                If not provided, a random noise will be generated.

        Returns:
            (batch_size, horizon, action_dim), predicted action sequence
        '''
        # Prepare the state and conditions
        lang_cond, img_cond, _, state_cond = self.adapt_conditions(
            lang_tokens=lang_tokens,
            img_tokens=img_tokens,
            action_tokens=None,
            state_tokens=state_tokens
        )

        # Run sampling
        action_pred = self.conditional_sample(
            lang_cond=lang_cond,
            lang_kv_cache=lang_kv_cache,
            lang_attn_mask=lang_attn_mask,
            img_cond=img_cond,
            state_cond=state_cond,
            noisy_action=noisy_action,
        )

        return action_pred

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return self.compute_loss(*args, **kwargs)

def get_qwen2_5_vlconfig():
    qwen2_5_vlconfig = Qwen2_5_VLConfig(
        architectures=["Qwen2_5_VLForConditionalGeneration"],
        hidden_act="silu",
        hidden_size=3584,
        intermediate_size=18944,
        num_attention_heads=28,
        num_key_value_heads=4,
        num_hidden_layers=28,
        max_position_embeddings=128000,
        max_window_layers=28,
        bos_token_id=151643,
        eos_token_id=151645,
        image_token_id=151655,
        video_token_id=151656,
        vision_token_id=151654,
        vision_start_token_id=151652,
        vision_end_token_id=151653,
        vocab_size=152064,
        rope_theta=1_000_000.0,
        rope_scaling={"mrope_section":[16,24,24], "rope_type":"default", "type":"default"},
        rms_norm_eps=1e-6,
        attention_dropout=0.0,
        initializer_range=0.02,
        sliding_window=32768,
        use_cache=False,
        use_sliding_window=False,
        torch_dtype="bfloat16",
        vision_config={
            "depth": 32,
            "fullatt_block_indexes": [7, 15, 23, 31],
            "hidden_act": "silu",
            "hidden_size": 1280,
            "in_channels": 3,
            "in_chans": 3,
            "intermediate_size": 3420,
            "model_type": "qwen2_5_vl",
            "num_heads": 16,
            "out_hidden_size": 3584,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "spatial_patch_size": 14,
            "temporal_patch_size": 2,
            "tokens_per_second": 2,
            "torch_dtype": "bfloat16",
            "window_size": 112
        }
    )
    # qwen2_5_vlconfig.attn_implementation = "flash_attention_2"
    # qwen2_5_vlconfig._attn_implementation_autoset = False

    return qwen2_5_vlconfig

class RDT2Model(PreTrainedModel):
    """
    A wrapper class for RDT2 to be used as a policy model.
    """
    config_class = RDT2Config

    def __init__(
        self,
        config: RDT2Config,
    ):
        super().__init__(config)
        self.config = config
        # self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        #     "robotics-diffusion-transformer/RDT2-VQ",
        #     attn_implementation="flash_attention_2",
        #     torch_dtype=torch.bfloat16,
        # )
        self.vlm = Qwen2_5_VLForConditionalGeneration(config=get_qwen2_5_vlconfig())

        if self.config.use_fm_expert:
            self.vlm.eval()
            for param in self.vlm.parameters():
                param.requires_grad = False
            self.policy = RDTRunner.from_pretrained("robotics-diffusion-transformer/RDT2-FM")
  
        self.vl_processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=True)
        self.action_tokenizer = MultiVQVAE.from_pretrained("robotics-diffusion-transformer/RVQActionTokenizer").eval()

        self.vl_processor.tokenizer.add_special_tokens(
            {"additional_special_tokens": ["<action>"]},
            replace_additional_special_tokens=False,
        )

    # def apply_lora(self, model, lora_config):
    #     if lora_config.target_modules is None:
    #         lora_config.target_modules = [
    #             "down_proj",
    #             "o_proj",
    #             "k_proj",
    #             "q_proj",
    #             "gate_proj",
    #             "up_proj",
    #             "v_proj",
    #         ]
        
    #     peft_config = LoraConfig(
    #         r=lora_config.r,
    #         lora_alpha=lora_config.alpha,
    #         target_modules=lora_config.target_modules,
    #         lora_dropout=lora_config.dropout,
    #         init_lora_weights="gaussian",
    #         inference_mode=False,
    #     )

    #     model.add_adapter(peft_config)
    #     model.enable_adapters()
    #     model = prepare_model_for_kbit_training(model)
    #     model = get_peft_model(model, peft_config)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        if self.config.use_fm_expert:
            return self.select_action_fm(batch)
        else:
            return self.select_action_vq(batch)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        if self.config.use_fm_expert:
            return self.forward_fm(batch)
        else:
            return self.forward_vq(batch)

    def select_action_vq(self, batch: dict[str, Tensor]) -> Tensor:
        if getattr(self, "vl_processor", None) is None:
            self.vl_processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
            self.action_tokenizer = MultiVQVAE.from_pretrained("robotics-diffusion-transformer/RVQActionTokenizer").to(self.vlm.device).eval()
            self.normalizer = LinearNormalizer.load(self.config.normalizer_path).eval()
        self.eval()
        with torch.no_grad():
            inputs = self.prepare_vl_inputs(batch)

            # NOTE: +5 is a necessary hack to make sure the model can generate the action sequence
            # toggle do_sample=True for accelaration and determinstic sampling
            valid_action_id_length = (self.action_tokenizer.pos_id_len + self.action_tokenizer.rot_id_len + self.action_tokenizer.grip_id_len)
            batch_generated_ids = self.vlm.generate(**inputs, max_new_tokens=(valid_action_id_length + 2))

            # fetch the generated_ids
            assert torch.all(inputs["input_ids"] == batch_generated_ids[:, :inputs["input_ids"].shape[1]]), \
                "The input_ids is not the same as the generated_ids"
            batch_generated_ids = batch_generated_ids[:, inputs["input_ids"].shape[1]:]

            batch_action_ids = []
        
            # Get token IDs for markers
            quad_end_id = self.vl_processor.tokenizer.convert_tokens_to_ids("<|quad_end|>")
            
            action_ids = torch.zeros(valid_action_id_length, dtype=torch.long, device=batch_generated_ids.device)
            for generated_ids in batch_generated_ids:
                # Look for quad start/end markers
                quad_end_idx = (generated_ids == quad_end_id).nonzero(as_tuple=True)[0]
                
                if len(quad_end_idx) > 0 :
                    # Use first set of markers found
                    start_idx = 0
                    end_idx = quad_end_idx[0]
                    
                    # Extract tokens between markers
                    if end_idx - start_idx == valid_action_id_length:
                        action_ids = generated_ids[start_idx: end_idx]    

                batch_action_ids.append(action_ids)

            batch_action_ids = torch.stack(batch_action_ids, dim=0)
            # from vocab_size - 1 -> (vocab_size - vae.num_embeddings) map to 0 -> vae.num_embeddings
            action_tokens = self.vl_processor.tokenizer.vocab_size - (batch_action_ids + 1)
            # ensure action_tokens is within [0, vae.num_embeddings)
            action_tokens = torch.clamp(action_tokens, min=0, max=self.action_tokenizer.num_embeddings - 1)

            # replace with vae (float32)
            nsample = self.action_tokenizer.decode(action_tokens)

            trajectory = self.normalizer['action'].unnormalize(nsample)

        return trajectory


    def select_action_fm(self, batch: dict[str, Tensor]) -> Tensor:
        if getattr(self, "vl_processor", None) is None:
            self.vl_processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
            self.normalizer = LinearNormalizer.load(self.config.normalizer_path).eval()
        self.eval()
        with torch.no_grad():
            inputs = self.prepare_vl_inputs(batch)
            vlang_attn_mask = inputs["attention_mask"]
            vlang_attn_mask = vlang_attn_mask.to(self.device, dtype=torch.bool)

            outputs = self.vlm(
                **inputs,
                use_cache=True,
            )

            vlang_kv_cache = [
                outputs.past_key_values[i]
                for i in self.config.selected_layers
            ]

            # Predict the next action chunk given the inputs
            nsample = self.policy.predict_action(
                lang_kv_cache=vlang_kv_cache,
                lang_attn_mask=vlang_attn_mask,
                img_tokens=image_embeds,
                state_tokens=proprio,
            ) # torch.Tensor: (1, horizon, action_dim)
            trajectory = self.normalizer['action'].unnormalize(nsample) 
        
        return trajectory

    def forward_vq(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        loss_dict = {}
        output = self.vlm(**batch)
        loss = output.loss
        loss_dict["ce_loss"] = loss
        return loss, loss_dict

    def forward_fm(self, batch: dict[str, Tensor]) -> Tensor:
        with torch.no_grad():
            image_embeds = None
            lang_attn_mask = batch["vision_language_model_inputs"]["attention_mask"].to(dtype=torch.bool)
            outputs = self.vlm(
                **batch["vision_language_model_inputs"],
                use_cache=True,
            )
            
            selected_layers = self.config.selected_layers
            if isinstance(selected_layers, list):
                vlang_kv_cache = [
                    outputs.past_key_values[i]
                    for i in selected_layers
                ]
            else:
                vlang_kv_cache = [
                    outputs.past_key_values[selected_layers]]
        
        loss = self.policy(
            lang_kv_cache=vlang_kv_cache,
            lang_attn_mask=lang_attn_mask,
            img_tokens=image_embeds,
            state_tokens=batch["states"],
            action_gt=batch["actions"],
        )

        loss_dict = {"mse_loss": loss}

        return loss, loss_dict

    def prepare_vl_inputs(self, batch: dict[str, Tensor]):
        image = [batch["images"][cam].squeeze(0) for cam in ("left wrist", "right wrist")]
        image = torch.cat(image, dim=1)  # (H, W * 2, C)
        instruction = batch["prompt"]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": instruction}
                ]
            }
        ]
        text = self.vl_processor.apply_chat_template(messages, add_generation_prompt=False)
        # insert guidance tokens that is 'assistant: <|quad_start|>' after text
        # to ensure the model can generate the action sequence
        text += "<|im_start|>assistant\n<|quad_start|>"
        texts = [text]
        images = [[image]]
        inputs = self.vl_processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.vlm.device)
        return inputs

    def collect_fn(self, examples):
        texts = []
        images = []
        actions = []
        for example in examples:
            image = [example["images"][cam] for cam in ["left wrist", "right wrist"]]
            image = torch.cat(image, dim=1)  # (H, W * 2, C)
            action_token = self.action_tokenizer.encode(example["actions"].detach().unsqueeze(0)).squeeze(0) # 27
            action_input_ids = self.vl_processor.tokenizer.vocab_size - (action_token + 1)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": inst["prompt"]},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": f"<|quad_start|>{'<action>' * len(action_input_ids)}<|quad_end|>"}
                    ],
                },
            ]

            text = self.vl_processor.apply_chat_template(messages, add_generation_prompt=False)

            texts.append(text.strip())
            images.append([image])
            actions.append(action_input_ids)

        batch = self.vl_processor(text=texts, images=images, return_tensors="pt", padding=True)

        for i, (input_ids, action) in enumerate(zip(batch["input_ids"], actions)):
            action_idx = (
                input_ids
                == self.vl_processor.tokenizer.additional_special_tokens_ids[
                    self.vl_processor.tokenizer.additional_special_tokens.index("<action>")
                ]
            )
            input_ids[action_idx] = action
            batch["input_ids"][i] = input_ids

        labels = batch["input_ids"].clone()
        labels[labels == self.vl_processor.tokenizer.pad_token_id] = -100
        # labels[labels == image_token_id] = -100
        assistant_marker = "assistant"
        assistant_marker_id = self.vl_processor.tokenizer.convert_tokens_to_ids(
            assistant_marker
        )

        for i in range(labels.shape[0]):
            input_ids = batch["input_ids"][i].tolist()
            try:
                start_index = input_ids.index(assistant_marker_id)
            except ValueError:
                # TODO(bangguo): inspect the occurrence of this error
                start_index = len(input_ids)
            labels[i, : start_index - 1] = -100
        batch["labels"] = labels
        return batch