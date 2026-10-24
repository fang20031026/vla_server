# Inference building blocks copied from siglip_qfae_temporal/layers.py.
# Keep QueryEncoder math and state-dict names aligned with training.
"""Building blocks for temporal Stage A and its observation-only encoder API.

Default forwards return Tensors, preserving the original Stage-B API. Attention
is opt-in and diagnostic only; it is not a supervised task relevance map.
"""
from __future__ import annotations
import math
from typing import Optional
import torch
from torch import nn, Tensor
import torch.nn.functional as F

LN_EPS = 1e-6


class Mlp(nn.Module):
    def __init__(self, dim, mlp_ratio, drop):
        super().__init__()
        self.fc1 = nn.Linear(dim, int(dim * mlp_ratio))
        self.act = nn.GELU()
        self.fc2 = nn.Linear(int(dim * mlp_ratio), dim)
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, drop, attn_drop):
        super().__init__()
        self.norm_q1 = nn.LayerNorm(dim, eps=LN_EPS)
        self.norm_kv = nn.LayerNorm(dim, eps=LN_EPS)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        self.norm_q2 = nn.LayerNorm(dim, eps=LN_EPS)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim, eps=LN_EPS)
        self.mlp = Mlp(dim, mlp_ratio, drop)

    def forward(self, q, kv, kv_key_padding_mask=None, return_attention=False):
        if kv.ndim != 3 or q.ndim != 3 or kv.shape[0] != q.shape[0] or kv.shape[1] == 0:
            raise ValueError("q/kv must be nonempty aligned [B,N,D] tensors")
        mask = kv_key_padding_mask
        empty = torch.zeros(q.shape[0], device=q.device, dtype=torch.bool)
        if mask is not None:
            mask = mask.to(device=q.device, dtype=torch.bool)
            if mask.shape != kv.shape[:2]:
                raise ValueError("KV padding mask must match [B,N_kv]")
            empty = mask.all(-1)
            # MHA cannot softmax an all-masked row. Use a zero dummy for those
            # rows, then remove its contribution (including projection bias).
            kv = kv.masked_fill(mask[..., None], 0)
            mask = mask.clone()
            mask[empty, 0] = False
        qn, kvn = self.norm_q1(q), self.norm_kv(kv)
        a, weights = self.cross_attn(qn, kvn, kvn, key_padding_mask=mask,
                                    need_weights=return_attention, average_attn_weights=False)
        q = q + a.masked_fill(empty[:, None, None], 0)
        qn = self.norm_q2(q)
        q = q + self.self_attn(qn, qn, qn, need_weights=False)[0]
        q = q + self.mlp(self.norm_mlp(q))
        if return_attention:
            return q, weights.masked_fill(empty[:, None, None, None], 0)
        return q


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, drop, attn_drop):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=LN_EPS)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, eps=LN_EPS)
        self.mlp = Mlp(dim, mlp_ratio, drop)
    def forward(self, x):
        xn = self.norm1(x)
        x = x + self.attn(xn, xn, xn, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


def time_encoding(offsets: Tensor, dim: int, dtype: torch.dtype) -> Tensor:
    """Fixed sinusoidal frame offsets; t=0 adds no extra positional signal."""
    half = (dim + 1) // 2
    freq = torch.exp(-math.log(10000.) * torch.arange(half, device=offsets.device) / max(half, 1))
    phase = offsets.float()[:, None] * freq[None, :]
    encoding = torch.stack((phase.sin(), phase.cos() - 1), dim=-1).flatten(-2)
    return encoding[:, :dim].to(dtype)


class QueryEncoder(nn.Module):
    def __init__(self, vision_dim, num_query, cfg, language_dim=None):
        super().__init__()
        d = cfg.latent_dim
        # Canonical old checkpoint key. vision_proj is a non-registering alias.
        self.input_proj = nn.Linear(vision_dim, d)
        self.use_language = language_dim is not None
        if self.use_language:
            self.language_proj = nn.Linear(language_dim, d)
        self.query_tokens = nn.Parameter(torch.randn(num_query, d) * .02)
        self.blocks = nn.ModuleList([CrossAttentionBlock(d, cfg.num_heads, cfg.mlp_ratio,
                                    cfg.drop_rate, cfg.attn_drop_rate) for _ in range(cfg.encoder_depth)])
        self.norm = nn.LayerNorm(d, eps=LN_EPS)
        offsets = list(getattr(cfg, "visual_history_offsets", [0]))
        if not offsets or offsets[-1] != 0 or sorted(set(offsets)) != offsets or any(x > 0 for x in offsets):
            raise ValueError("visual_history_offsets must be unique, chronological, nonpositive, ending at 0")
        self._expected_visual_history_offsets = tuple(offsets)
        self.register_buffer("visual_history_offsets", torch.tensor(offsets, dtype=torch.long))

    @property
    def vision_proj(self):
        return self.input_proj

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        for suffix in ("weight", "bias"):
            old, new = prefix + "vision_proj." + suffix, prefix + "input_proj." + suffix
            if old in state_dict:
                if new in state_dict and not torch.equal(state_dict[old], state_dict[new]):
                    error_msgs.append(f"Conflicting QFAE projection aliases at {prefix}")
                else:
                    state_dict[new] = state_dict[old]
                state_dict.pop(old)
        history_key = prefix + "visual_history_offsets"
        # Transformers materializes meta models one parameter at a time using
        # assign=True. Missing siblings in that partial call are not a legacy
        # checkpoint; the model-level loader validates the complete key set.
        partial_assignment = local_metadata.get("assign_to_params_buffers", False) and len(state_dict) == 1
        expected = torch.tensor(self._expected_visual_history_offsets, dtype=torch.long, device="cpu")
        if history_key not in state_dict and not partial_assignment:
            if self._expected_visual_history_offsets == (0,):
                # Legacy checkpoints had no temporal contract.
                state_dict[history_key] = expected
            else:
                error_msgs.append("Legacy checkpoint has no visual history; explicit warm-start is required")
        elif history_key in state_dict and not torch.equal(state_dict[history_key].cpu(), expected):
            error_msgs.append("QFAE visual-history contract mismatch: configure identical history in Stage A/B")
        if not self.use_language and any(k.startswith(prefix + "language_proj.") for k in state_dict):
            error_msgs.append("Language-conditioned QFAE cannot load into vision-only Stage B: sender prompts must be wired first")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def forward(self, visual_feats, key_padding_mask=None, *, language_feats=None,
                language_padding_mask=None, return_attention=False, token_time_offsets=None):
        if visual_feats.ndim != 3:
            raise ValueError("visual_feats must be [B,N,D]")
        b, n, _ = visual_feats.shape
        vm = torch.zeros((b, n), dtype=torch.bool, device=visual_feats.device)
        if key_padding_mask is not None:
            if key_padding_mask.shape != (b, n):
                raise ValueError("Visual padding mask must match [B,N_vis]")
            vm = key_padding_mask.to(visual_feats.device).bool()
        v = self.input_proj(visual_feats.masked_fill(vm[..., None], 0).to(self.input_proj.weight.dtype))
        if token_time_offsets is not None:
            if token_time_offsets.shape != (n,):
                raise ValueError("token_time_offsets must have one offset per visual token")
            v = v + time_encoding(token_time_offsets.to(v.device), v.shape[-1], v.dtype)[None]
        elif self.visual_history_offsets.numel() > 1:
            raise ValueError("Temporal QFAE requires actual history tokens and token_time_offsets")
        kv, mask = v, vm
        if self.use_language:
            if language_feats is None or language_padding_mask is None:
                raise ValueError("Language QFAE requires text features AND text padding mask")
            if language_feats.ndim != 3 or language_feats.shape[0] != b:
                raise ValueError("language_feats must be [B,L,D_text]")
            lm = language_padding_mask.to(device=v.device, dtype=torch.bool)
            if lm.shape != language_feats.shape[:2] or lm.all(-1).any():
                raise ValueError("Text mask must match [B,L] and retain at least one token per sample")
            language_feats = language_feats.to(device=v.device, dtype=self.language_proj.weight.dtype)
            text = self.language_proj(language_feats.masked_fill(lm[..., None], 0))
            kv, mask = torch.cat((v, text), 1), torch.cat((vm, lm), 1)
        elif language_feats is not None:
            raise ValueError("Text supplied to an encoder built without language_dim")
        q = self.query_tokens[None].expand(b, -1, -1)
        attention = []
        for block in self.blocks:
            if return_attention:
                q, a = block(q, kv, mask, return_attention=True)
                attention.append(a[..., :n])
            else:
                q = block(q, kv, mask)
        z = self.norm(q)
        if return_attention:
            weights = torch.stack(attention).mean((0, 2, 3)) if attention else None
            return z, weights
        return z
