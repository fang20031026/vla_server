# Pi05Star RTC (Real-Time Chunking) 实现计划

## 目标
在 Pi05Star 模型中实现 RTC (Real-Time Chunking) 训练时数据增强，参考提供的 JAX 代码。

## 关键文件
- **修改**: `modeling_pi05star.py`
- **已完成**: `configuration_pi05star.py` (已添加 `training_time_rtc` 和 `rtc_max_delay` 参数)
- **修改**: `third_parts/transformers_replace/models/gemma/modeling_gemma.py`

## JAX 代码核心逻辑分析

```python
# 1. 采样 delay (从 0 到 max_delay 的均匀分布)
delay = jax.random.randint(delay_rng, (b,), 0, max_delay)

# 2. 创建 prefix_mask: 前 delay 个 timestep 为 True
prefix_mask = jnp.arange(ah)[None, :] < delay[:, None]  # (batch, action_horizon)

# 3. 对于 prefix 部分，time 设为 1.0 (即直接使用原始 action，不加噪声)
time = jnp.where(prefix_mask, 1.0, time[:, None])  # (batch, action_horizon)

# 4. 计算 noisy actions (prefix 部分为原始 action，postfix 部分为插值)
x_t = time[:, :, None] * action_chunk + (1 - time[:, :, None]) * noise

# 5. 计算 loss 时只考虑 postfix 部分
postfix_mask = jnp.logical_not(prefix_mask)[:, :, None]
loss = jnp.sum(loss * postfix_mask) / (jnp.sum(postfix_mask) + 1e-8)
```

## ⚠️ 重要: JAX 和 PyTorch 实现中 time 含义相反

| 实现 | 公式 | time=1.0 | time=0.0 |
|------|------|----------|----------|
| JAX | `x_t = time * actions + (1-time) * noise` | x_t = actions (干净) | x_t = noise |
| PyTorch | `x_t = time * noise + (1-time) * actions` | x_t = noise | x_t = actions (干净) |

**因此在 PyTorch 中，prefix 部分应设置 time=0.0（而非 JAX 中的 1.0）**

## 核心思想
- 随机选择前 delay 个 action 作为 "已执行" 的 prefix（不加噪声）
- 只在 postfix 部分计算 loss
- 这让模型学会在有 prefix 条件下预测后续 action

## 当前实现 vs RTC 差异

| 方面 | 当前实现 | RTC 实现 |
|------|----------|----------|
| time 维度 | `(batch,)` → `(batch, 1, 1)` | `(batch,)` → `(batch, action_horizon)` → `(batch, action_horizon, 1)` |
| time 值 | 所有 timestep 相同 | prefix 为 0.0，postfix 为采样值 |
| x_t 计算 | 所有 timestep 相同噪声比例 | prefix 为原始 action，postfix 为插值 |
| loss 计算 | 所有 timestep | 只计算 postfix 部分 |

---

## 修改计划

### 1. 在 `forward` 方法中添加 RTC 逻辑

**位置**: `modeling_pi05star.py` 约第 620-693 行

```python
def forward(self, ...):
    # ... 现有代码 ...

    if noise is None:
        noise = self.sample_noise(actions.shape, actions.device)

    if time is None:
        time = self.sample_time(actions.shape[0], actions.device)

    # ============ RTC 逻辑开始 ============
    if self.config.training_time_rtc and self.training:
        batch_size, action_horizon, action_dim = actions.shape

        # 采样 delay (从 0 到 rtc_max_delay)
        delay = torch.randint(
            0, self.config.rtc_max_delay,
            (batch_size,),
            device=actions.device
        )

        # 创建 prefix_mask: (batch, action_horizon)
        timestep_indices = torch.arange(action_horizon, device=actions.device)
        prefix_mask = timestep_indices[None, :] < delay[:, None]

        # 扩展 time 到 (batch, action_horizon)
        time_expanded = time[:, None].expand(batch_size, action_horizon).clone()

        # ⚠️ PyTorch 中 time=0.0 表示干净 actions (与 JAX 相反)
        # prefix 部分 time 设为 0.0，使 x_t = actions (干净)
        time_expanded = torch.where(prefix_mask, torch.zeros_like(time_expanded), time_expanded)

        # 计算 x_t: (batch, action_horizon, action_dim)
        # x_t = time * noise + (1 - time) * actions
        # 当 time=0.0 时，x_t = actions (prefix 为干净 actions)
        time_for_x = time_expanded[:, :, None]
        x_t = time_for_x * noise + (1 - time_for_x) * actions

        # 保存 postfix_mask 用于 loss 计算
        postfix_mask = ~prefix_mask  # (batch, action_horizon)
    else:
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        postfix_mask = None
        time_expanded = time  # 保持原有标量 time
    # ============ RTC 逻辑结束 ============

    u_t = noise - actions

    # ... 后续模型前向传播 ...
```

### 2. 修改 FM Loss 计算

**位置**: `modeling_pi05star.py` 约第 683-694 行

```python
# ==================== FM Loss ====================
suffix_out = suffix_out[:, -self.config.chunk_size:]
suffix_out = suffix_out.to(dtype=torch.float32)
suffix_out = suffix_out.to(dtype=self.action_out_proj.weight.dtype)

v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)

# RTC: 只计算 postfix 部分的 loss
if postfix_mask is not None:
    # postfix_mask: (batch, action_horizon) -> (batch, action_horizon, 1)
    postfix_mask_expanded = postfix_mask[:, :, None].float()

    # MSE loss per element
    fm_loss_per_elem = (u_t - v_t) ** 2

    # 只计算 postfix 部分的 mean
    fm_loss = (fm_loss_per_elem * postfix_mask_expanded).sum() / (postfix_mask_expanded.sum() + 1e-8)
else:
    fm_loss = F.mse_loss(u_t, v_t, reduction="mean")

extra_metrics["fm_loss"] = fm_loss.detach()
```

### 3. 修改 adaRMS 以支持 per-token timestep（论文要求）

**论文描述**:
> Modify the model architecture to allow for a different flow matching timestep for each action timestep. For a diffusion-transformer-like architecture, which uses adaLN-zero conditioning for the flow matching timestep, this is trivial — simply allow the scale, shift, and gate to differ between tokens. This does not change the number of learnable parameters.

#### 3.1 修改 GemmaRMSNorm

**文件**: `third_parts/transformers_replace/models/gemma/modeling_gemma.py`

**当前实现**:
```python
# cond: (batch, hidden_dim)
modulation = self.dense(cond)  # (batch, 3*hidden_dim)
modulation = modulation.unsqueeze(1)  # (batch, 1, 3*hidden_dim) - 所有 token 共享
```

**目标实现**:
```python
def forward(self, x, cond=None):
    dtype = x.dtype
    normed_inputs = self._norm(x)

    if cond is None or self.dense is None:
        normed_inputs = normed_inputs * (1.0 + self.weight.float())
        return normed_inputs.to(dtype), None

    # adaptive RMSNorm
    modulation = self.dense(cond)

    # Support per-token conditioning for RTC (Real-Time Chunking):
    # - If cond is (batch, hidden_dim), modulation is (batch, 3*hidden_dim) -> unsqueeze to broadcast
    # - If cond is (batch, seq, hidden_dim), modulation is (batch, seq, 3*hidden_dim) -> no unsqueeze
    if len(x.shape) == 3 and len(modulation.shape) == 2:
        modulation = modulation.unsqueeze(1)  # (batch, 1, 3*hidden_dim)
    # If modulation is already 3D, no unsqueeze needed

    scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
    normed_inputs = normed_inputs * (1 + scale.to(torch.float32)) + shift.to(torch.float32)
    return normed_inputs.to(dtype), gate.to(dtype)
```

#### 3.2 修改 embed_suffix 以支持 per-timestep time

**文件**: `modeling_pi05star.py`

```python
def embed_suffix(self, state, noisy_actions, timestep):
    """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing.

    Args:
        timestep: 可以是 (batch,) 或 (batch, action_horizon)
    """
    # 处理 per-timestep 的 time embedding
    if timestep.ndim == 1:
        # 标量 time: (batch,) -> (batch, hidden_dim)
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features,
            min_period=4e-3, max_period=4.0, device=timestep.device
        )
    else:
        # Per-timestep time: (batch, action_horizon)
        batch_size, action_horizon = timestep.shape
        # 展平处理
        timestep_flat = timestep.reshape(-1)  # (batch * action_horizon,)
        time_emb_flat = create_sinusoidal_pos_embedding(
            timestep_flat, self.action_in_proj.out_features,
            min_period=4e-3, max_period=4.0, device=timestep.device
        )
        # 恢复形状: (batch, action_horizon, hidden_dim)
        time_emb = time_emb_flat.reshape(batch_size, action_horizon, -1)

    time_emb = time_emb.type(dtype=timestep.dtype)

    # ... action embedding 保持不变 ...

    # time MLP
    time_emb = time_emb.to(dtype=self.time_mlp_in.weight.dtype)
    def time_mlp_func(time_emb):
        x = self.time_mlp_in(time_emb)
        x = F.silu(x)
        x = self.time_mlp_out(x)
        return F.silu(x)

    time_emb = self._apply_checkpoint(time_mlp_func, time_emb)
    # adarms_cond 现在可以是 (batch, hidden_dim) 或 (batch, action_horizon, hidden_dim)
    adarms_cond = time_emb

    # ... 其余代码保持不变 ...
```

#### 3.3 修改 forward 中的 time 参数传递

```python
# RTC 启用时，time_expanded 是 (batch, action_horizon)
# 直接传递给 embed_suffix
suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(
    state, x_t, time_expanded if postfix_mask is not None else time
)
```

---

## 注意事项

1. **训练时生效**: RTC 只在 `self.training and self.config.training_time_rtc` 时启用
2. **推理不受影响**: 推理时使用 `predict_actions`，仍使用标量 time
3. **数值稳定性**: 使用 `+ 1e-8` 防止除零
4. **dtype 一致性**: 确保 mask 和 tensor 的 dtype 兼容
5. **向后兼容**: GemmaRMSNorm 修改后仍支持原有的 2D cond 输入

## 修改文件汇总

| 文件 | 修改内容 |
|------|----------|
| `modeling_pi05star.py` | forward 中添加 RTC 逻辑，修改 embed_suffix 支持 per-timestep time |
| `third_parts/transformers_replace/models/gemma/modeling_gemma.py` | GemmaRMSNorm.forward 支持 3D cond 输入 |

## 配置使用示例

```yaml
model_kwargs:
  training_time_rtc: true
  rtc_max_delay: 5  # 最大 prefix 长度为 5
```
