# RVQ-VAE

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**RVQ-VAE** (Residual Vector Quantized Variational Autoencoder) is an action tokenizer that encodes continuous action sequences into discrete tokens. It supports grouped action dimensions (position, rotation, gripper) with residual quantization.

- **Type**: AT (Action Tokenizer)
- **Architecture**: Conv1D Encoder-Decoder with Residual VQ
- **Training**: Reconstruction + Commitment + Codebook losses

### Key Features

- **Residual VQ**: Multi-layer residual quantization for better reconstruction
- **Grouped Actions**: Separate codebooks for position, rotation, gripper
- **Temporal Downsampling**: Configurable temporal compression rate
- **Geodesic Loss**: SO(3) rotation-aware reconstruction loss
- **Codebook Restart**: Automatic restart for unused codebook entries

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `chunk_size` | int | 32 | Action sequence length |
| `temp_down_rate` | int | 8 | Temporal downsampling rate |
| `max_action_dim` | int | 29 | Maximum action dimension |
| `codebook_dim` | int | 32 | Codebook embedding dimension |
| `codebook_cls` | int | 1024 | Number of codebook entries |
| `num_res_layer` | dict | {"pos": 6, "rot": 2, "grip": 1} | Residual layers per group |
| `rec_loss_weight` | float | 1.0 | Reconstruction loss weight |
| `commit_loss_weight` | float | 0.25 | Commitment loss weight |

### Action Groups

```python
actions_dim = {"pos": 9, "rot": 18, "grip": 2}
valid_actions = {
    'torso_xyz': [0, 3],
    'torso_so3': [3, 9],
    'left_arm_xyz': [9, 12],
    'left_arm_so3': [12, 18],
    'left_gripper': [18, 19],
    'right_arm_xyz': [19, 22],
    'right_arm_so3': [22, 28],
    'right_gripper': [28, 29]
}
```

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "rvqvae"
model_kwargs:
  chunk_size: 32
  temp_down_rate: 8
  max_action_dim: 29
  codebook_dim: 32
  codebook_cls: 1024
  num_res_layer:
    pos: 6
    rot: 2
    grip: 1

processor_kwargs:
  key_mapping:
    actions: cartesian_so3_dict.cartesian_pose_command
```

**Usage:**
```python
from src.models import ensure_model_registered
from transformers import AutoModel

ensure_model_registered("rvqvae")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

# Encode actions to tokens
tokens = model.encode(actions)  # (B, T//temp_down_rate, num_groups, num_res_layers)

# Decode tokens to actions
reconstructed = model.decode(tokens)  # (B, T, action_dim)
```

### File Structure

```
src/models/at/rvqvae/
├── __init__.py
├── configuration_rvqvae.py
├── modeling_rvqvae.py
├── processor_rvqvae.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**RVQ-VAE**（残差向量量化变分自编码器）是一个动作令牌化器，将连续动作序列编码为离散令牌。支持分组动作维度（位置、旋转、夹爪）和残差量化。

- **类型**：AT (动作令牌化器)
- **架构**：Conv1D 编码器-解码器 + 残差 VQ
- **训练方法**：重建损失 + 承诺损失 + 码本损失

### 核心特性

- **残差 VQ**：多层残差量化提升重建质量
- **分组动作**：位置、旋转、夹爪各自独立码本
- **时间下采样**：可配置的时间压缩率
- **测地线损失**：SO(3) 旋转感知的重建损失
- **码本重启**：自动重启未使用的码本条目

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `chunk_size` | int | 32 | 动作序列长度 |
| `temp_down_rate` | int | 8 | 时间下采样率 |
| `max_action_dim` | int | 29 | 最大动作维度 |
| `codebook_dim` | int | 32 | 码本嵌入维度 |
| `codebook_cls` | int | 1024 | 码本条目数量 |
| `num_res_layer` | dict | {"pos": 6, "rot": 2, "grip": 1} | 各组残差层数 |
| `rec_loss_weight` | float | 1.0 | 重建损失权重 |
| `commit_loss_weight` | float | 0.25 | 承诺损失权重 |

### 动作分组

```python
actions_dim = {"pos": 9, "rot": 18, "grip": 2}
valid_actions = {
    'torso_xyz': [0, 3],
    'torso_so3': [3, 9],
    'left_arm_xyz': [9, 12],
    'left_arm_so3': [12, 18],
    'left_gripper': [18, 19],
    'right_arm_xyz': [19, 22],
    'right_arm_so3': [22, 28],
    'right_gripper': [28, 29]
}
```

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "rvqvae"
model_kwargs:
  chunk_size: 32
  temp_down_rate: 8
  max_action_dim: 29
  codebook_dim: 32
  codebook_cls: 1024
  num_res_layer:
    pos: 6
    rot: 2
    grip: 1

processor_kwargs:
  key_mapping:
    actions: cartesian_so3_dict.cartesian_pose_command
```

**使用方法：**
```python
from src.models import ensure_model_registered
from transformers import AutoModel

ensure_model_registered("rvqvae")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

# 编码动作为令牌
tokens = model.encode(actions)  # (B, T//temp_down_rate, num_groups, num_res_layers)

# 解码令牌为动作
reconstructed = model.decode(tokens)  # (B, T, action_dim)
```

### 文件结构

```
src/models/at/rvqvae/
├── __init__.py
├── configuration_rvqvae.py
├── modeling_rvqvae.py
├── processor_rvqvae.py
└── README.md
```
