# Wall-X

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**Wall-X** is an advanced Vision-Language-Action (VLA) model built on Qwen2.5-VL with custom noise scheduling and optional Mixture of Experts (MoE) support. It uses Flow Matching for continuous action generation.

- **Type**: VLA (Vision-Language-Action)
- **Architecture**: Custom Qwen2.5-VL with MoE options
- **Training**: Flow Matching with Beta noise scheduling

### Key Features

- **Custom Qwen2.5-VL**: Extended architecture with action processing
- **MoE Support**: Optional Mixture of Experts for attention and MLP
- **Beta Noise Scheduler**: Configurable noise schedule (alpha=1.5, beta=1.0)
- **SO(3) Rotation Support**: Native support for rotation representations

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `chunk_size` | int | 32 | Action sequence length |
| `max_action_dim` | int | 32 | Maximum action dimension |
| `max_state_dim` | int | 32 | Maximum state dimension |
| `num_experts` | int | 4 | Number of experts in MoE |
| `attention_moe` | bool | False | Enable MoE for attention |
| `mlp_moe` | bool | False | Enable MoE for MLP |
| `flow_loss_weight` | float | 1.0 | Flow matching loss weight |

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "/path/to/wall_x_base"
model_kwargs:
  chunk_size: 32
  max_action_dim: 32
  max_state_dim: 32
  flow_loss_weight: 1.0
  vl_config:
    num_experts: 4
    attention_moe: false
    mlp_moe: false
    noise_scheduler:
      beta_alpha: 1.5
      beta_beta: 1.0
      num_inference_timesteps: 5

processor_kwargs:
  action_mode: "delta_so3"
  key_mapping:
    images:
      - images_dict.head.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    actions: cartesian_so3_dict.cartesian_pose_command
    prompt: prompt
```

**Inference:**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("wall_x")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

inputs = processor(
    images=[head_img],
    state=robot_state,
    prompt="pick up the red cube"
)
actions = model.predict_actions(**inputs)
```

### File Structure

```
src/models/vla/wall_x/
├── __init__.py
├── configuration_wall_x.py
├── modeling_wall_x.py
├── processor_wall_x.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**Wall-X** 是基于 Qwen2.5-VL 构建的高级视觉-语言-动作 (VLA) 模型，具有自定义噪声调度和可选的专家混合 (MoE) 支持。使用 Flow Matching 进行连续动作生成。

- **类型**：VLA (Vision-Language-Action)
- **架构**：自定义 Qwen2.5-VL + MoE 选项
- **训练方法**：Flow Matching + Beta 噪声调度

### 核心特性

- **自定义 Qwen2.5-VL**：扩展架构支持动作处理
- **MoE 支持**：可选的注意力和 MLP 专家混合
- **Beta 噪声调度器**：可配置噪声调度 (alpha=1.5, beta=1.0)
- **SO(3) 旋转支持**：原生支持旋转表示

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `chunk_size` | int | 32 | 动作序列长度 |
| `max_action_dim` | int | 32 | 最大动作维度 |
| `max_state_dim` | int | 32 | 最大状态维度 |
| `num_experts` | int | 4 | MoE 专家数量 |
| `attention_moe` | bool | False | 注意力启用 MoE |
| `mlp_moe` | bool | False | MLP 启用 MoE |
| `flow_loss_weight` | float | 1.0 | Flow Matching 损失权重 |

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "/path/to/wall_x_base"
model_kwargs:
  chunk_size: 32
  max_action_dim: 32
  max_state_dim: 32
  flow_loss_weight: 1.0
  vl_config:
    num_experts: 4
    attention_moe: false
    mlp_moe: false
    noise_scheduler:
      beta_alpha: 1.5
      beta_beta: 1.0
      num_inference_timesteps: 5

processor_kwargs:
  action_mode: "delta_so3"
  key_mapping:
    images:
      - images_dict.head.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    actions: cartesian_so3_dict.cartesian_pose_command
    prompt: prompt
```

**推理：**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("wall_x")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

inputs = processor(
    images=[head_img],
    state=robot_state,
    prompt="拿起红色方块"
)
actions = model.predict_actions(**inputs)
```

### 文件结构

```
src/models/vla/wall_x/
├── __init__.py
├── configuration_wall_x.py
├── modeling_wall_x.py
├── processor_wall_x.py
└── README.md
```
