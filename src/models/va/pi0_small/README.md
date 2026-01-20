# Pi0 Small

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**Pi0 Small** is a lightweight Vision-Action (VA) model for robot learning. It uses DINOv2 as the vision encoder and a Transformer Encoder-Decoder architecture with Flow Matching for action generation.

- **Type**: VA (Vision-Action)
- **Architecture**: DINOv2 + Transformer Encoder-Decoder
- **Training**: Flow Matching

### Key Features

- **Lightweight**: 12-layer Transformer with 384 hidden dim, suitable for real-time inference
- **DINOv2 Backbone**: Pre-trained vision encoder with optional spatial downsampling
- **State Splitting**: Supports splitting state into multiple tokens for fine-grained control
- **Multi-Camera**: Supports configurable number of image inputs

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `chunk_size` | int | 32 | Action sequence length |
| `max_state_dim` | int | 32 | Maximum state dimension |
| `max_action_dim` | int | 32 | Maximum action dimension |
| `vit_model_name` | str | "facebook/dinov2-small" | Vision encoder model |
| `num_image_inputs` | int | 3 | Number of camera inputs |
| `state_split` | bool | False | Enable state splitting |

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "pi0_small"
model_kwargs:
  chunk_size: 32
  max_action_dim: 32
  num_image_inputs: 3
  vit_model_name: "facebook/dinov2-small"

processor_kwargs:
  key_mapping:
    images:
      - images_dict.head.rgb
      - images_dict.left.rgb
      - images_dict.right.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    actions: cartesian_so3_dict.cartesian_pose_command
```

**Inference:**
```python
from src.models import ensure_model_registered
from transformers import AutoModel

ensure_model_registered("pi0_small")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

actions = model.predict_actions(
    images=[head_img, left_img, right_img],
    image_masks=[mask1, mask2, mask3],
    state=robot_state,
    denoise_num_steps=10
)
```

### File Structure

```
src/models/va/pi0_small/
├── __init__.py
├── configuration_pi0_small.py
├── modeling_pi0_small.py
├── processor_pi0_small.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**Pi0 Small** 是一个轻量级视觉-动作 (VA) 模型，用于机器人学习。它使用 DINOv2 作为视觉编码器，采用 Transformer 编码器-解码器架构，通过 Flow Matching 进行动作生成。

- **类型**：VA (Vision-Action)
- **架构**：DINOv2 + Transformer 编码器-解码器
- **训练方法**：Flow Matching

### 核心特性

- **轻量级**：12层 Transformer，384 隐藏维度，适合实时推理
- **DINOv2 主干**：预训练视觉编码器，支持可选的空间下采样
- **状态分割**：支持将状态分割为多个 token，实现细粒度控制
- **多摄像头**：支持可配置数量的图像输入

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `chunk_size` | int | 32 | 动作序列长度 |
| `max_state_dim` | int | 32 | 最大状态维度 |
| `max_action_dim` | int | 32 | 最大动作维度 |
| `vit_model_name` | str | "facebook/dinov2-small" | 视觉编码器模型 |
| `num_image_inputs` | int | 3 | 摄像头数量 |
| `state_split` | bool | False | 启用状态分割 |

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "pi0_small"
model_kwargs:
  chunk_size: 32
  max_action_dim: 32
  num_image_inputs: 3
  vit_model_name: "facebook/dinov2-small"

processor_kwargs:
  key_mapping:
    images:
      - images_dict.head.rgb
      - images_dict.left.rgb
      - images_dict.right.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    actions: cartesian_so3_dict.cartesian_pose_command
```

**推理：**
```python
from src.models import ensure_model_registered
from transformers import AutoModel

ensure_model_registered("pi0_small")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

actions = model.predict_actions(
    images=[head_img, left_img, right_img],
    image_masks=[mask1, mask2, mask3],
    state=robot_state,
    denoise_num_steps=10
)
```

### 文件结构

```
src/models/va/pi0_small/
├── __init__.py
├── configuration_pi0_small.py
├── modeling_pi0_small.py
├── processor_pi0_small.py
└── README.md
```
