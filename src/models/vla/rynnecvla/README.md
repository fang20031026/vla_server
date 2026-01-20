# Rynnec VLA

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**Rynnec VLA** is a Vision-Language-Action (VLA) model based on VideoLLaMA3 architecture with a Qwen2 expert. It supports 2B and 7B model sizes and uses Flow Matching for action generation.

- **Type**: VLA (Vision-Language-Action)
- **Architecture**: VideoLLaMA3 Vision + Rynnec-Qwen2 + Qwen2 Flex Expert
- **Training**: Flow Matching with dual-tower design

### Key Features

- **VideoLLaMA3 Vision**: Strong video understanding with token compression
- **Dual-Tower Architecture**: Main model + lightweight expert for actions
- **Model Size Options**: 2B (1536d) and 7B (3584d) variants
- **Vision Encoder Freezing**: Efficient fine-tuning support

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_size` | str | "2B" | Model size ("2B" or "7B") |
| `chunk_size` | int | 32 | Action sequence length |
| `max_action_dim` | int | 32 | Maximum action dimension |
| `max_state_dim` | int | 32 | Maximum state dimension |
| `project_width` | int | 768 | Projection layer width |
| `freeze_vision_encoder` | bool | True | Freeze vision encoder |
| `train_expert_only` | bool | True | Train only the expert module |

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "/path/to/rynnec_base"
model_kwargs:
  model_size: "2B"
  chunk_size: 32
  max_action_dim: 32
  freeze_vision_encoder: true
  train_expert_only: true

processor_kwargs:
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

ensure_model_registered("rynnec_with_expert")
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
src/models/vla/rynnecvla/
├── __init__.py
├── configuration_rynnec_with_expert.py
├── modeling_rynnec_with_expert.py
├── processor_rynnec_with_expert.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**Rynnec VLA** 是基于 VideoLLaMA3 架构的视觉-语言-动作 (VLA) 模型，配合 Qwen2 专家模块。支持 2B 和 7B 模型大小，使用 Flow Matching 进行动作生成。

- **类型**：VLA (Vision-Language-Action)
- **架构**：VideoLLaMA3 视觉 + Rynnec-Qwen2 + Qwen2 Flex 专家
- **训练方法**：Flow Matching + 双塔设计

### 核心特性

- **VideoLLaMA3 视觉**：强大的视频理解能力，支持令牌压缩
- **双塔架构**：主模型 + 轻量级动作专家
- **模型大小选项**：2B (1536d) 和 7B (3584d) 变体
- **视觉编码器冻结**：支持高效微调

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model_size` | str | "2B" | 模型大小 ("2B" 或 "7B") |
| `chunk_size` | int | 32 | 动作序列长度 |
| `max_action_dim` | int | 32 | 最大动作维度 |
| `max_state_dim` | int | 32 | 最大状态维度 |
| `project_width` | int | 768 | 投影层宽度 |
| `freeze_vision_encoder` | bool | True | 冻结视觉编码器 |
| `train_expert_only` | bool | True | 仅训练专家模块 |

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "/path/to/rynnec_base"
model_kwargs:
  model_size: "2B"
  chunk_size: 32
  max_action_dim: 32
  freeze_vision_encoder: true
  train_expert_only: true

processor_kwargs:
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

ensure_model_registered("rynnec_with_expert")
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
src/models/vla/rynnecvla/
├── __init__.py
├── configuration_rynnec_with_expert.py
├── modeling_rynnec_with_expert.py
├── processor_rynnec_with_expert.py
└── README.md
```
