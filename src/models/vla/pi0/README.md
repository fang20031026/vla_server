# Pi0

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**Pi0** is a Vision-Language-Action (VLA) model with dual-tower architecture (PaliGemma + Gemma Expert). It processes visual observations and language instructions to generate robot actions using Flow Matching.

- **Type**: VLA (Vision-Language-Action)
- **Architecture**: PaliGemma (2048d, 18L) + Gemma Expert (1024d, 18L)
- **Training**: Flow Matching with Euler ODE solver

### Key Features

- **Dual-Tower Architecture**: Prefix tower (PaliGemma) for vision/language, Suffix tower (Gemma Expert) for action prediction
- **RTC Support**: Real-Time Chunking for conditioning on previously executed actions
- **Image Padding Removal**: Configurable removal of padding tokens for efficiency
- **Flexible Training**: Supports freezing vision encoder or training expert only

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `chunk_size` | int | 32 | Action sequence length |
| `max_action_dim` | int | 32 | Maximum action dimension |
| `remove_image_padding` | list | [48, 208] | Image embedding slice range |
| `training_time_rtc` | bool | False | Enable RTC during training |
| `rtc_max_delay` | int | 5 | Maximum RTC delay steps |
| `freeze_vision_encoder` | bool | False | Freeze vision encoder weights |

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "/path/to/pi0_base"
model_kwargs:
  chunk_size: 32
  max_action_dim: 32
  remove_image_padding: [48, 208]
  training_time_rtc: false

processor_kwargs:
  max_token_length: 200
  normalization_mode: "quantile"
  action_mode: "delta_so3"
  key_mapping:
    images:
      - images_dict.head.rgb
      - images_dict.left.rgb
      - images_dict.right.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    actions: cartesian_so3_dict.cartesian_pose_command
    prompt: prompt
```

**Inference:**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("pi0")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

inputs = processor(
    images=[head_img, left_img, right_img],
    state=robot_state,
    prompt="pick up the red cube"
)
actions = model.predict_actions(**inputs)
```

### File Structure

```
src/models/vla/pi0/
├── __init__.py
├── configuration_pi0.py
├── modeling_pi0.py
├── processor_pi0.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**Pi0** 是一个双塔架构的视觉-语言-动作 (VLA) 模型（PaliGemma + Gemma Expert）。它处理视觉观测和语言指令，通过 Flow Matching 生成机器人动作。

- **类型**：VLA (Vision-Language-Action)
- **架构**：PaliGemma (2048d, 18L) + Gemma Expert (1024d, 18L)
- **训练方法**：Flow Matching + Euler ODE 求解器

### 核心特性

- **双塔架构**：前缀塔 (PaliGemma) 处理视觉/语言，后缀塔 (Gemma Expert) 预测动作
- **RTC 支持**：实时分块，可基于已执行动作进行条件生成
- **图像填充移除**：可配置移除填充 token 以提高效率
- **灵活训练**：支持冻结视觉编码器或仅训练专家模块

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `chunk_size` | int | 32 | 动作序列长度 |
| `max_action_dim` | int | 32 | 最大动作维度 |
| `remove_image_padding` | list | [48, 208] | 图像嵌入切片范围 |
| `training_time_rtc` | bool | False | 训练时启用 RTC |
| `rtc_max_delay` | int | 5 | RTC 最大延迟步数 |
| `freeze_vision_encoder` | bool | False | 冻结视觉编码器 |

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "/path/to/pi0_base"
model_kwargs:
  chunk_size: 32
  max_action_dim: 32
  remove_image_padding: [48, 208]
  training_time_rtc: false

processor_kwargs:
  max_token_length: 200
  normalization_mode: "quantile"
  action_mode: "delta_so3"
  key_mapping:
    images:
      - images_dict.head.rgb
      - images_dict.left.rgb
      - images_dict.right.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    actions: cartesian_so3_dict.cartesian_pose_command
    prompt: prompt
```

**推理：**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("pi0")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

inputs = processor(
    images=[head_img, left_img, right_img],
    state=robot_state,
    prompt="拿起红色方块"
)
actions = model.predict_actions(**inputs)
```

### 文件结构

```
src/models/vla/pi0/
├── __init__.py
├── configuration_pi0.py
├── modeling_pi0.py
├── processor_pi0.py
└── README.md
```
