# Pi05

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**Pi05** is an improved Vision-Language-Action (VLA) model with dual-tower architecture (PaliGemma + Gemma Expert). It combines Flow Matching with Autoregressive training and supports Real-Time Chunking (RTC).

- **Type**: VLA (Vision-Language-Action)
- **Architecture**: PaliGemma (2048d, 18L) + Gemma Expert (1024d, 18L)
- **Training**: Flow Matching + Autoregressive (dual-loss)

### Key Features

- **Dual-Tower Architecture**: Prefix tower (PaliGemma) for vision/language, Suffix tower (Gemma Expert) for action
- **Dual-Loss Training**: Configurable FM and AR loss weights
- **RTC Support**: Real-Time Chunking for conditioning on previously executed actions
- **Knowledge Insulating**: Prevents action token leakage via attention masking

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `chunk_size` | int | 32 | Action sequence length |
| `max_action_dim` | int | 32 | Maximum action dimension |
| `ar_loss_weight` | float | 1.0 | Autoregressive loss weight |
| `fm_loss_weight` | float | 1.0 | Flow Matching loss weight |
| `knowledge_insulating` | bool | False | Enable knowledge insulation |
| `training_time_rtc` | bool | False | Enable RTC during training |
| `rtc_max_delay` | int | 5 | Maximum RTC delay steps |
| `remove_image_padding` | list | [48, 208] | Image embedding slice range |

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "/path/to/pi05_base"
model_kwargs:
  chunk_size: 32
  max_action_dim: 32
  ar_loss_weight: 1.0
  fm_loss_weight: 1.0
  knowledge_insulating: false
  training_time_rtc: false
  rtc_max_delay: 5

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

ensure_model_registered("pi05")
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
src/models/vla/pi05/
├── __init__.py
├── configuration_pi05.py
├── modeling_pi05.py
├── processor_pi05.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**Pi05** 是改进版视觉-语言-动作 (VLA) 模型，采用双塔架构（PaliGemma + Gemma Expert）。结合 Flow Matching 和自回归训练，支持实时分块 (RTC)。

- **类型**：VLA (Vision-Language-Action)
- **架构**：PaliGemma (2048d, 18L) + Gemma Expert (1024d, 18L)
- **训练方法**：Flow Matching + 自回归（双损失）

### 核心特性

- **双塔架构**：前缀塔 (PaliGemma) 处理视觉/语言，后缀塔 (Gemma Expert) 预测动作
- **双损失训练**：可配置 FM 和 AR 损失权重
- **RTC 支持**：实时分块，支持基于已执行动作的条件生成
- **知识隔离**：通过注意力掩码防止动作令牌泄漏

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `chunk_size` | int | 32 | 动作序列长度 |
| `max_action_dim` | int | 32 | 最大动作维度 |
| `ar_loss_weight` | float | 1.0 | 自回归损失权重 |
| `fm_loss_weight` | float | 1.0 | Flow Matching 损失权重 |
| `knowledge_insulating` | bool | False | 启用知识隔离 |
| `training_time_rtc` | bool | False | 训练时启用 RTC |
| `rtc_max_delay` | int | 5 | RTC 最大延迟步数 |
| `remove_image_padding` | list | [48, 208] | 图像嵌入切片范围 |

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "/path/to/pi05_base"
model_kwargs:
  chunk_size: 32
  max_action_dim: 32
  ar_loss_weight: 1.0
  fm_loss_weight: 1.0
  knowledge_insulating: false
  training_time_rtc: false
  rtc_max_delay: 5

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

ensure_model_registered("pi05")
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
src/models/vla/pi05/
├── __init__.py
├── configuration_pi05.py
├── modeling_pi05.py
├── processor_pi05.py
└── README.md
```
