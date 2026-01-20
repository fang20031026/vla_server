# Pi0 Fast

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**Pi0 Fast** is a simplified Vision-Language-Action (VLA) model using only PaliGemma architecture. It employs pure autoregressive action prediction for faster inference compared to flow-based methods.

- **Type**: VLA (Vision-Language-Action)
- **Architecture**: PaliGemma only (2048d, 18L)
- **Training**: Autoregressive (AR) action token prediction

### Key Features

- **Simplified Architecture**: Single-tower PaliGemma without Gemma Expert
- **Fast Inference**: Pure autoregressive generation, no iterative denoising
- **Image Padding Removal**: Configurable removal of padding tokens
- **Vision Encoder Freezing**: Optional freezing for efficient fine-tuning

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `chunk_size` | int | 32 | Action sequence length |
| `max_action_dim` | int | 32 | Maximum action dimension |
| `remove_image_padding` | list | [48, 208] | Image embedding slice range |
| `freeze_vision_encoder` | bool | False | Freeze vision encoder weights |

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "/path/to/pi0fast_base"
model_kwargs:
  chunk_size: 32
  max_action_dim: 32
  remove_image_padding: [48, 208]

processor_kwargs:
  max_token_length: 200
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

ensure_model_registered("pi0fast")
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
src/models/vla/pi0fast/
├── __init__.py
├── configuration_pi0fast.py
├── modeling_pi0fast.py
├── processor_pi0fast.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**Pi0 Fast** 是一个简化的视觉-语言-动作 (VLA) 模型，仅使用 PaliGemma 架构。它采用纯自回归动作预测，相比基于流的方法推理速度更快。

- **类型**：VLA (Vision-Language-Action)
- **架构**：仅 PaliGemma (2048d, 18L)
- **训练方法**：自回归 (AR) 动作令牌预测

### 核心特性

- **简化架构**：单塔 PaliGemma，无 Gemma Expert
- **快速推理**：纯自回归生成，无需迭代去噪
- **图像填充移除**：可配置移除填充 token
- **视觉编码器冻结**：可选冻结以高效微调

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `chunk_size` | int | 32 | 动作序列长度 |
| `max_action_dim` | int | 32 | 最大动作维度 |
| `remove_image_padding` | list | [48, 208] | 图像嵌入切片范围 |
| `freeze_vision_encoder` | bool | False | 冻结视觉编码器 |

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "/path/to/pi0fast_base"
model_kwargs:
  chunk_size: 32
  max_action_dim: 32
  remove_image_padding: [48, 208]

processor_kwargs:
  max_token_length: 200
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

ensure_model_registered("pi0fast")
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
src/models/vla/pi0fast/
├── __init__.py
├── configuration_pi0fast.py
├── modeling_pi0fast.py
├── processor_pi0fast.py
└── README.md
```
