# Pi06 Value

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**Pi06 Value** is a Value Function model based on Gemma3 for estimating state values in robot learning. It uses discrete bins to classify value predictions, enabling robust reward estimation.

- **Type**: RM (Reward/Value Model)
- **Architecture**: Gemma3 (640d hidden, 18 layers) + Value Head
- **Training**: Classification with Cross-Entropy loss

### Key Features

- **Gemma3 Backbone**: Lightweight VLM (640d hidden, 18 layers)
- **Discrete Value Bins**: 202 bins for value range [-1.0, 0.0]
- **Vision Tower Freezing**: Optional for efficient fine-tuning
- **SigLIP Vision Encoder**: 1152d hidden, 27 layers

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_value_bins` | int | 202 | Number of discrete value bins |
| `freeze_vision_tower` | bool | False | Freeze vision encoder weights |

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "/path/to/pi06value_base"
model_kwargs:
  num_value_bins: 202
  freeze_vision_tower: false

processor_kwargs:
  key_mapping:
    images:
      - images_dict.head.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    prompt: prompt
    value: value  # Ground truth value for training
```

**Inference:**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("pi06value")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

inputs = processor(
    images=[head_img],
    state=robot_state,
    prompt="pick up the red cube"
)
value = model.predict_value(**inputs)  # Returns scalar value in [-1, 0]
```

### File Structure

```
src/models/rm/pi06_value/
├── __init__.py
├── configuration_pi06_value.py
├── modeling_pi06_value.py
├── processor_pi06_value.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**Pi06 Value** 是基于 Gemma3 的价值函数模型，用于估计机器人学习中的状态价值。使用离散化的 bins 进行价值分类预测，实现稳健的奖励估计。

- **类型**：RM (奖励/价值模型)
- **架构**：Gemma3 (640d 隐藏, 18 层) + 价值头
- **训练方法**：分类交叉熵损失

### 核心特性

- **Gemma3 主干**：轻量级 VLM (640d 隐藏, 18 层)
- **离散价值 Bins**：202 个 bins 表示 [-1.0, 0.0] 价值范围
- **视觉塔冻结**：可选，用于高效微调
- **SigLIP 视觉编码器**：1152d 隐藏，27 层

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `num_value_bins` | int | 202 | 离散价值 bin 数量 |
| `freeze_vision_tower` | bool | False | 冻结视觉编码器 |

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "/path/to/pi06value_base"
model_kwargs:
  num_value_bins: 202
  freeze_vision_tower: false

processor_kwargs:
  key_mapping:
    images:
      - images_dict.head.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    prompt: prompt
    value: value  # 训练用真值
```

**推理：**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("pi06value")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

inputs = processor(
    images=[head_img],
    state=robot_state,
    prompt="拿起红色方块"
)
value = model.predict_value(**inputs)  # 返回 [-1, 0] 范围的标量
```

### 文件结构

```
src/models/rm/pi06_value/
├── __init__.py
├── configuration_pi06_value.py
├── modeling_pi06_value.py
├── processor_pi06_value.py
└── README.md
```
