# Qwen3 Advantage

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**Qwen3 Advantage** is an Advantage Function model based on Qwen3-VL for estimating action advantages. It uses regression to predict continuous advantage values for policy gradient methods.

- **Type**: RM (Reward/Value Model)
- **Architecture**: Qwen3-VL (2048d, 28 layers) + Advantage Head
- **Training**: Regression with MSE loss

### Key Features

- **Qwen3-VL Backbone**: Powerful VLM (2048d hidden, 28 layers)
- **Continuous Advantage**: Regression-based scalar output
- **DeepStack Visual Features**: Multi-layer visual feature extraction
- **Policy Gradient Compatible**: Designed for A2C, PPO, AWR algorithms

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `freeze_vision_tower` | bool | False | Freeze vision encoder weights |

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "/path/to/qwen3adv_base"
model_kwargs:
  freeze_vision_tower: true

processor_kwargs:
  key_mapping:
    images:
      - images_dict.head.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    actions: cartesian_so3_dict.cartesian_pose_command
    prompt: prompt
    advantage: advantage  # Ground truth advantage for training
```

**Inference:**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("qwen3adv")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

inputs = processor(
    images=[head_img],
    state=robot_state,
    actions=action_sequence,
    prompt="pick up the red cube"
)
advantage = model.predict_advantage(**inputs)  # Returns scalar advantage
```

### File Structure

```
src/models/rm/qwen3_adv/
├── __init__.py
├── configuration_qwen3_adv.py
├── modeling_qwen3_adv.py
├── processor_qwen3_adv.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**Qwen3 Advantage** 是基于 Qwen3-VL 的优势函数模型，用于估计动作优势。使用回归方法预测连续优势值，适用于策略梯度方法。

- **类型**：RM (奖励/价值模型)
- **架构**：Qwen3-VL (2048d, 28 层) + 优势头
- **训练方法**：MSE 回归损失

### 核心特性

- **Qwen3-VL 主干**：强大的 VLM (2048d 隐藏, 28 层)
- **连续优势值**：基于回归的标量输出
- **DeepStack 视觉特征**：多层视觉特征提取
- **策略梯度兼容**：适用于 A2C、PPO、AWR 算法

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `freeze_vision_tower` | bool | False | 冻结视觉编码器 |

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "/path/to/qwen3adv_base"
model_kwargs:
  freeze_vision_tower: true

processor_kwargs:
  key_mapping:
    images:
      - images_dict.head.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    actions: cartesian_so3_dict.cartesian_pose_command
    prompt: prompt
    advantage: advantage  # 训练用真值
```

**推理：**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("qwen3adv")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

inputs = processor(
    images=[head_img],
    state=robot_state,
    actions=action_sequence,
    prompt="拿起红色方块"
)
advantage = model.predict_advantage(**inputs)  # 返回标量优势值
```

### 文件结构

```
src/models/rm/qwen3_adv/
├── __init__.py
├── configuration_qwen3_adv.py
├── modeling_qwen3_adv.py
├── processor_qwen3_adv.py
└── README.md
```
