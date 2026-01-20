# Pi05 Star

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**Pi05 Star** is a reinforcement learning enhanced version of Pi05 for policy optimization. It supports RTC (Real-Time Chunking), advantage weighting, and combines Flow Matching with Autoregressive training.

- **Type**: RL (Reinforcement Learning)
- **Architecture**: PaliGemma (2048d, 18L) + Gemma Expert (1024d, 18L)
- **Training**: Flow Matching + AR with advantage weighting

### Key Features

- **Dual-Loss Training**: Configurable FM and AR loss weights
- **RTC Support**: Real-Time Chunking for action feedback
- **Knowledge Insulating**: Prevents action token leakage to suffix
- **Advantage Weighting**: Compatible with AWR-style training
- **Flexible Training Modes**: Expert-only or full model fine-tuning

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
| `train_expert_only` | bool | False | Train only expert module |

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "/path/to/pi05star_base"
model_kwargs:
  chunk_size: 32
  max_action_dim: 32
  ar_loss_weight: 1.0
  fm_loss_weight: 1.0
  knowledge_insulating: true
  training_time_rtc: true
  rtc_max_delay: 5

processor_kwargs:
  advantage_threshold_ratio:
    astribot: 60  # Top 40% actions have positive advantage
  key_mapping:
    images:
      - images_dict.head.rgb
      - images_dict.left.rgb
      - images_dict.right.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    actions: cartesian_so3_dict.cartesian_pose_command
    prompt: prompt
    advantage: advantage
```

**Inference:**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("pi05star")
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
src/models/rl/pi05star/
├── __init__.py
├── configuration_pi05star.py
├── modeling_pi05star.py
├── processor_pi05star.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**Pi05 Star** 是 Pi05 的强化学习增强版本，用于策略优化。支持 RTC（实时分块）、优势加权，结合 Flow Matching 和自回归训练。

- **类型**：RL (强化学习)
- **架构**：PaliGemma (2048d, 18L) + Gemma Expert (1024d, 18L)
- **训练方法**：Flow Matching + AR + 优势加权

### 核心特性

- **双损失训练**：可配置的 FM 和 AR 损失权重
- **RTC 支持**：实时分块动作反馈
- **知识隔离**：防止动作令牌泄漏到后缀
- **优势加权**：兼容 AWR 风格训练
- **灵活训练模式**：仅专家或全模型微调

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
| `train_expert_only` | bool | False | 仅训练专家模块 |

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "/path/to/pi05star_base"
model_kwargs:
  chunk_size: 32
  max_action_dim: 32
  ar_loss_weight: 1.0
  fm_loss_weight: 1.0
  knowledge_insulating: true
  training_time_rtc: true
  rtc_max_delay: 5

processor_kwargs:
  advantage_threshold_ratio:
    astribot: 60  # 前 40% 动作有正优势
  key_mapping:
    images:
      - images_dict.head.rgb
      - images_dict.left.rgb
      - images_dict.right.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    actions: cartesian_so3_dict.cartesian_pose_command
    prompt: prompt
    advantage: advantage
```

**推理：**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("pi05star")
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
src/models/rl/pi05star/
├── __init__.py
├── configuration_pi05star.py
├── modeling_pi05star.py
├── processor_pi05star.py
└── README.md
```
