# RDT2-FM

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**RDT2-FM** is a Vision-Language-Action (VLA) model based on Qwen2.5-VL that uses Flow Matching for continuous action generation. It extracts multi-layer features from the language model for action prediction.

- **Type**: VLA (Vision-Language-Action)
- **Architecture**: Qwen2.5-VL backbone + Flow Matching head
- **Training**: Flow Matching with linear interpolation

### Key Features

- **Qwen2.5-VL Backbone**: Powerful vision-language understanding
- **Flow Matching**: Continuous action generation via ODE solver
- **Multi-Layer Features**: Selectable layers for action conditioning
- **Normalizer Support**: Built-in action normalization with external normalizer

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_obs_steps` | int | 1 | Number of observation steps |
| `chunk_size` | int | 24 | Action sequence length |
| `max_state_dim` | int | 20 | Maximum state dimension |
| `max_action_dim` | int | 20 | Maximum action dimension |
| `selected_layers` | list | [0-13] | Layers to extract features from |
| `normalizer_path` | str | "" | Path to normalizer file |

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "robotics-diffusion-transformer/RDT2-VQ"
model_kwargs:
  chunk_size: 24
  max_action_dim: 20
  max_state_dim: 20
  selected_layers: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]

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

ensure_model_registered("rdt2fm")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

inputs = processor(
    images=[head_img],
    state=robot_state,
    prompt="pick up the red cube"
)
actions = model.predict_actions(**inputs, num_inference_steps=10)
```

### File Structure

```
src/models/vla/rdt2fm/
├── __init__.py
├── configuration_rdt2_fm.py
├── modeling_rdt2_fm.py
├── processor_rdt2_fm.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**RDT2-FM** 是基于 Qwen2.5-VL 的视觉-语言-动作 (VLA) 模型，使用 Flow Matching 进行连续动作生成。它从语言模型中提取多层特征用于动作预测。

- **类型**：VLA (Vision-Language-Action)
- **架构**：Qwen2.5-VL 主干 + Flow Matching 头
- **训练方法**：Flow Matching + 线性插值

### 核心特性

- **Qwen2.5-VL 主干**：强大的视觉语言理解能力
- **Flow Matching**：通过 ODE 求解器生成连续动作
- **多层特征**：可选择层提取动作条件特征
- **归一化支持**：内置动作归一化，支持外部归一化器

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `n_obs_steps` | int | 1 | 观测步数 |
| `chunk_size` | int | 24 | 动作序列长度 |
| `max_state_dim` | int | 20 | 最大状态维度 |
| `max_action_dim` | int | 20 | 最大动作维度 |
| `selected_layers` | list | [0-13] | 提取特征的层 |
| `normalizer_path` | str | "" | 归一化器文件路径 |

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "robotics-diffusion-transformer/RDT2-VQ"
model_kwargs:
  chunk_size: 24
  max_action_dim: 20
  max_state_dim: 20
  selected_layers: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]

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

ensure_model_registered("rdt2fm")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

inputs = processor(
    images=[head_img],
    state=robot_state,
    prompt="拿起红色方块"
)
actions = model.predict_actions(**inputs, num_inference_steps=10)
```

### 文件结构

```
src/models/vla/rdt2fm/
├── __init__.py
├── configuration_rdt2_fm.py
├── modeling_rdt2_fm.py
├── processor_rdt2_fm.py
└── README.md
```
