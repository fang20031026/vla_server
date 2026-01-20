# VLA Adapter

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**VLA Adapter** is a lightweight Vision-Language-Action (VLA) model that supports multiple vision and language backbones. It uses an adapter architecture for efficient fine-tuning on downstream tasks.

- **Type**: VLA (Vision-Language-Action)
- **Architecture**: Vision Backbone + LLM Backbone + MLP Adapter
- **Training**: Diffusion or L1 Regression

### Key Features

- **Multiple Vision Backbones**: CLIP, SigLIP, DINOv2, or fused combinations
- **Multiple LLM Backbones**: LLaMA2, Vicuna, Mistral, Phi-2, Qwen2.5
- **FiLM Conditioning**: Optional Feature-wise Linear Modulation
- **Proprioception Support**: Optional robot state input

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `vision_backbone_id` | str | "siglip-vit-so400m" | Vision encoder ID |
| `llm_backbone_id` | str | "vicuna-v15-7b" | LLM backbone ID |
| `arch_specifier` | str | "no-align+gelu-mlp" | Architecture variant |
| `chunk_size` | int | 32 | Action sequence length |
| `max_action_dim` | int | 32 | Maximum action dimension |
| `use_film` | bool | False | Enable FiLM conditioning |
| `use_proprio` | bool | False | Use proprioception input |

### Supported Backbones

**Vision:**
- `clip-vit-l`, `clip-vit-l-336px`
- `siglip-vit-so400m`, `siglip-vit-so400m-384px`
- `dinov2-vit-l`
- `dinosiglip-vit-so-224px` (fused)

**LLM:**
- `llama2-7b-pure`, `llama2-7b-chat`
- `vicuna-v15-7b`, `vicuna-v15-13b`
- `mistral-v0.1-7b-pure`
- `phi-2-3b`
- `qwen25-0_5b-pure`

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "vla_adapter"
model_kwargs:
  vision_backbone_id: "siglip-vit-so400m"
  llm_backbone_id: "vicuna-v15-7b"
  chunk_size: 32
  max_action_dim: 32
  use_film: false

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

ensure_model_registered("vla_adapter")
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
src/models/vla/adapter/
├── __init__.py
├── configuration_vla_adapter.py
├── modeling_vla_adapter.py
├── processor_vla_adapter.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**VLA Adapter** 是一个轻量级视觉-语言-动作 (VLA) 模型，支持多种视觉和语言主干网络。它使用适配器架构在下游任务上进行高效微调。

- **类型**：VLA (Vision-Language-Action)
- **架构**：视觉主干 + LLM 主干 + MLP 适配器
- **训练方法**：扩散或 L1 回归

### 核心特性

- **多种视觉主干**：CLIP、SigLIP、DINOv2 或融合组合
- **多种 LLM 主干**：LLaMA2、Vicuna、Mistral、Phi-2、Qwen2.5
- **FiLM 条件**：可选的特征级线性调制
- **本体感知支持**：可选的机器人状态输入

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `vision_backbone_id` | str | "siglip-vit-so400m" | 视觉编码器 ID |
| `llm_backbone_id` | str | "vicuna-v15-7b" | LLM 主干 ID |
| `arch_specifier` | str | "no-align+gelu-mlp" | 架构变体 |
| `chunk_size` | int | 32 | 动作序列长度 |
| `max_action_dim` | int | 32 | 最大动作维度 |
| `use_film` | bool | False | 启用 FiLM 条件 |
| `use_proprio` | bool | False | 使用本体感知输入 |

### 支持的主干网络

**视觉：**
- `clip-vit-l`, `clip-vit-l-336px`
- `siglip-vit-so400m`, `siglip-vit-so400m-384px`
- `dinov2-vit-l`
- `dinosiglip-vit-so-224px` (融合)

**LLM：**
- `llama2-7b-pure`, `llama2-7b-chat`
- `vicuna-v15-7b`, `vicuna-v15-13b`
- `mistral-v0.1-7b-pure`
- `phi-2-3b`
- `qwen25-0_5b-pure`

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "vla_adapter"
model_kwargs:
  vision_backbone_id: "siglip-vit-so400m"
  llm_backbone_id: "vicuna-v15-7b"
  chunk_size: 32
  max_action_dim: 32
  use_film: false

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

ensure_model_registered("vla_adapter")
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
src/models/vla/adapter/
├── __init__.py
├── configuration_vla_adapter.py
├── modeling_vla_adapter.py
├── processor_vla_adapter.py
└── README.md
```
