# RDT2-VQ

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**RDT2-VQ** is a Vision-Language-Action (VLA) model based on Qwen2.5-VL that uses VQ-VAE for action tokenization. Actions are discretized into tokens and predicted autoregressively.

- **Type**: VLA (Vision-Language-Action)
- **Architecture**: Qwen2.5-VL backbone
- **Training**: Autoregressive with VQ-VAE action tokens

### Key Features

- **Qwen2.5-VL Backbone**: Powerful vision-language understanding
- **VQ-VAE Action Tokenization**: Discrete action representation for AR prediction
- **Pre-computed Tokens**: Training uses pre-tokenized actions for efficiency
- **Quadrant End Token**: Special token marking action sequence boundaries

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `action_token_id` | int | 151665 | Token ID for action tokens |
| `quad_end_token_id` | int | 151651 | Quadrant end token ID |
| `tokenizer_vocab_size` | int | 151643 | Tokenizer vocabulary size |

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "robotics-diffusion-transformer/RDT2-VQ"
model_kwargs:
  action_token_id: 151665
  quad_end_token_id: 151651

processor_kwargs:
  key_mapping:
    images:
      - images_dict.head.rgb
    prompt: prompt
    action_tokens: action_tokens  # Pre-computed VQ tokens
```

**Inference:**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("rdt2vq")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

inputs = processor(
    images=[head_img],
    prompt="pick up the red cube"
)
actions = model.predict_actions(**inputs)  # Returns decoded continuous actions
```

### File Structure

```
src/models/vla/rdt2vq/
├── __init__.py
├── configuration_rdt2_vq.py
├── modeling_rdt2_vq.py
├── processor_rdt2_vq.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**RDT2-VQ** 是基于 Qwen2.5-VL 的视觉-语言-动作 (VLA) 模型，使用 VQ-VAE 进行动作令牌化。动作被离散化为令牌并进行自回归预测。

- **类型**：VLA (Vision-Language-Action)
- **架构**：Qwen2.5-VL 主干
- **训练方法**：自回归 + VQ-VAE 动作令牌

### 核心特性

- **Qwen2.5-VL 主干**：强大的视觉语言理解能力
- **VQ-VAE 动作令牌化**：离散动作表示用于 AR 预测
- **预计算令牌**：训练使用预先令牌化的动作以提高效率
- **象限结束令牌**：标记动作序列边界的特殊令牌

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `action_token_id` | int | 151665 | 动作令牌 ID |
| `quad_end_token_id` | int | 151651 | 象限结束令牌 ID |
| `tokenizer_vocab_size` | int | 151643 | 分词器词汇表大小 |

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "robotics-diffusion-transformer/RDT2-VQ"
model_kwargs:
  action_token_id: 151665
  quad_end_token_id: 151651

processor_kwargs:
  key_mapping:
    images:
      - images_dict.head.rgb
    prompt: prompt
    action_tokens: action_tokens  # 预计算的 VQ 令牌
```

**推理：**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("rdt2vq")
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

inputs = processor(
    images=[head_img],
    prompt="拿起红色方块"
)
actions = model.predict_actions(**inputs)  # 返回解码后的连续动作
```

### 文件结构

```
src/models/vla/rdt2vq/
├── __init__.py
├── configuration_rdt2_vq.py
├── modeling_rdt2_vq.py
├── processor_rdt2_vq.py
└── README.md
```
