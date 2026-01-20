# Qwen3 Value

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**Qwen3 Value** is a Value Function model based on Qwen3-VL for estimating state values. It uses discrete bins for classification-based value prediction with DeepStack visual features.

- **Type**: RM (Reward/Value Model)
- **Architecture**: Qwen3-VL (2048d, 28 layers) + Value Head
- **Training**: Classification with Cross-Entropy loss

### Key Features

- **Qwen3-VL Backbone**: Powerful VLM (2048d hidden, 28 layers)
- **DeepStack Visual Features**: Multi-layer visual feature extraction (layers 5, 11, 17)
- **Discrete Value Bins**: 202 bins for value range [-1.0, 0.0]
- **Vision Tower Freezing**: Optional for efficient fine-tuning

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `num_value_bins` | int | 202 | Number of discrete value bins |
| `freeze_vision_tower` | bool | False | Freeze vision encoder weights |

### Quick Start

**Training Config:**
```yaml
model_name_or_path: "/path/to/qwen3value_base"
model_kwargs:
  num_value_bins: 202
  freeze_vision_tower: true

processor_kwargs:
  key_mapping:
    images:
      - images_dict.head.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    prompt: prompt
    value: value
```

**Inference:**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("qwen3value")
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
src/models/rm/qwen3_value/
├── __init__.py
├── configuration_qwen3_value.py
├── modeling_qwen3_value.py
├── processor_qwen3_value.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**Qwen3 Value** 是基于 Qwen3-VL 的价值函数模型，用于估计状态价值。使用离散化 bins 进行基于分类的价值预测，支持 DeepStack 视觉特征。

- **类型**：RM (奖励/价值模型)
- **架构**：Qwen3-VL (2048d, 28 层) + 价值头
- **训练方法**：分类交叉熵损失

### 核心特性

- **Qwen3-VL 主干**：强大的 VLM (2048d 隐藏, 28 层)
- **DeepStack 视觉特征**：多层视觉特征提取（层 5、11、17）
- **离散价值 Bins**：202 个 bins 表示 [-1.0, 0.0] 价值范围
- **视觉塔冻结**：可选，用于高效微调

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `num_value_bins` | int | 202 | 离散价值 bin 数量 |
| `freeze_vision_tower` | bool | False | 冻结视觉编码器 |

### 快速开始

**训练配置：**
```yaml
model_name_or_path: "/path/to/qwen3value_base"
model_kwargs:
  num_value_bins: 202
  freeze_vision_tower: true

processor_kwargs:
  key_mapping:
    images:
      - images_dict.head.rgb
    state: cartesian_so3_dict.cartesian_pose_state
    prompt: prompt
    value: value
```

**推理：**
```python
from src.models import ensure_model_registered
from transformers import AutoModel, AutoProcessor

ensure_model_registered("qwen3value")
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
src/models/rm/qwen3_value/
├── __init__.py
├── configuration_qwen3_value.py
├── modeling_qwen3_value.py
├── processor_qwen3_value.py
└── README.md
```
