# Pi05

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Model Overview

**Pi05** is a Vision-Language-Action (VLA) model designed for robot learning. It employs a dual-tower architecture that processes visual observations and language instructions to generate robot actions.

- **Model Type**: VLA (Vision-Language-Action)
- **Model Architecture**: Dual-tower (PaliGemma + Gemma Expert)
- **Training Method**: Flow Matching with optional Autoregressive action prediction

### Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Pi05 Model                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────────────┐      ┌─────────────────────┐          │
│  │   Prefix Tower      │      │   Suffix Tower      │          │
│  │   (PaliGemma)       │      │   (Gemma Expert)    │          │
│  │                     │      │                     │          │
│  │  ┌───────────────┐  │      │  ┌───────────────┐  │          │
│  │  │ Vision Encoder│  │      │  │ Action Input  │  │          │
│  │  │ (SigLIP)      │  │      │  │ Projection    │  │          │
│  │  └───────────────┘  │      │  └───────────────┘  │          │
│  │         ↓           │      │         ↓           │          │
│  │  ┌───────────────┐  │      │  ┌───────────────┐  │          │
│  │  │ Language      │  │      │  │ Time MLP      │  │          │
│  │  │ Embedding     │  │      │  │ (AdaRMS cond) │  │          │
│  │  └───────────────┘  │      │  └───────────────┘  │          │
│  │         ↓           │      │         ↓           │          │
│  │  ┌───────────────┐  │      │  ┌───────────────┐  │          │
│  │  │ Gemma Layers  │  │ ──── │  │ Gemma Expert  │  │          │
│  │  │ (18 layers)   │  │      │  │ (18 layers)   │  │          │
│  │  └───────────────┘  │      │  └───────────────┘  │          │
│  │                     │      │         ↓           │          │
│  └─────────────────────┘      │  ┌───────────────┐  │          │
│                               │  │ Action Output │  │          │
│                               │  │ Projection    │  │          │
│                               │  └───────────────┘  │          │
│                               └─────────────────────┘          │
└─────────────────────────────────────────────────────────────────┘
```

#### Prefix Tower (PaliGemma)
Processes visual and language inputs:
| Parameter | Value |
|-----------|-------|
| Hidden Width | 2048 |
| Depth (Layers) | 18 |
| MLP Dimension | 16384 |
| Attention Heads | 8 |
| KV Heads | 1 (GQA) |
| Head Dimension | 256 |

#### Suffix Tower (Gemma Expert)
Processes action prediction with time conditioning:
| Parameter | Value |
|-----------|-------|
| Hidden Width | 1024 |
| Depth (Layers) | 18 |
| MLP Dimension | 4096 |
| Attention Heads | 8 |
| KV Heads | 1 (GQA) |
| Head Dimension | 256 |

### Key Features

#### Flow Matching
Uses continuous normalizing flows for action denoising:
- Linear interpolation: `x_t = t * noise + (1-t) * actions`
- Prediction target: `u_t = noise - actions`
- Euler ODE solver for inference

#### Autoregressive Action Prediction (Optional)
Supports discrete action token prediction:
- State discretization into 256 bins
- Cross-entropy loss for action tokens
- Configurable AR loss weight

#### Knowledge Insulating
Prevents information leakage:
- Suffix cannot access action tokens in prefix
- Implemented via attention masking

#### Dual-Loss Training
Combines two training objectives:
- **FM Loss**: MSE between predicted and target velocity
- **AR Loss**: Cross-entropy for action token prediction

### Configuration Parameters

#### Pi05Config

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `chunk_size` | int | 32 | Action sequence length |
| `max_action_dim` | int | 32 | Maximum action dimension |
| `denoise_num_steps` | int | 10 | Denoising iteration steps |
| `knowledge_insulating` | bool | False | Enable knowledge insulation |
| `ar_loss_weight` | float | 1.0 | AR loss weight |
| `dtype` | str | "bfloat16" | Model precision |
| `remove_image_padding` | Optional[List[int]] | [48, 208] | Image embedding slice range [start, end], None to disable |

#### Processor Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_token_length` | 200 | Maximum token length for prompts |
| `normalization_mode` | "quantile" | Action normalization mode |
| `action_mode` | "delta_so3" | Action representation mode |

### Input/Output Format

#### Training Input
```python
{
    "images": List[Tensor],        # Multi-camera images, each (B, 3, H, W)
    "image_masks": List[Tensor],   # Image masks, each (B, num_patches)
    "state": Tensor,               # Robot state (B, state_dim)
    "actions": Tensor,             # Action sequence (B, chunk_size, action_dim)
    "input_ids": Tensor,           # Language tokens (B, seq_len)
    "attention_mask": Tensor,      # Attention mask (B, seq_len)
    "labels": Optional[Tensor],    # AR labels (B, label_len)
}
```

#### Training Output
```python
PI05_VLAOutput(
    loss: Tensor,                  # Total loss (scalar)
    extra_metrics: Dict[str, Tensor]  # {"fm_loss": ..., "ar_loss": ...}
)
```

#### Inference Input
```python
{
    "images": List[Tensor],        # Multi-camera images
    "image_masks": List[Tensor],   # Image masks
    "state": Tensor,               # Robot state (B, state_dim)
    "input_ids": Tensor,           # Language tokens (B, seq_len)
    "attention_mask": Tensor,      # Attention mask (B, seq_len)
}
```

#### Inference Output
```python
actions: Tensor  # Predicted actions (B, chunk_size, max_action_dim)
```

### Usage

#### Training Configuration
```yaml
# configs/train_example/example_pi05.yaml
model_name_or_path: "/path/to/pi05_base_bfloat16"
attn_implementation: "flash_attention_2"

model_kwargs:
  max_action_dim: 32
  chunk_size: 32
  denoise_num_steps: 10
  dtype: "bfloat16"
  remove_image_padding: [48, 208]
  knowledge_insulating: false
  ar_loss_weight: 1.0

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
  image_resolution:
    images_dict.head.rgb: [224, 224]
    images_dict.left.rgb: [224, 224]
    images_dict.right.rgb: [224, 224]
```

#### Training Command
```bash
cd scripts/train
./train.sh example_pi05
```

#### Inference Code
```python
from transformers import AutoModel, AutoProcessor
from src.models import ensure_model_registered

# Register model
ensure_model_registered("pi05")

# Load model and processor
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

# Prepare inputs
inputs = processor(
    images=[head_img, left_img, right_img],
    state=robot_state,
    prompt="pick up the red cube",
)

# Predict actions
with torch.no_grad():
    actions = model.predict_actions(**inputs)
```

### File Structure

```
src/models/vla/pi05/
├── __init__.py           # Auto-registration with HuggingFace
├── configuration_pi05.py # Pi05Config class
├── modeling_pi05.py      # Pi05Model implementation
├── processor_pi05.py     # Pi05Processor for data processing
└── README.md             # This documentation
```

---

<a id="chinese"></a>

## 中文

### 模型概述

**Pi05** 是一个用于机器人学习的视觉-语言-动作 (VLA) 模型。它采用双塔架构，处理视觉观测和语言指令来生成机器人动作。

- **模型类型**：VLA (Vision-Language-Action)
- **模型架构**：双塔结构 (PaliGemma + Gemma Expert)
- **训练方法**：流匹配 + 可选的自回归动作预测

### 架构

```
┌─────────────────────────────────────────────────────────────────┐
│                         Pi05 模型                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────────────┐      ┌─────────────────────┐          │
│  │   前缀塔            │      │   后缀塔            │          │
│  │   (PaliGemma)       │      │   (Gemma Expert)    │          │
│  │                     │      │                     │          │
│  │  ┌───────────────┐  │      │  ┌───────────────┐  │          │
│  │  │ 视觉编码器    │  │      │  │ 动作输入      │  │          │
│  │  │ (SigLIP)      │  │      │  │ 投影层        │  │          │
│  │  └───────────────┘  │      │  └───────────────┘  │          │
│  │         ↓           │      │         ↓           │          │
│  │  ┌───────────────┐  │      │  ┌───────────────┐  │          │
│  │  │ 语言嵌入      │  │      │  │ 时间 MLP      │  │          │
│  │  │               │  │      │  │ (AdaRMS 条件) │  │          │
│  │  └───────────────┘  │      │  └───────────────┘  │          │
│  │         ↓           │      │         ↓           │          │
│  │  ┌───────────────┐  │      │  ┌───────────────┐  │          │
│  │  │ Gemma 层      │  │ ──── │  │ Gemma Expert  │  │          │
│  │  │ (18 层)       │  │      │  │ (18 层)       │  │          │
│  │  └───────────────┘  │      │  └───────────────┘  │          │
│  │                     │      │         ↓           │          │
│  └─────────────────────┘      │  ┌───────────────┐  │          │
│                               │  │ 动作输出      │  │          │
│                               │  │ 投影层        │  │          │
│                               │  └───────────────┘  │          │
│                               └─────────────────────┘          │
└─────────────────────────────────────────────────────────────────┘
```

#### 前缀塔 (PaliGemma)
处理视觉和语言输入：
| 参数 | 值 |
|------|-----|
| 隐藏层宽度 | 2048 |
| 层数 | 18 |
| MLP 维度 | 16384 |
| 注意力头数 | 8 |
| KV 头数 | 1 (GQA) |
| 头维度 | 256 |

#### 后缀塔 (Gemma Expert)
处理带时间条件的动作预测：
| 参数 | 值 |
|------|-----|
| 隐藏层宽度 | 1024 |
| 层数 | 18 |
| MLP 维度 | 4096 |
| 注意力头数 | 8 |
| KV 头数 | 1 (GQA) |
| 头维度 | 256 |

### 核心特性

#### 流匹配 (Flow Matching)
使用连续归一化流进行动作去噪：
- 线性插值：`x_t = t * noise + (1-t) * actions`
- 预测目标：`u_t = noise - actions`
- 推理时使用 Euler ODE 求解器

#### 自回归动作预测（可选）
支持离散动作令牌预测：
- 状态离散化为 256 个 bins
- 交叉熵损失用于动作令牌
- 可配置的 AR 损失权重

#### 知识隔离 (Knowledge Insulating)
防止信息泄漏：
- 后缀无法访问前缀中的动作令牌
- 通过注意力掩码实现

#### 双损失训练
结合两个训练目标：
- **FM 损失**：预测速度与目标速度的 MSE
- **AR 损失**：动作令牌预测的交叉熵

### 配置参数

#### Pi05Config

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `chunk_size` | int | 32 | 动作序列长度 |
| `max_action_dim` | int | 32 | 最大动作维度 |
| `denoise_num_steps` | int | 10 | 去噪迭代步数 |
| `knowledge_insulating` | bool | False | 启用知识隔离 |
| `ar_loss_weight` | float | 1.0 | AR 损失权重 |
| `dtype` | str | "bfloat16" | 模型精度 |
| `remove_image_padding` | Optional[List[int]] | [48, 208] | 图像嵌入切片范围 [start, end]，None 表示禁用 |

#### 处理器参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_token_length` | 200 | 提示的最大令牌长度 |
| `normalization_mode` | "quantile" | 动作归一化模式 |
| `action_mode` | "delta_so3" | 动作表示模式 |

### 输入输出格式

#### 训练输入
```python
{
    "images": List[Tensor],        # 多摄像头图像，每个 (B, 3, H, W)
    "image_masks": List[Tensor],   # 图像掩码，每个 (B, num_patches)
    "state": Tensor,               # 机器人状态 (B, state_dim)
    "actions": Tensor,             # 动作序列 (B, chunk_size, action_dim)
    "input_ids": Tensor,           # 语言令牌 (B, seq_len)
    "attention_mask": Tensor,      # 注意力掩码 (B, seq_len)
    "labels": Optional[Tensor],    # AR 标签 (B, label_len)
}
```

#### 训练输出
```python
PI05_VLAOutput(
    loss: Tensor,                  # 总损失（标量）
    extra_metrics: Dict[str, Tensor]  # {"fm_loss": ..., "ar_loss": ...}
)
```

#### 推理输入
```python
{
    "images": List[Tensor],        # 多摄像头图像
    "image_masks": List[Tensor],   # 图像掩码
    "state": Tensor,               # 机器人状态 (B, state_dim)
    "input_ids": Tensor,           # 语言令牌 (B, seq_len)
    "attention_mask": Tensor,      # 注意力掩码 (B, seq_len)
}
```

#### 推理输出
```python
actions: Tensor  # 预测的动作 (B, chunk_size, max_action_dim)
```

### 使用方法

#### 训练配置
```yaml
# configs/train_example/example_pi05.yaml
model_name_or_path: "/path/to/pi05_base_bfloat16"
attn_implementation: "flash_attention_2"

model_kwargs:
  max_action_dim: 32
  chunk_size: 32
  denoise_num_steps: 10
  dtype: "bfloat16"
  remove_image_padding: [48, 208]
  knowledge_insulating: false
  ar_loss_weight: 1.0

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
  image_resolution:
    images_dict.head.rgb: [224, 224]
    images_dict.left.rgb: [224, 224]
    images_dict.right.rgb: [224, 224]
```

#### 训练命令
```bash
cd scripts/train
./train.sh example_pi05
```

#### 推理代码
```python
from transformers import AutoModel, AutoProcessor
from src.models import ensure_model_registered

# 注册模型
ensure_model_registered("pi05")

# 加载模型和处理器
model = AutoModel.from_pretrained("/path/to/checkpoint", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("/path/to/checkpoint", trust_remote_code=True)

# 准备输入
inputs = processor(
    images=[head_img, left_img, right_img],
    state=robot_state,
    prompt="拿起红色方块",
)

# 预测动作
with torch.no_grad():
    actions = model.predict_actions(**inputs)
```

### 文件结构

```
src/models/vla/pi05/
├── __init__.py           # HuggingFace 自动注册
├── configuration_pi05.py # Pi05Config 配置类
├── modeling_pi05.py      # Pi05Model 模型实现
├── processor_pi05.py     # Pi05Processor 数据处理器
└── README.md             # 本文档
```
