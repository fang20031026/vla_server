# Fast Action Tokenizer

[English](#english) | [中文](#chinese)

---

<a id="english"></a>

## English

### Overview

**Fast Action Tokenizer** is a universal action processor that uses DCT (Discrete Cosine Transform) and BPE (Byte-Pair Encoding) for efficient action sequence tokenization.

- **Type**: AT (Action Tokenizer)
- **Architecture**: DCT + BPE Tokenizer
- **Training**: BPE vocabulary learning from action data

### Key Features

- **DCT-based Encoding**: Discrete Cosine Transform for action sequence compression
- **BPE Tokenization**: Byte-Pair Encoding for efficient vocabulary learning
- **Universal Design**: Works with arbitrary action dimensions and time horizons
- **Trainable**: Fit tokenizer vocabulary from action data

### Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `scale` | float | 10 | DCT coefficient scaling factor |
| `vocab_size` | int | 1024 | BPE vocabulary size |
| `min_token` | int | 0 | Minimum token offset |
| `action_dim` | int | None | Action dimension |
| `time_horizon` | int | None | Action sequence length |

### Quick Start

**Training:**
```python
from src.models.at.fast.processing_action_tokenizer import UniversalActionProcessor

# Fit tokenizer from action data
processor = UniversalActionProcessor.fit(
    action_data=action_chunks,  # List of np.array with shape (T, D)
    scale=10,
    vocab_size=1024,
)

# Save tokenizer
processor.save_pretrained("/path/to/tokenizer")
```

**Usage:**
```python
# Encode actions to tokens
tokens = processor(action_chunk)  # (B, T, D) -> List[List[int]]

# Decode tokens to actions
actions = processor.decode(tokens)  # List[List[int]] -> (B, T, D)
```

### File Structure

```
src/models/at/fast/
├── processing_action_tokenizer.py
└── README.md
```

---

<a id="chinese"></a>

## 中文

### 概述

**Fast Action Tokenizer** 是一个通用的动作处理器，使用 DCT（离散余弦变换）和 BPE（字节对编码）进行高效的动作序列令牌化。

- **类型**：AT (动作令牌化器)
- **架构**：DCT + BPE 令牌化器
- **训练方法**：从动作数据学习 BPE 词汇表

### 核心特性

- **基于 DCT 的编码**：使用离散余弦变换压缩动作序列
- **BPE 令牌化**：使用字节对编码高效学习词汇表
- **通用设计**：支持任意动作维度和时间范围
- **可训练**：从动作数据拟合令牌化器词汇表

### 配置参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `scale` | float | 10 | DCT 系数缩放因子 |
| `vocab_size` | int | 1024 | BPE 词汇表大小 |
| `min_token` | int | 0 | 最小令牌偏移量 |
| `action_dim` | int | None | 动作维度 |
| `time_horizon` | int | None | 动作序列长度 |

### 快速开始

**训练：**
```python
from src.models.at.fast.processing_action_tokenizer import UniversalActionProcessor

# 从动作数据拟合令牌化器
processor = UniversalActionProcessor.fit(
    action_data=action_chunks,  # np.array 列表，形状 (T, D)
    scale=10,
    vocab_size=1024,
)

# 保存令牌化器
processor.save_pretrained("/path/to/tokenizer")
```

**使用：**
```python
# 编码动作为令牌
tokens = processor(action_chunk)  # (B, T, D) -> List[List[int]]

# 解码令牌为动作
actions = processor.decode(tokens)  # List[List[int]] -> (B, T, D)
```

### 文件结构

```
src/models/at/fast/
├── processing_action_tokenizer.py
└── README.md
```
