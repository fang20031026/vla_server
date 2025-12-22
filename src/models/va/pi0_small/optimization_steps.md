# Pi0Small 模型优化步骤

本文档记录了 `pi0_small` 模型的优化建议和执行步骤。

## 文件清单

- `configuration_pi0_small.py`: 模型配置类
- `modeling_pi0_small.py`: 模型实现
- `processor_pi0_small.py`: 数据处理器

---

## 一、配置文件优化 (configuration_pi0_small.py)

### 🔴 优先级高 - 必须修复

#### 1. 添加缺失的配置参数

**问题**:
- `modeling_pi0_small.py:926` 使用了 `self.config.denoise_num_steps`
- 配置类中没有定义此参数
- 运行时会报错: `AttributeError: 'Pi0SmallConfig' object has no attribute 'denoise_num_steps'`

**修改位置**: `configuration_pi0_small.py` 第 8-30 行

**操作步骤**:
```python
def __init__(
    self,
    chunk_size: int = 32,
    max_state_dim: int = 32,
    max_action_dim: int = 32,
    state_split_dims: tuple = (9, 9, 1, 9, 1, 2),
    state_split: bool = False,
    variant: str = "small",
    drop_rate: float = 0.0,
    attn_drop_rate: float = 0.0,
    num_image_inputs: int = 3,
    denoising_num_steps: int = 10,  # 新增：推理时的去噪步数
    dtype: str = "bfloat16",
    **kwargs
):
    self.chunk_size = chunk_size
    self.max_state_dim = max_state_dim
    self.max_action_dim = max_action_dim
    self.state_split_dims = state_split_dims
    self.state_split = state_split
    self.variant = variant
    self.drop_rate = drop_rate
    self.attn_drop_rate = attn_drop_rate
    self.num_image_inputs = num_image_inputs
    self.denoise_num_steps = denoise_num_steps  # 新增
    self.dtype = dtype
    super().__init__(**kwargs)
```

---

#### 2. 添加类型注解

**问题**:
- 所有参数都缺少类型注解
- IDE 无法提供正确的类型提示
- 代码可读性差

**修改位置**: `configuration_pi0_small.py` 第 1-31 行

**操作步骤**:
```python
from typing import Tuple, Literal
from transformers import PretrainedConfig

class Pi0SmallConfig(PretrainedConfig):
    """Configuration for Pi0 Small model."""

    model_type: str = "pi0_small"

    def __init__(
        self,
        chunk_size: int = 32,
        max_state_dim: int = 32,
        max_action_dim: int = 32,
        state_split_dims: Tuple[int, ...] = (9, 9, 1, 9, 1, 2),
        state_split: bool = False,
        variant: Literal["dummy", "tiny", "small", "base", "large"] = "small",
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        num_image_inputs: int = 3,
        denoising_num_steps: int = 10,
        dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16",
        **kwargs
    ) -> None:
        # ...
```

---

#### 3. 添加参数文档

**问题**:
- 所有参数都缺少文档说明
- 用户不知道每个参数的含义和作用

**修改位置**: `configuration_pi0_small.py` 第 3-4 行

**操作步骤**:
```python
class Pi0SmallConfig(PretrainedConfig):
    """
    Configuration class for Pi0 Small Vision-Action model.

    Pi0 Small is a diffusion-based policy model that processes visual observations
    and robot state to generate action sequences.

    Args:
        chunk_size (int, optional):
            Number of action steps to predict in parallel. Defaults to 32.
        max_state_dim (int, optional):
            Maximum dimension of robot state vector. Defaults to 32.
        max_action_dim (int, optional):
            Maximum dimension of action vector. Defaults to 32.
        state_split_dims (Tuple[int, ...], optional):
            Dimensions to split state into semantic parts (e.g., joint positions, gripper state).
            Defaults to (9, 9, 1, 9, 1, 2).
        state_split (bool, optional):
            Whether to use separate embeddings for each state part. Defaults to False.
        variant (str, optional):
            Model size variant: "dummy", "tiny", "small", "base", "large". Defaults to "small".
        drop_rate (float, optional):
            Dropout rate for fully connected layers. Defaults to 0.0.
        attn_drop_rate (float, optional):
            Dropout rate for attention layers. Defaults to 0.0.
        num_image_inputs (int, optional):
            Number of input camera views. Defaults to 3.
        denoising_num_steps (int, optional):
            Number of denoising steps during inference sampling. Defaults to 10.
        dtype (str, optional):
            Model data type: "float32", "float16", "bfloat16". Defaults to "bfloat16".

    Example:
        >>> config = Pi0SmallConfig(chunk_size=50, num_image_inputs=2)
        >>> model = Pi0SmallModel(config)
    """

    model_type: str = "pi0_small"
```

---

### 🟡 优先级中

#### 4. 添加参数验证

**问题**:
- 没有验证参数的合法性
- 可能导致运行时错误

**修改位置**: `configuration_pi0_small.py` 第 31 行之后

**操作步骤**:
```python
def __init__(
    self,
    # ... 参数列表
    **kwargs
) -> None:
    # 参数验证
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    if max_state_dim <= 0:
        raise ValueError(f"max_state_dim must be positive, got {max_state_dim}")

    if max_action_dim <= 0:
        raise ValueError(f"max_action_dim must be positive, got {max_action_dim}")

    if variant not in ["dummy", "tiny", "small", "base", "large"]:
        raise ValueError(f"variant must be one of ['dummy', 'tiny', 'small', 'base', 'large'], got {variant}")

    if not (0.0 <= drop_rate <= 1.0):
        raise ValueError(f"drop_rate must be in [0, 1], got {drop_rate}")

    if not (0.0 <= attn_drop_rate <= 1.0):
        raise ValueError(f"attn_drop_rate must be in [0, 1], got {attn_drop_rate}")

    if num_image_inputs <= 0:
        raise ValueError(f"num_image_inputs must be positive, got {num_image_inputs}")

    if denoising_num_steps <= 0:
        raise ValueError(f"denoising_num_steps must be positive, got {denoising_num_steps}")

    if state_split and len(state_split_dims) == 0:
        raise ValueError("state_split_dims cannot be empty when state_split=True")

    if state_split and sum(state_split_dims) != max_state_dim:
        raise ValueError(
            f"sum of state_split_dims ({sum(state_split_dims)}) must equal max_state_dim ({max_state_dim})"
        )

    # 赋值
    self.chunk_size = chunk_size
    self.max_state_dim = max_state_dim
    # ... 其他赋值

    super().__init__(**kwargs)
```

---

## 二、模型文件优化 (modeling_pi0_small.py)

### 🔴 优先级高 - 必须修复

#### 1. 统一注释语言

**问题**:
- 混用中英文注释
- 影响代码可读性和专业性

**受影响位置**:
- 第 57 行: `# -------------------- 工具小函数 --------------------`
- 第 92 行: `# 全连接层`
- 第 93 行: `# Attention`
- 第 163 行: `# ----------------------------------------------------------------- att -----------------------------------------------------------------`
- 第 178 行: `# Q,K,V,Out 投影`
- 第 196 行: `# ---- 线性映射 ----`
- 第 201 行: `# ---- reshape 成多头 ----`
- 第 219 行: `# ---- 计算注意力 logits ----`
- 第 225 行: `# ---- softmax 权重 ----`
- 第 228 行: `# ---- 加权求和 ----`
- 第 231 行: `# ---- 拼回 (b, q, d) ----`
- 第 352 行: `# ------------------------------------------------------------------- mlp ---------------------------------------------------------------`
- 第 360 行: `# 这里相当于 Flax 的 DenseGeneral((2, self.dim))`
- 第 381 行: `# SwiGLU: swish(gating) * hidden`
- 第 431 行: `# ----------------------------------------------------------------  norm -----------------------------------------------------------`
- 第 460 行: `# ----------------------------------------------------------------- block -------------------------------------------------------------`
- 第 522 行: `#  ------------------------------------------------------------------------- net -----------------------------------------------------------`
- 第 653 行: `# ------------------------------------------------------------------- DIT ----------------------------------------------------------------------`
- 第 667 行: `# TODO get from config`
- 第 674 行: `# img`
- 第 694 行: `# 状态投影`
- 第 750 行: `# -------------------- Decoder --------------------`
- 第 760 行: `# TODO fix here by config`
- 第 796 行: `# input`
- 第 801 行: `# time embed`
- 第 807 行: `# infer`

**操作步骤**:

**选项 A: 全部改为英文（推荐，符合国际惯例）**
```python
# 第 57 行
# -------------------- Utility Functions --------------------

# 第 92-93 行
drop_rate=drop_rate,       # Fully connected layers
attn_drop_rate=attn_drop_rate,  # Attention layers

# 第 163 行
# ----------------------------------------------------------------- Attention -----------------------------------------------------------------

# 第 178 行
# Q, K, V, Out projections

# 第 196 行
# ---- Linear projection ----

# 第 201 行
# ---- Reshape to multi-head ----

# 第 219 行
# ---- Compute attention logits ----

# 第 225 行
# ---- Softmax weights ----

# 第 228 行
# ---- Weighted sum ----

# 第 231 行
# ---- Reshape back to (b, q, d) ----

# 第 352 行
# ------------------------------------------------------------------- MLP ---------------------------------------------------------------

# 第 360 行
# Equivalent to Flax's DenseGeneral((2, self.dim))

# 第 381 行
# SwiGLU: swish(gating) * hidden

# 第 431 行
# ---------------------------------------------------------------- Normalization -----------------------------------------------------------

# 第 460 行
# ----------------------------------------------------------------- Blocks -------------------------------------------------------------

# 第 522 行
# ------------------------------------------------------------------------- Networks -----------------------------------------------------------

# 第 653 行
# ------------------------------------------------------------------- DiT ----------------------------------------------------------------------

# 第 674 行
# Image encoders

# 第 694 行
# State projection

# 第 750 行
# -------------------- Decoder --------------------

# 第 796 行
# Input projection

# 第 801 行
# Time embedding

# 第 807 行
# Inference
```

**选项 B: 全部改为中文**
```python
# 第 57 行
# -------------------- 工具函数 --------------------

# 第 92-93 行
drop_rate=drop_rate,       # 全连接层的 dropout
attn_drop_rate=attn_drop_rate,  # 注意力层的 dropout

# 其他类似...
```

---

#### 2. 修复类型注解不一致

**问题**:
- 第 8 行导入了 `Optional`
- 第 119 行使用了 `torch.Tensor | None`（Python 3.10+ 语法）
- 应统一使用 `Optional[torch.Tensor]` 以保证向后兼容

**修改位置**: `modeling_pi0_small.py` 第 119 行

**操作步骤**:
```python
@dataclass
class TokenSequence:
    tokens: torch.Tensor   # (b, seq, emb)
    pos: torch.Tensor      # (b, seq, emb) or (seq, emb)
    mask: Optional[torch.Tensor] = None  # (b, seq) or None  # 修改此行
```

---

#### 3. 处理 TODO 注释

**问题**:
- 第 667 行: `# TODO get from config`
- 第 760 行: `# TODO fix here by config`
- 代码中有未完成的工作标记

**修改位置**: `modeling_pi0_small.py` 第 667, 760 行

**操作步骤**:

**情况 1: 这些参数已经从 config 获取**
```python
# 第 667 行（Encoder.__init__）
# 删除 TODO，因为参数已经从 config 传入
self.state_dim = state_dim
self.state_split_dims = state_split_dims
self.state_split= state_split
self.num_image_inputs = num_image_inputs

# 第 760 行（Decoder.__init__）
# 删除 TODO，因为参数已经从 config 传入
self.action_dim = action_dim
self.chunk_size = chunk_size
```

**情况 2: 如果需要保留 TODO**
```python
# 第 667 行
# TODO(future): Consider making drop_rate configurable per image input
self.state_dim = state_dim

# 第 760 行
# TODO(future): Add configurable positional embedding strategies
self.action_dim = action_dim
```

---

### 🟡 优先级中

#### 4. 提取魔法数字为配置常量

**问题**:
- 多处使用硬编码的魔法数字
- 不利于调整和维护

**修改位置**: `modeling_pi0_small.py` 第 32 行之后（模块级常量区）

**操作步骤**:
```python
# 第 32-33 行之后添加
LN_EPS = 1e-6  # 已存在

# 新增常量
POSEMB_MIN_PERIOD = 4e-3
POSEMB_MAX_PERIOD = 4.0
BETA_ALPHA_DEFAULT = 1.5
BETA_BETA_DEFAULT = 1.0
TIME_SCALE = 0.999
TIME_OFFSET = 0.001
```

然后修改使用这些常量的地方:

```python
# 第 58 行
def posemb_sincos(
    timestep: torch.Tensor,
    dim: int,
    min_period: float = POSEMB_MIN_PERIOD,  # 修改
    max_period: float = POSEMB_MAX_PERIOD   # 修改
):
    # ...

# 第 875 行
def sample_time(self, bsize, device):
    time_beta = sample_beta(BETA_ALPHA_DEFAULT, BETA_BETA_DEFAULT, bsize, device)  # 修改
    time = time_beta * TIME_SCALE + TIME_OFFSET  # 修改
    return time.to(dtype=torch.float32, device=device)
```

**备注**: 如果希望这些参数可配置，应将它们添加到 `Pi0SmallConfig` 中。

---

#### 5. 添加类和方法文档字符串

**问题**:
- 大部分类和方法缺少文档字符串
- 影响代码理解和维护

**修改位置**: 多处

**操作步骤示例**:

```python
# TokenSequence 类 (第 116 行)
@dataclass
class TokenSequence:
    """
    Container for token sequences with positional embeddings and masks.

    Attributes:
        tokens (torch.Tensor): Token embeddings of shape (batch, seq, emb_dim).
        pos (torch.Tensor): Positional embeddings of shape (batch, seq, emb_dim) or (seq, emb_dim).
        mask (Optional[torch.Tensor]): Attention mask of shape (batch, seq) or None.
    """
    tokens: torch.Tensor
    pos: torch.Tensor
    mask: Optional[torch.Tensor] = None
    # ...

# AttentionBlock 类 (第 164 行)
class AttentionBlock(nn.Module):
    """
    Multi-head attention with optional QK normalization.

    Args:
        num_heads (int): Number of attention heads.
        embed_dim (int): Embedding dimension.
        normalize_qk (bool, optional): Whether to normalize queries and keys. Defaults to True.
        use_bias (bool, optional): Whether to use bias in linear projections. Defaults to False.
    """
    def __init__(self, num_heads: int, embed_dim: int, normalize_qk: bool = True, use_bias:bool = False):
        # ...

# Encoder 类 (第 654 行)
class Encoder(nn.Module):
    """
    Vision-state encoder that processes images and robot state.

    Encodes multi-view images using ViT backbones and combines them with
    robot state embeddings through a Transformer encoder.

    Args:
        variant (str): Model size variant ("small", "base", etc.).
        state_dim (int): Dimension of robot state vector.
        state_split_dims (tuple): Dimensions for splitting state into parts.
        state_split (bool): Whether to use separate embeddings per state part.
        drop_rate (float): Dropout rate for fully connected layers.
        attn_drop_rate (float): Dropout rate for attention.
        num_image_inputs (int): Number of input camera views.
    """
    def __init__(self, ...):
        # ...

# Decoder 类 (第 751 行)
class Decoder(nn.Module):
    """
    Diffusion decoder that predicts velocity fields for action denoising.

    Takes noisy actions, timestep, and condition tokens to predict
    the velocity field for flow matching.

    Args:
        variant (str): Model size variant.
        action_dim (int): Dimension of action vector.
        chunk_size (int): Number of action steps to predict.
    """
    def __init__(self, ...):
        # ...

# forward 方法 (第 879 行)
def forward(
    self,
    images: Dict[str, torch.Tensor],
    image_masks: Dict[str, torch.BoolTensor],
    state: torch.Tensor,
    actions: torch.Tensor,
    noise: Optional[torch.Tensor] = None,
    time: Optional[torch.Tensor] = None,
):
    """
    Forward pass for training with flow matching loss.

    Args:
        images (Dict[str, torch.Tensor]): Dictionary of image tensors,
            each of shape (batch, 3, height, width).
        image_masks (Dict[str, torch.BoolTensor]): Dictionary of image masks,
            each of shape (batch, num_patches).
        state (torch.Tensor): Robot state tensor of shape (batch, state_dim).
        actions (torch.Tensor): Ground truth actions of shape (batch, chunk_size, action_dim).
        noise (Optional[torch.Tensor]): Optional noise tensor. If None, sampled randomly.
        time (Optional[torch.Tensor]): Optional timestep tensor. If None, sampled randomly.

    Returns:
        PI0Small_VAOutput: Output containing loss and extra metrics.
    """
    # ...

# predict_actions 方法 (第 909 行)
def predict_actions(
    self,
    images: Dict[str, torch.Tensor],
    image_masks: Dict[str, torch.BoolTensor],
    state: torch.Tensor,
    noise: Optional[torch.Tensor] = None,
    time: Optional[torch.Tensor] = None,
):
    """
    Predict actions at inference time using Euler method for ODE solving.

    Args:
        images (Dict[str, torch.Tensor]): Dictionary of image tensors.
        image_masks (Dict[str, torch.BoolTensor]): Dictionary of image masks.
        state (torch.Tensor): Robot state tensor of shape (batch, state_dim).
        noise (Optional[torch.Tensor]): Optional initial noise. If None, sampled randomly.
        time (Optional[torch.Tensor]): Unused, kept for compatibility.

    Returns:
        torch.Tensor: Predicted actions of shape (batch, chunk_size, action_dim).
    """
    # ...
```

---

#### 6. 优化 torch.compile 使用

**问题**:
- 第 860 行直接使用 `torch.compile`
- 在旧版 PyTorch 中可能失败
- 没有配置开关

**修改位置**: `modeling_pi0_small.py` 第 860 行

**操作步骤**:

**方案 1: 添加版本检查**
```python
# 第 860 行
import torch
from packaging import version

# 在 __init__ 方法中
if version.parse(torch.__version__) >= version.parse("2.0.0"):
    self.predict_actions = torch.compile(self.predict_actions, mode="default")
else:
    # PyTorch < 2.0, torch.compile not available
    pass
```

**方案 2: 添加配置开关（推荐）**

先在 `configuration_pi0_small.py` 中添加配置:
```python
class Pi0SmallConfig(PretrainedConfig):
    def __init__(
        self,
        # ... 其他参数
        enable_compile: bool = False,  # 新增
        compile_mode: str = "default",  # 新增
        **kwargs
    ):
        # ...
        self.enable_compile = enable_compile
        self.compile_mode = compile_mode
        super().__init__(**kwargs)
```

然后在 `modeling_pi0_small.py` 中:
```python
# 第 860 行
if self.config.enable_compile and hasattr(torch, 'compile'):
    try:
        self.predict_actions = torch.compile(
            self.predict_actions,
            mode=self.config.compile_mode
        )
    except Exception as e:
        # Compilation failed, fall back to eager mode
        import warnings
        warnings.warn(f"torch.compile failed: {e}. Using eager mode.")
```

---

#### 7. 提取重复的初始化代码

**问题**:
- `_init_lecun` 方法在多个类中重复定义
- `lecun_normal_` 初始化逻辑重复

**修改位置**: `modeling_pi0_small.py` 第 77-82, 187-193, 367-373 行

**操作步骤**:

将初始化函数提取到模块级:

```python
# 第 77 行之后
def lecun_normal_(tensor: torch.Tensor):
    """In-place LeCun normal initialization (var = 1/fan_in)."""
    fan_in = nn.init._calculate_correct_fan(tensor, 'fan_in')
    std = math.sqrt(1.0 / fan_in)
    nn.init.normal_(tensor, mean=0.0, std=std)

def init_lecun_module(module):
    """
    Initialize module weights with LeCun normal distribution.

    Args:
        module: PyTorch module to initialize.
    """
    if isinstance(module, nn.Linear):
        lecun_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
```

然后在各个类中使用:

```python
# AttentionBlock (第 185 行)
class AttentionBlock(nn.Module):
    def __init__(self, ...):
        super().__init__()
        # ... 定义层
        self.apply(init_lecun_module)  # 使用统一函数

    # 删除 _init_lecun 方法

# MLPBlock (第 365 行)
class MLPBlock(nn.Module):
    def __init__(self, ...):
        super().__init__()
        # ... 定义层
        self.apply(init_lecun_module)  # 使用统一函数

    # 删除 _init_lecun 方法

# Encoder (第 691-692, 702-703 行)
# 将重复的初始化替换为函数调用
for i in range(self.num_image_inputs):
    key = f"image_{i}"
    # ...
    init_lecun_module(self.projs[key])  # 替换

if not self.state_split:
    init_lecun_module(self.state_proj)  # 替换

# Decoder (第 775-785 行)
# 将重复的初始化替换为函数调用
init_lecun_module(self.time_mlp_in)
init_lecun_module(self.time_mlp_out)
init_lecun_module(self.in_proj)
init_lecun_module(self.out_proj)
```

---

### 🟢 优先级低

#### 8. 类名命名规范

**问题**:
- `PI0Small_VAOutput` 不符合 Python PEP 8 命名规范
- 应使用 PascalCase 且不使用下划线

**修改位置**: `modeling_pi0_small.py` 第 17, 904 行

**操作步骤**:
```python
# 第 17 行
@dataclass
class Pi0SmallVAOutput(ModelOutput):  # 修改类名
    """
    Output class for PI0Small Vision-Action model.
    # ...
    """
    loss: Optional[torch.FloatTensor] = None
    extra_metrics: Optional[Dict[str, torch.FloatTensor]] = None

# 第 904 行
return Pi0SmallVAOutput(  # 修改使用
    loss=loss,
    extra_metrics={}
)
```

---

#### 9. 优化 get_variant 函数

**问题**:
- 定义了多个 variant 选项，但只实现了 "small"
- 会导致使用其他 variant 时运行失败

**修改位置**: `modeling_pi0_small.py` 第 30, 34-54 行

**操作步骤**:

**方案 1: 实现所有 variant（工作量大）**
```python
def get_variant(variant: Variant, encoder: bool, **kwargs) -> Tuple[nn.Module, int]:
    if variant == "tiny":
        if encoder:
            return TransformerEncoder(
                num_layers=6,
                num_heads=4,
                emb_dim=256,
                mlp_dim=1024,
                **kwargs,
            ), 256
        else:
            return TransformerDecoder(
                num_layers=6,
                num_heads=4,
                emb_dim=256,
                cond_dim=256,
                mlp_dim=1024,
                **kwargs,
            ), 256

    elif variant == "small":
        # ... 现有实现

    elif variant == "base":
        # ... 实现

    # ... 其他 variant

    raise ValueError(f"Invalid transformer variant: {variant}")
```

**方案 2: 移除未实现的选项（推荐）**
```python
# 第 30 行
Variant = Literal["small"]  # 只保留已实现的

def get_variant(variant: Variant, encoder: bool, **kwargs) -> Tuple[nn.Module, int]:
    if variant == "small":
        # ... 现有实现

    raise ValueError(f"Invalid transformer variant: {variant}. Only 'small' is currently supported.")
```

**方案 3: 添加占位符和警告**
```python
def get_variant(variant: Variant, encoder: bool, **kwargs) -> Tuple[nn.Module, int]:
    if variant in ["dummy", "tiny", "base", "large"]:
        import warnings
        warnings.warn(
            f"Variant '{variant}' is not fully implemented. Falling back to 'small'."
        )
        variant = "small"

    if variant == "small":
        # ... 现有实现

    raise ValueError(f"Invalid transformer variant: {variant}")
```

---

#### 10. 添加模块级文档字符串

**问题**:
- 文件顶部缺少模块说明
- 不利于理解文件整体结构

**修改位置**: `modeling_pi0_small.py` 第 1 行之前

**操作步骤**:
```python
"""
Pi0 Small Vision-Action Model Implementation.

This module implements a diffusion-based policy model for robot learning.
The model uses flow matching to generate action sequences conditioned on
visual observations and robot state.

Architecture:
- Encoder: Multi-view ViT + Transformer encoder
- Decoder: Transformer decoder with adaptive layer normalization
- Training: Flow matching with velocity prediction
- Inference: Euler method ODE solving

Classes:
    - Pi0SmallModel: Main model class
    - Encoder: Vision-state encoder
    - Decoder: Diffusion decoder
    - TokenSequence: Token container with pos embeddings
    - AttentionBlock, MLPBlock: Transformer building blocks

Example:
    >>> config = Pi0SmallConfig(chunk_size=50)
    >>> model = Pi0SmallModel(config)
    >>> output = model(images, image_masks, state, actions)
"""

import math
import timm
# ...
```

---

## 三、执行计划

### 阶段 1: 必须修复（预计 30 分钟）

1. ✅ 配置文件 - 添加 `denoising_num_steps` 参数
2. ✅ 配置文件 - 添加类型注解
3. ✅ 配置文件 - 添加参数文档
4. ✅ 模型文件 - 统一注释语言（选择英文或中文）
5. ✅ 模型文件 - 修复类型注解不一致
6. ✅ 模型文件 - 处理 TODO 注释

### 阶段 2: 强烈建议（预计 1 小时）

7. ⭕ 配置文件 - 添加参数验证
8. ⭕ 模型文件 - 提取魔法数字为配置常量
9. ⭕ 模型文件 - 添加类和方法文档字符串
10. ⭕ 模型文件 - 优化 torch.compile 使用
11. ⭕ 模型文件 - 提取重复的初始化代码

### 阶段 3: 可选优化（预计 30 分钟）

12. ⭕ 模型文件 - 修复类名命名规范
13. ⭕ 模型文件 - 优化 get_variant 函数
14. ⭕ 模型文件 - 添加模块级文档字符串

---

## 四、验证检查清单

完成优化后，请检查以下项目:

- [ ] 代码能够正常运行，无 AttributeError
- [ ] 所有类型注解正确，IDE 无警告
- [ ] 注释语言统一（全英文或全中文）
- [ ] 所有公共类和方法都有文档字符串
- [ ] 配置参数都有清晰的说明
- [ ] 没有未处理的 TODO 注释
- [ ] 代码通过 pylint/flake8 检查
- [ ] 单元测试通过（如果有）

---

## 五、参考资料

- **Python PEP 8**: https://peps.python.org/pep-0008/
- **Google Python Style Guide**: https://google.github.io/styleguide/pyguide.html
- **HuggingFace Model Guidelines**: https://huggingface.co/docs/transformers/custom_models
- **Type Hints (PEP 484)**: https://peps.python.org/pep-0484/

---

## 六、注意事项

1. **向后兼容性**: 修改配置类时注意保持向后兼容，避免破坏现有 checkpoint
2. **测试覆盖**: 每次修改后运行测试确保功能正常
3. **文档同步**: 修改参数后同步更新所有相关文档
4. **代码审查**: 重要修改建议进行代码审查

---

**文档创建时间**: 2025-12-21
**最后更新**: 2025-12-21
**负责人**: Claude Code
