# qwen3_adv 模型实现计划

## 需求总结

基于 `qwen3_value` 模型创建新的 `qwen3_adv` 模型，用于预测两个状态之间的价值差（advantage）。

### 核心差异

| 特性 | qwen3_value | qwen3_adv |
|------|-------------|-----------|
| 输入 | 单个状态（每相机 1 张图） | 状态对（每相机 2 张图 `[img1, img2]`） |
| state | 单个向量 | 向量对 `[state1, state2]` |
| 输出 | 分类 (202 bins) | 回归（无限制范围） |
| 损失 | CrossEntropy | MSE |
| 标签 | 单个 value | 两个 value 计算差值 |

### 数据格式说明

key_mapping 结构与 qwen3_value **一致**，但每个 key 对应的数据是**一对**：
```python
# qwen3_value 的数据
instance["observation.images.head"]  # shape: (H, W, 3)
instance["state"]                    # shape: (D,)

# qwen3_adv 的数据
instance["observation.images.head"]  # shape: (2, H, W, 3) - 图片对
instance["state"]                    # shape: (2, D) - state 对
```

## 创建的文件

### 1. `__init__.py`

注册模型到 HuggingFace AutoConfig/AutoModel/AutoProcessor。

### 2. `configuration_qwen3_adv.py`

```python
class Qwen3AdvConfig(PretrainedConfig):
    model_type = "qwen3adv"

    def __init__(
        self,
        vl_config: dict = {...},  # 复用 qwen3_value 的配置
        freeze_vision_tower: bool = False,
        **kwargs,
    ):
        # 移除 num_value_bins（不再需要分类）
```

### 3. `modeling_qwen3_adv.py`

主要修改点：
- 输出类：`Qwen3AdvOutput`，包含 `loss` 和 `extra_metrics`
- 预测头：`nn.Linear(hidden_size, 1)` 输出标量值
- 损失函数：`nn.MSELoss()`
- forward：输入包含两个状态的图片和state，直接预测 advantage
- 推理方法：`predict_advantage()` 直接返回标量差值

模型结构：
```
输入: pixel_values (包含 state1 和 state2 的所有图片)
      input_ids (prompt 包含两个状态的信息)
      ↓
Qwen3VL backbone 编码
      ↓
提取 last token 的 hidden states
      ↓
adv_head (Linear → 1) 直接预测 advantage
      ↓
输出: advantage 标量
```

### 4. `processor_qwen3_adv.py`

主要修改点：

**key_mapping 与 qwen3_value 一致**（但每个 key 对应图片对/state对）。

**`__call__` 方法修改**:
- 从每个 key 中取出图片对 `[img1, img2]`
- 将两个状态的图片分开处理后拼接
- state 也从 `(2, D)` 分成两个向量分别处理
- 训练时计算 `advantage = value2 - value1` 作为标签（浮点数）

**prompt 格式**:
```
{image_tokens_state1} {image_tokens_state2}
Task: {text}
State1: {state1_string}; State2: {state2_string};
Advantage:
```

**transform pipeline 修改**:
- `build_input_transforms()`: 处理图片对而非单张图片
- 图片增强需要对每个状态的图片分别处理

## 修改的文件

### `src/models/__init__.py`

添加新模型到 `_MODEL_IMPORTS`:
```python
_MODEL_IMPORTS = {
    ...
    "qwen3value": "src.models.rm.qwen3_value",
    "qwen3adv": "src.models.rm.qwen3_adv",  # 新增
    ...
}
```

## 实现进度

- [x] 创建 qwen3_adv 目录
- [x] 创建 configuration_qwen3_adv.py
- [x] 创建 modeling_qwen3_adv.py
- [x] 创建 processor_qwen3_adv.py
- [x] 创建 __init__.py
- [x] 在 src/models/__init__.py 中注册新模型

## Bug 修复记录

### 图片处理逻辑修复 (2024-01)

**问题**：原始实现中 `create_image_pair_transform` 存在逻辑错误。

**解决方案**：
- 删除了 `create_image_pair_transform` 方法
- 直接使用 `BaseProcessor.create_image_transform`，它已经能处理多帧 `(N, H, W, C)` 输入
- 修改 `__call__` 方法，从 `(2, C, H, W)` 的图片对中取 `img[0]` 和 `img[1]`

**修改的方法**：
1. `build_input_transforms` - 改用 `create_image_transform`
2. `build_eval_transforms` - 改用 `create_image_transform`
3. `__call__` - 修正图片访问逻辑
