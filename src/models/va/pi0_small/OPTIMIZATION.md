# pi0_small 模型代码优化任务清单

本文档记录 `src/models/va/pi0_small/modeling_pi0_small.py` 的优化步骤规划，目标是：在不改变模型功能与训练/推理语义的前提下，提升代码一致性、可读性与可维护性，并在可控范围内获得更好的性能表现。

## 总体原则

- **先正确性、后性能**：优先修复接口不一致、类型标注错误、潜在副作用等问题，再做性能优化。
- **奥卡姆剃刀**：不引入不必要的新抽象/依赖；每一步改动都应有明确收益与验证方式。
- **离线友好**：验证步骤尽量不依赖网络下载（例如避免在测试中触发 HuggingFace 权重下载）。

## 任务列表（按优先级）

### 1) 统一输入接口（正确性优先）

**目的**
- 修复当前 `Pi0SmallModel.forward()/predict_actions()` 的类型标注（`Dict[str, Tensor]`）与 `Encoder.forward()` 的实际用法（按下标访问）不一致的问题，避免隐性 bug 与后续调用混乱。

**计划操作**
- 选择并固化一种输入格式：`images/image_masks` 建议统一为 `Sequence[Tensor]`（与仓库中 `src/models/vla/pi0/modeling_pi0.py` 等实现风格一致）。
- 同步修改：
  - `Pi0SmallModel.forward()` / `Pi0SmallModel.predict_actions()` 的签名与类型标注。
  - `Encoder.forward()` 的 docstring 与变量命名（`img_masks` vs `image_masks`）保持一致。
- 明确 mask 的期望形状（例如 `(B,)` 或 `(B, N)`），并做最小的形状规整，减少调用侧负担。

**验收点**
- 仅凭类型/注释即可清楚如何组织 `images` 与 `image_masks`。

### 2) 删除明显冗余/未使用代码（低风险清理）

**目的**
- 降低阅读成本，减少“看起来支持但实际未实现”的接口。

**计划操作**
- 移除未使用的参数/变量，例如：
  - `AttentionBlock.forward(..., attention_fn=None)` 中的 `attention_fn`（当前未使用）。
  - `Decoder.forward()` 中未使用的 `pos` 局部变量等。
- 精简 `Variant`/`get_variant()`：
  - 若仅支持 `"small"`，则将类型与错误信息收敛到真实支持范围；或补齐其他 variant 的实现（二选一，优先选最小改动）。

**验收点**
- `rg "TODO|unused"` 的噪声显著减少，接口表达与实际能力一致。

### 3) 复用小型公共逻辑（减少重复）

**目的**
- 去除重复代码片段，让关键逻辑更聚焦。

**计划操作**
- 抽取一个小工具函数用于规整 `cond` 形状（当前多处重复 `cond.ndim == 3 and cond.shape[1] == 1: cond = cond.squeeze(1)`）。
- 将 `AttentionBlock`/`MLPBlock` 内重复的 LeCun 初始化逻辑统一复用现有 `lecun_normal_()`（保持初始化语义不变）。

**验收点**
- 同类逻辑只出现一次，实现处更短、更一致。

### 4) 避免对 `TokenSequence` 的原地改写（消除副作用）

**目的**
- 当前 `TransformerEncoder/Decoder.forward()` 会直接修改传入对象的 `tokens/pos`，增加调试难度，也容易引入调用链副作用。

**计划操作**
- 将原地写入替换为局部变量变换（例如 `tokens = tokens + pos`、`pos = zeros_like(pos)`），最后构造新的 `TokenSequence` 返回。
- 对 cross-attention 条件 `xattn_cond` 同样避免原地改写 `pos`。

**验收点**
- `forward()` 函数内部不修改入参对象字段，调用方可安全复用输入对象。

### 5)（可选）Attention 走 SDPA 路径（性能/兼容性）

**目的**
- 利用 PyTorch `scaled_dot_product_attention` 获得更好的性能与对 FlashAttention/SDPA 后端的兼容性，同时减少显式 `einops.repeat` 的 mask 扩展开销。

**计划操作**
- 在 `AttentionBlock` 内优先尝试 `torch.nn.functional.scaled_dot_product_attention`：
  - 兼容 `mask` 的布尔/加性形式（根据当前 mask 语义选择最小改动的适配方式）。
  - 保留现有手写 attention 作为 fallback（例如当 dtype/设备/形状不满足时）。

**验收点**
- 在支持 SDPA 的环境中能走 SDPA 分支；不支持时行为与现有实现一致。

### 6) 缓存 sin/cos 位置编码频率表（减少重复计算）

**目的**
- `posemb_sincos()` 每次都会构造 `freqs`，在 denoising 循环中会被反复调用，存在额外开销。

**计划操作**
- 将 `freqs` 缓存为 module buffer（按 `dim/device/dtype` 进行最小化缓存策略），在重复调用时直接复用。

**验收点**
- 多次调用 `posemb_sincos()` 时不重复创建频率表张量（至少在同一 device/dim 下）。

### 7) `predict_actions` 循环与 `torch.compile` 行为优化（可读性与可控性）

**目的**
- 0-d tensor 的 `while` 控制流可读性较差，也可能影响编译/trace；此外当前无条件 `torch.compile(self.predict_actions, ...)` 可能带来启动开销与环境脆弱性。

**计划操作**
- 将 `while time >= ...` 重写为 `for step in range(denoise_num_steps)` 的明确迭代（保持同样的 Euler 更新）。
- 为 `torch.compile` 增加开关（建议：config 字段或环境变量），默认不强制 compile，避免在不支持的环境中启动即失败。

**验收点**
- 推理循环逻辑更直观；是否 compile 可由用户显式控制。

### 8) 最小化验证（不依赖网络）

**目的**
- 确保重构没有破坏基本导入、前向形状与关键路径。

**计划操作**
- 增加或补充一个离线 smoke test（mock/stub 掉 `AutoModel.from_pretrained`，避免下载）。
- 运行最小检查：
  - `python -m py_compile src/models/va/pi0_small/modeling_pi0_small.py`
  - 如仓库已有相关测试，再跑 `pytest -q` 的最小子集（仅覆盖本次改动范围）。

## 备注：WANDB_PROJECT 的配置

- `WANDB_PROJECT` 一般是 WandB 客户端读取的**环境变量**，不是 trainer 的显式参数。
- 训练是否上报 WandB 主要由 HuggingFace `TrainingArguments.report_to` 控制（例如配置里 `report_to: "wandb"` 才会启用）。

