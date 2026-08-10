# 推理侧改造笔记

记录训练侧代码搬到推理侧时踩过的坑。**训练侧的设计取舍不能直接照搬到推理侧** —— 这是本文档所有条目的共同根源。

---

## 1. torch.compile：不要照搬训练侧的"关掉"决定

### 现象
`pi05_qfae` 和 `pi05_share_vision` 的 modeling 文件里都有一段注释，说明为什么去掉了原生 pi0.5 的 `torch.compile`：

> 去掉它：N/M 可变 —— 每换一个 latent 数就是一次新输入形状，会反复触发重编译，收益被编译开销吃掉。

### 为什么这个理由对推理侧不成立
"N/M 可变"指的是**跨实验、跨 checkpoint** 可变（今天训 48 个 latent，明天试 16 个）。
但推理服务加载的是**单个固定的 checkpoint**：
- `qfae_num_latents` 写在 config 里，固定
- 数据集的 latent 列宽度固定
- 一次编译之后每帧都命中缓存

所以推理侧必须恢复 `torch.compile`。

### 实测收益（A 侧原生 pi05，denoise_num_steps=10）
| | 首次 | 稳定态 |
|---|---|---|
| 无 compile | 859 ms | 255 ms |
| 有 compile | ~33-77 s | **92 ms** |

2.8 倍加速，代价是一次性的编译开销（落在 `warm_up_model` 阶段）。

### 有界的额外重编译
- client 有时不发 latents → prefix 少 48 个 token → 第二种形状，再编译一次
- `denoise_num_steps` 变化 → 但它在 server 启动时就固定了

两种都是**有界**的（各一次），不是注释担心的"反复"。

### 正确做法
`modeling_*.py` 的 `__init__` 里，与 `modeling_pi05.py:438` 对齐：
```python
torch.set_float32_matmul_precision("high")
self.predict_actions = torch.compile(self.predict_actions, mode="default")
```

### ⚠️ 这个错误犯过两次
第一次在 `pi05_qfae` 上改对了，第二次在 `pi05_share_vision` 上又照搬了注释里的说法。
**教训**：看到"因为 X 可变所以关掉优化"这类注释，先问一句"X 在推理时到底变不变"。

---

## 2. Encoder 延迟构建：应该直接退化，不是尝试构建

### 背景
`pi05_share_vision`（joint 模式）在训练时**自己编码**外部视角：
```python
self.latent_encoder = build_latent_encoder(...)   # __init__ 里无条件构建
latents, _, _ = self._encode_external_view(images, image_masks)   # 每次 forward 都调
```

推理侧不需要这个 —— latents 由 A 侧编码好通过网络传来。而且 `encoders/qfae.py`
会 `from src.models.va.siglip_qfae...` 导入训练仓库的模块，推理环境里不存在。

### 走过的弯路
先把构建改成延迟（`__init__` 里置 `None`，第一次用到时再 import + 构建）。
这在"每帧都带 latents"的前提下能跑，但真机上一旦有一帧不带 latents
（比如用真实数据 warm-up、或 A 侧还没启动），就会走到延迟构建那行，
立刻因为 import 失败而崩掉整个服务。

### 正确做法
推理侧**永远不应该构建 encoder**。`_encode_external_view` 开头直接退化：
```python
if self.latent_encoder is None:
    self._latent_keep_frac = None
    return None, None, {}       # 退化为原生 pi0.5
```

语义上是自洽的：
- obs 带 latents → `predict_actions` 的 `qfae_latents` 分支，不进这个方法
- obs 不带 latents → 进这个方法 → 没有外部视角 → 退化

### 附带要处理的三处
`__init__` 里 `latent_encoder = None` 之后，这几处会 `AttributeError`：
1. `latent_dim = self.latent_encoder.latent_dim` → 改从 `config.latent_encoder_kwargs` 读
2. `embed_prefix` 里的 `expected = self.latent_encoder.latent_dim` → 同上
3. `__init__` 和 `from_pretrained` 里的 `_maybe_load_latent_encoder_checkpoint()` → 注释掉

---

## 3. warm-up 的 mock observation 要带上 latents

`Policy._warm_up_model()` 调 `processor.generate_mock_observation()`。
如果 processor 声明了 `qfae_latents_key` 但 mock obs 不含该字段，
warm-up 就会走"无 latents"路径 —— 编译出来的是错的那条分支的图。

`generate_mock_observation()` 里补上：
```python
if self.qfae_latents_key:
    obs[self.qfae_latents_key] = np.zeros((48, 1152), dtype=np.float32)
```

---

## 4. async 服务端的定长共享内存

`websocket_policy_asynchronous.py` 是**双进程**：子进程收 WebSocket 后把观测
逐字段写入定长共享内存，父进程读回来重新组装 `obs_dict` 再调 `policy.infer`。

**任何新字段都必须同时改四处**，否则在进程边界被静默丢弃：
1. `BufferConfig` 加尺寸 + 开关
2. `SharedBuffers.create()` 条件分配（+ `close()` 释放）
3. 子进程 `_write_observation_to_buffers` 写入
4. 父进程 `_process_inference` 读取 + 拼进 `obs_dict`

### 这里有个必须配的 valid 标志
共享内存是**零初始化**的，所以"全零的 latents"和"client 从未发送"在缓冲区里
完全一样。把零当有效传下去，模型会 attend 一个空视角 —— `Pi05QfaeProcessor`
的注释专门警告过这点（它用零填充时一定配 `False` mask）。

所以另开一个 `qfae_latents_valid` 标志，且**在发送与未发送两条分支上都写**，
否则 client 中途停发时会静默复用上一帧的外部视角。

### 曾经的误判
第一次排查真机动作差，我只改了 processor 层的 `key_mapping`（加 `qfae_latents`）。
那个修复本身是对的，但位于丢弃点**之后** —— async 下数据早在进程边界就没了，
所以完全无效。**在 async 模式下排查字段丢失，先看共享内存有没有它的位置。**

sync 路径整包传递 obs，不受此影响。

---

## 5. 两个仓库的顶层包都叫 `src`

训练仓库和 vla_server 都有顶层包 `src`。先加载的那个会占住这个名字，
`sys.path.insert` **无法**让 `import src.models.va...` 解析到另一个仓库
（Python 不会因路径变化重新解析已导入的包）。

需要跨仓库加载时（比如 `QueryEncoder` 只在训练仓库有），以别名注册该目录为包：
```python
pkg = types.ModuleType("_qfae_ext")
pkg.__path__ = [str(base_dir)]     # 让相对导入能在此目录内解析
sys.modules["_qfae_ext"] = pkg
# 再用 importlib.util.spec_from_file_location 加载子模块，
# 加载前先 sys.modules[full_name] = mod，供其内部的相对导入回查
```
见 `src/serving/policy_with_encoder.py::_import_from_training_repo`。

---

## 6. dtype 不要硬编码

`pi05` 的 `keep_selected_params_float32` 让 vision tower 的部分参数保持 fp32，
实测 `vision_tower(...).last_hidden_state` 输出 **float32**，尽管
`torch_dtype="bfloat16"`。

给 encoder 喂这份 features 时，encoder 权重应在调用时**按实际输入 dtype 对齐**，
而不是启动时硬转 bfloat16：
```python
target_dtype = vision_features[0].dtype
if self.encoders[0].input_proj.weight.dtype != target_dtype:
    self.encoders.to(target_dtype)
```

---

## 7. 复用 SigLIP features 要取对位置

QFAE encoder 需要的是 **projector 之前、未裁剪** 的 vision tower 输出
（256 token × 1152 dim）。而 pi0.5 的通路上：

| 位置 | 形状 | 能否喂 encoder |
|---|---|---|
| `vision_tower(...).last_hidden_state` | (B, 256, 1152) | ✅ 就是这个 |
| `embed_image` = `get_image_features` 的返回 | (B, 256, **2048**) | ❌ 过了 projector |
| `embed_prefix` 里裁剪后 | (B, **160**, 2048) | ❌ `remove_image_padding=[48,208]` |

所以埋点要放在 `PaliGemmaWithExpertModel.embed_image` 内部，把
`get_image_features` 展开成 `vision_tower → projector` 两步，中间截获。
已核对 HF 源码确认该方法就是这两步、无隐藏操作，并逐比特验证改写前后 pi05 输出一致。

---

## 8. tyro 的 bool 参数是成对开关

`serve_policy.py` 用 tyro 解析参数。`bool` 字段生成的是
`--use-qfae-latents` / `--no-use-qfae-latents` 一对开关，
**不接受** `--use_qfae_latents=True` 这种赋值 —— 会报
`Unrecognized options: True` 并拒绝启动。

shell 脚本里按需选开关名：
```bash
if [ "$USE_QFAE_LATENTS" = "1" ]; then
    QFAE_FLAG="--use-qfae-latents"
else
    QFAE_FLAG="--no-use-qfae-latents"
fi
```

---

## 9. latent 布局与相机顺序：两个静默失败点

这两处写错都**不报错**、模型照样出动作，只会表现为"多视角好像没用"的假结论。
训练侧源码的注释反复警告过，改动涉及 latents 时务必验证。

**布局**：`(N, D)` 和 `(D, N)` 在磁盘/内存里字节完全相同。parquet 存的是拍平的
一维列，reshape 方向写反了模型只会学会忽略这一路。所以 reshape 前校验元素总数，
且 `qfae_latent_dim` 是必须显式给定并校验的，不做推断。

**相机顺序**：`tokens_per_group=[32,8,8]` 对应 head / left_wrist / right_wrist。
顺序颠倒会产出垃圾 latents。验证方法：只改一路相机的图像，确认**仅**对应的
latent 切片发生变化：
```python
# 只改 head 后，应该只有 latents[0:32] 变化
d = [not np.allclose(l1[s:e], l2[s:e]) for s, e in [(0,32),(32,40),(40,48)]]
assert d == [True, False, False]
```

---

## 部署速查

| 角色 | checkpoint | 启动脚本 |
|---|---|---|
| A（sender） | 原生 pi05 + 导出的 encoder | `infer_pi05_sender.sh` |
| B（receiver） | joint / stage B | `infer_pi05_qfae.sh` |

**checkpoint 配套关系要核对**：B 的 `latent_projector` 是和它训练时用的那个
encoder 一起收敛的。A 侧加载的 encoder 必须来自同一次训练，否则 latents 落在
不同子空间 —— 又是一个不报错但无效的失败模式。
joint checkpoint 的 `latent_encoder_checkpoint_path` 字段记录了它期望的 encoder。
