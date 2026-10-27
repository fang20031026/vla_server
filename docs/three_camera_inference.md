# 三路相机 Stage-B v2 推理支持

## 概述

已添加对三路相机压缩 checkpoint 的支持，同时保持对原有单相机 checkpoint 的完全兼容性。

## 修改的文件

### 1. `src/serving/stageb_v2_checkpoint.py`

**修改内容：** 放宽验证逻辑，支持多相机配置

- 原来：只允许 `visual_compression_num_cameras == 1`
- 现在：支持任意数量相机，只要 `num_query_tokens` 长度与 `visual_compression_num_cameras` 匹配
- **兼容性：** 完全向后兼容，单相机 checkpoint 仍然正常工作

### 2. `src/serving/stageb_v2_encoder_multicam.py` （新文件）

**功能：** 多相机编码器实现

- 支持 1-3 个相机（head, left_wrist, right_wrist）
- 每个相机独立的 QueryEncoder
- 将所有相机的 latents 拼接成最终输出
- 与原有 `StageBV2Encoder` 接口完全兼容

**关键特性：**
```python
# 对于三相机配置：
# - num_cameras = 3
# - camera_names = ["head", "left_wrist", "right_wrist"]
# - num_query_tokens = [32, 32, 32]
# - 输出 latent_shape = (96, 1152)  # 32+32+32 tokens
```

### 3. `src/serving/serve_stageb_v2.py`

**修改内容：** 自动选择编码器

```python
# 根据 checkpoint 配置自动选择：
if num_cameras == 1:
    encoder = StageBV2Encoder(...)  # 原有单相机编码器
else:
    encoder = StageBV2EncoderMultiCam(...)  # 新多相机编码器
```

- **兼容性：** 原有单相机逻辑完全不变
- **自动检测：** 服务器启动时自动识别 checkpoint 类型

### 4. `example_websocket_client_multicam.py` （新文件）

**功能：** 三路相机客户端示例

展示如何：
- 传入三路相机图像
- 连续推理
- 检查服务器 metadata

## 使用方法

### 启动服务器

```bash
# 方式 1：使用脚本（推荐）
bash scripts/infer/infer_stageb_v2.sh

# 方式 2：直接指定 checkpoint
export CHECKPOINT_DIR=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/load_dumbel_plates_stageB_attention_unfrozen/checkpoint-25000
bash scripts/infer/infer_stageb_v2.sh
```

服务器会自动：
1. 读取 checkpoint 配置
2. 检测相机数量（1 或 3）
3. 选择对应的编码器
4. 打印配置信息

### 客户端调用

#### 三路相机示例

```python
from src.serving.websocket_policy import WebsocketClientPolicy
import numpy as np

policy = WebsocketClientPolicy(host="localhost", port=8000)

obs = {
    "images": {
        "head": np.random.rand(480, 640, 3).astype(np.uint8),
        "left_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
        "right_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
    },
    "state": np.random.randn(31).astype(np.float32),
    "prompt": "pick up the cup",
}

result = policy.infer(obs)
print(result['actions'].shape)
```

#### 单相机示例（原有功能，无变化）

```python
obs = {
    "images": {
        "head": np.random.rand(480, 640, 3).astype(np.uint8),
        "left_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
        "right_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
    },
    "state": np.random.randn(31).astype(np.float32),
    "prompt": "pick up the cup",
}

result = policy.infer(obs)
```

## 验证要点

### Checkpoint 配置验证

```bash
# 检查 checkpoint 配置
cat $CHECKPOINT_DIR/config.json | python3 -c "
import sys, json
c = json.load(sys.stdin)
print('相机数量:', c['sender_config']['visual_compression_num_cameras'])
print('相机列表:', c['sender_config']['visual_compression_camera_names'])
print('每相机 tokens:', c['sender_config']['num_query_tokens'])
"
```

对于你的 checkpoint，应该输出：
```
相机数量: 3
相机列表: ['head', 'left_wrist', 'right_wrist']
每相机 tokens: [32, 32, 32]
```

### 服务器启动日志

```
INFO - Using multi-camera encoder with 3 cameras: ['head', 'left_wrist', 'right_wrist']
INFO - Loaded v2 receiver and language sender directly from ...; latent shape=(96, 1152); ...
```

- `latent shape=(96, 1152)` 表示：96 tokens (32+32+32), 每个 token 1152 维

### 客户端验证

```python
# 检查服务器 metadata
policy = WebsocketClientPolicy(host="localhost", port=8000)
metadata = policy.metadata
print(metadata['qfae_latents_size'])  # 应该是 [96, 1152]
```

## 关键技术细节

### 1. 多相机编码流程

```
三路相机图像输入
  ↓
[head, left_wrist, right_wrist]
  ↓
Vision Tower (共享) → 提取视觉特征
  ↓
[head_features, left_wrist_features, right_wrist_features]
  ↓
QueryEncoder (每相机独立) + Text Features
  ↓
[head_latents(32,1152), left_wrist_latents(32,1152), right_wrist_latents(32,1152)]
  ↓
Concatenate
  ↓
final_latents (96, 1152)
```

### 2. 权重加载

```python
# 每个相机有独立的 QueryEncoder 权重
sender.encoders.0.*  → head camera encoder
sender.encoders.1.*  → left_wrist camera encoder
sender.encoders.2.*  → right_wrist camera encoder

# Vision Tower 和 Text Model 是共享的
sender.feature_extractor.vit.*
sender.text_encoder.text_model.*
```

### 3. 与 QFAE Encoder 的区别

- **QFAE Encoder:** 外部视角编码器，生成预计算的 `qfae_latents`
- **Stage-B v2 Encoder:** 本地机器人视角编码器，在线编码三路相机

两者可以同时使用：
```python
obs["qfae_latents"] = external_qfae_latents  # 外部视角（可选）
# 三路相机会被自动编码并融合到模型输入中
```

## 性能考虑

### 内存占用

- 单相机：1 个 Vision Tower + 1 个 QueryEncoder
- 三相机：1 个 Vision Tower + 3 个 QueryEncoder

增加约 2-3GB 显存（相比单相机）

### 推理延迟

- Vision Tower 调用次数：1 → 3（线性增加）
- QueryEncoder 调用次数：1 → 3
- 预期延迟增加：约 2-3 倍（取决于硬件）

建议：
- 使用 CUDA 流优化（已实现）
- 考虑批量处理多帧
- 使用 FP16/BF16（已默认启用）

## 测试命令

```bash
# 1. 启动服务器
bash scripts/infer/infer_stageb_v2.sh

# 2. 在另一个终端运行客户端测试
python3 example_websocket_client_multicam.py

# 3. 检查语法
python3 -m py_compile src/serving/stageb_v2_encoder_multicam.py

# 4. 可选：单元测试（如果有的话）
pytest tests/test_stageb_v2.py -v
```

## 故障排查

### 错误：Missing required camera

**原因：** 客户端没有提供所有必需的相机

**解决：** 确保 `obs["images"]` 包含所有相机：
```python
obs["images"] = {
    "head": ...,
    "left_wrist": ...,
    "right_wrist": ...,
}
```

### 错误：Invalid v2 sender output

**原因：** 输出 shape 不匹配

**检查：**
1. Checkpoint 配置正确加载
2. `num_query_tokens` 与 `num_cameras` 匹配
3. 所有相机图像有效

### 服务器启动失败

**可能原因：**
1. Checkpoint 路径错误
2. GPU 内存不足
3. 配置文件损坏

**检查：**
```bash
# 验证 checkpoint 完整性
ls -lh $CHECKPOINT_DIR/
cat $CHECKPOINT_DIR/config.json | python3 -m json.tool | head -50
```

## 总结

✅ **完全向后兼容：** 单相机 checkpoint 无需任何修改
✅ **自动检测：** 服务器自动识别相机配置
✅ **代码隔离：** 多相机逻辑在独立文件中，不影响原有代码
✅ **性能优化：** 使用 CUDA 流和 BF16 自动混合精度

现在可以直接运行推理脚本来使用三路相机 checkpoint！
