# Pi05-QFAE 推理改造完成总结

## 改造目标
将正常的 pi05 推理脚本改造为支持 pi05_qfae 模型，该模型在正常 pi05 基础上增加了 **48 个外部视角 latent** 输入。

---

## 已完成的工作

### ✅ 1. 模型代码迁移
- 从 `robot-learning-framework-aug-siglip-qfae` 复制 `pi05_qfae` 模型代码到当前项目
- 位置：`/kpfs-intern/frank/vla_server/src/models/vla/pi05_qfae/`
- 包含：
  - `configuration_pi05_qfae.py` - 模型配置
  - `modeling_pi05_qfae.py` - 模型实现
  - `processor_pi05_qfae.py` - 数据处理器

### ✅ 2. 模型注册
- 在 `src/models/__init__.py` 中注册 `pi05_qfae` 模型
- 验证通过：可以正常加载和推理

### ✅ 3. 推理服务适配
修改 `src/serving/policy.py`，支持 `qfae_latents` 传入：
- **`_infer_standard` 方法**：标准推理时支持 latents
- **`_infer_with_rtc` 方法**：RTC 模式推理时支持 latents
- 自动处理 latents 的 shape 转换（`(N, D)` → `(1, N, D)`）
- 自动转换 numpy 数组到 torch tensor
- 自动将 latents 移到正确的设备（GPU）

### ✅ 4. 测试脚本
创建 `test_pi05_qfae_infer.py`，支持：
- ✅ 全零 latents 测试（`--use-zero-latents`）
- ✅ 随机 latents 测试（`--use-random-latents`）
- ✅ 从文件加载 latents（`--latent-file`）
- ✅ 消融实验：对比有无 latents 的效果（`--test-without-latents`）

**测试结果**：所有测试通过 ✅

### ✅ 5. 推理脚本
创建 `scripts/infer/infer_pi05_qfae.sh`：
- 预配置 pi05_qfae 模型路径
- 支持所有标准推理参数（CFG、去噪步数、RTC 等）
- 可直接启动 WebSocket 推理服务

### ✅ 6. WebSocket 客户端示例
创建 `example_websocket_client_qfae.py`：
- 展示如何通过 WebSocket 传入 latents
- 提供多种使用场景的示例代码
- 包含消融实验示例

---

## 核心技术细节

### QFAE Latents 规格
- **Shape**: `(N, 1152)`
  - `N`：外部视角数量（通常为 48）
  - `1152`：SigLIP so400m 的 latent 维度
- **数据类型**：`float32` 或 `torch.FloatTensor`
- **位置**：插入到 prefix 中，在图像 token 之后、语言 token 之前

### 推理流程
```python
# 1. 准备观测数据
obs = {
    "images": {...},
    "state": state_array,
    "prompt": "task description",
    "qfae_latents": latents_array,  # 新增：(48, 1152)
}

# 2. 调用推理
result = policy.infer(obs)

# 3. 获取动作
actions = result["actions"]  # shape: (32, 31)
```

### 数据注入方式（当前实现）
**方式 1：测试脚本直接注入**
```bash
python test_pi05_qfae_infer.py --use-zero-latents
```

**方式 2：WebSocket 客户端注入**
```python
policy = WebsocketClientPolicy(host="localhost", port=8000)
obs["qfae_latents"] = np.load("latents.npy")
result = policy.infer(obs)
```

**方式 3：从外部编码器实时获取**（未来扩展）
```python
# 伪代码
external_images = capture_external_cameras()  # 48 个外部相机
latents = siglip_qfae_encoder.encode(external_images)  # (48, 1152)
obs["qfae_latents"] = latents
```

---

## 使用指南

### 1. 测试推理（离线）
```bash
cd /kpfs-intern/frank/vla_server

# 使用全零 latents 测试
/opt/conda/envs/robot_learning/bin/python test_pi05_qfae_infer.py --use-zero-latents

# 使用随机 latents 测试
/opt/conda/envs/robot_learning/bin/python test_pi05_qfae_infer.py --use-random-latents

# 从文件加载 latents 测试
/opt/conda/envs/robot_learning/bin/python test_pi05_qfae_infer.py --latent-file /path/to/latents.npy

# 消融实验：对比有无 latents
/opt/conda/envs/robot_learning/bin/python test_pi05_qfae_infer.py --use-zero-latents --test-without-latents
```

### 2. 启动推理服务
```bash
cd /kpfs-intern/frank/vla_server

# 启动 WebSocket 服务
bash scripts/infer/infer_pi05_qfae.sh

# 自定义参数
CHECKPOINT_DIR=/path/to/checkpoint PORT=8001 bash scripts/infer/infer_pi05_qfae.sh
```

### 3. WebSocket 客户端调用
```python
from src.serving.websocket_policy import WebsocketClientPolicy
import numpy as np

# 连接服务
policy = WebsocketClientPolicy(host="localhost", port=8000)

# 准备数据
obs = {
    "images": {"head": img1, "left_wrist": img2, "right_wrist": img3},
    "state": state_vector,
    "prompt": "pick up the cup",
    "qfae_latents": np.zeros((48, 1152), dtype=np.float32),  # 或真实 latents
}

# 推理
result = policy.infer(obs)
actions = result["actions"]
```

---

## 文件清单

### 新增文件
```
/kpfs-intern/frank/vla_server/
├── src/models/vla/pi05_qfae/          # pi05_qfae 模型代码
│   ├── configuration_pi05_qfae.py
│   ├── modeling_pi05_qfae.py
│   └── processor_pi05_qfae.py
├── scripts/infer/infer_pi05_qfae.sh   # pi05_qfae 推理脚本
├── test_pi05_qfae_infer.py            # 离线测试脚本
└── example_websocket_client_qfae.py   # WebSocket 客户端示例
```

### 修改文件
```
/kpfs-intern/frank/vla_server/
├── src/models/__init__.py             # 新增 pi05_qfae 注册
└── src/serving/policy.py              # 支持 qfae_latents 传递
```

---

## 下一步建议

### 短期（测试阶段）
1. ✅ **使用全零 latents** 验证模型加载和推理流程
2. ✅ **使用随机 latents** 验证数据管线正确性
3. ⏳ **准备真实 latents 数据**：
   - 从训练数据集中提取样本的 latents
   - 保存为 `.npy` 文件
   - 使用测试脚本验证效果

### 中期（部署准备）
4. ⏳ **集成 SigLIP-QFAE 编码器**：
   - 实时编码外部相机图像
   - 生成 latents 并传入推理
5. ⏳ **性能优化**：
   - latent 缓存（固定场景）
   - 批量推理支持
6. ⏳ **监控和日志**：
   - 记录推理时是否使用了 latents
   - 对比有无 latents 的推理效果

### 长期（生产环境）
7. ⏳ **多相机支持**：
   - 支持动态数量的外部视角（非固定 48 个）
   - 相机位置标定和映射
8. ⏳ **容错机制**：
   - 外部相机故障时自动降级（不使用 latents）
   - 部分 latents 缺失时的处理策略

---

## 常见问题

### Q1: 不传入 latents 会报错吗？
**A**: 不会。如果不传入 `qfae_latents`，模型会自动使用正常的 pi05 推理流程，但精度可能下降。

### Q2: Latents 的数量必须是 48 个吗？
**A**: 不是。模型支持任意数量的 latents（只要 shape 是 `(N, 1152)`）。48 是这个 checkpoint 训练时使用的数量。

### Q3: 如何获取真实的 latents？
**A**: 需要使用 SigLIP-QFAE 编码器对外部视角图像进行编码。编码器应该与训练时使用的一致。

### Q4: 测试时推理结果全是小数值正常吗？
**A**: 正常。使用全零或随机 latents 时，模型输出可能不准确。需要使用真实 latents 才能得到正确的推理结果。

### Q5: 如何对比有无 latents 的效果？
**A**: 使用测试脚本的 `--test-without-latents` 参数，或在真实场景中分别测试成功率。

---

## 验证清单

- [x] 模型代码复制完整
- [x] 模型注册成功
- [x] 推理服务启动正常
- [x] 全零 latents 测试通过
- [x] 随机 latents 测试通过
- [x] 消融实验（有无 latents）通过
- [ ] 真实 latents 数据测试（待进行）
- [ ] WebSocket 服务测试（待进行）
- [ ] 实际场景部署测试（待进行）

---

## 联系和支持

如有问题，请检查：
1. 模型 checkpoint 路径是否正确
2. conda 环境是否激活（`robot_learning`）
3. latents 的 shape 是否正确 `(N, 1152)`
4. GPU 内存是否足够

**项目路径**: `/kpfs-intern/frank/vla_server`
**模型路径**: `/kpfs-intern/frank/robot-learning-framework-aug-siglip-qfae/examples/checkpoints/pi05_qfae_twobot_blind_box_stage_b/`

---

*文档生成时间：2026-08-06*
*改造完成 ✅*
