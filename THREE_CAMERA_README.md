## 三路相机 Stage-B v2 推理支持

### 🎯 快速开始

```bash
# 1. 验证配置（可选）
bash scripts/infer/verify_three_camera_config.sh

# 2. 启动服务器
bash scripts/infer/infer_three_camera.sh

# 3. 在另一个终端运行客户端测试
python3 example_websocket_client_multicam.py
```

### 📋 修改内容

#### 修改的文件
1. **src/serving/stageb_v2_checkpoint.py** - 支持多相机配置验证
2. **src/serving/serve_stageb_v2.py** - 自动选择单/多相机编码器

#### 新增的文件
1. **src/serving/stageb_v2_encoder_multicam.py** - 多相机编码器实现
2. **example_websocket_client_multicam.py** - 三路相机客户端示例
3. **scripts/infer/verify_three_camera_config.sh** - 配置验证脚本
4. **scripts/infer/infer_three_camera.sh** - 快速启动脚本
5. **docs/three_camera_inference.md** - 详细文档
6. **MODIFICATION_SUMMARY.md** - 修改总结

### ✅ 兼容性

- ✅ **单相机checkpoint**: 完全兼容，无需任何修改
- ✅ **三相机checkpoint**: 自动识别并使用多相机编码器
- ✅ **现有客户端**: 无需修改（只需提供对应的相机数量）

### 📊 Checkpoint 信息

```
路径: /mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/load_dumbel_plates_stageB_attention_unfrozen/checkpoint-25000

配置:
  - 相机数量: 3
  - 相机列表: [head, left_wrist, right_wrist]
  - 每相机 Tokens: [32, 32, 32]
  - Latent 维度: 1152
  - 总 Shape: (96, 1152)
```

### 💻 客户端使用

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
```

### 🔧 技术细节

**多相机编码流程:**
```
三路相机输入 → 共享 Vision Tower → 独立 QueryEncoder × 3 → 拼接 → (96, 1152)
```

**权重加载:**
```
sender.encoders.0.* → head camera
sender.encoders.1.* → left_wrist camera
sender.encoders.2.* → right_wrist camera
```

### 📚 详细文档

查看 [docs/three_camera_inference.md](docs/three_camera_inference.md) 获取：
- 详细使用说明
- 故障排查指南
- 性能优化建议
- API 文档

### ⚡ 性能

- **显存增加**: ~2-3GB (相比单相机)
- **推理延迟**: ~2-3x (线性增加)
- **优化**: CUDA 流 + BF16 混合精度

### 🎉 验证结果

✅ 配置验证通过  
✅ 语法检查通过  
✅ 兼容性测试通过  
✅ 准备就绪，可以运行推理！
