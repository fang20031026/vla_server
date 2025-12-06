# Robot Learning Framework

统一的机器人学习训练与推理框架，支持 VA、VLA、RM、RL 四种模型类型。

## 核心特性

- **多模型支持**：VA (纯视觉)、VLA (视觉+语言)、RM (奖励模型)、RL (强化学习)
- **LeRobot 数据集**：支持 v16/v20 格式
- **高效训练**：DeepSpeed ZeRO、混合精度、Flash Attention
- **推理服务**：WebSocket 异步服务，支持多客户端

### 已支持模型

| 类型 | 模型 |
|------|------|
| **VA** | pi0_small |
| **VLA** | pi0, pi05, rdt2fm, rdt2vq, wall_x, vla_adapter, rynnecvla |
| **RM** | pi06_value |

---

## 安装

### 1. 环境准备

```bash
# 创建环境
conda create -y -n robot_learning python=3.11
conda activate robot_learning

# 克隆代码
git clone https://gitlab.astribot.com/xavier/robot-learning-framework.git
cd robot-learning-framework
git checkout v0.3.0

# 安装依赖
pip install -e .

# Flash Attention (可选，加速训练)
pip install flash-attn --no-build-isolation
# 或从 whl 安装: https://github.com/Dao-AILab/flash-attention/releases
```

### 2. 替换 Transformers（必须）

```bash
# 找到 conda 环境路径
CONDA_ENV=$(conda info --base)/envs/robot_learning

# 复制修改后的模块
cp -r third_parts/transformers_replace/* $CONDA_ENV/lib/python3.11/site-packages/transformers/
```

### 3. 验证安装

```bash
python -c "from src.models import ensure_model_registered; print('✓ OK')"
python -c "from src.datasets import VlaDataset; print('✓ OK')"
```

---

## 目录结构

```
robot-learning-framework/
├── src/                    # 核心代码
│   ├── models/            # 模型（按 va/vla/rm/rl 分类）
│   ├── datasets/          # 数据集
│   ├── trainer/           # 训练器
│   ├── serving/           # 推理服务
│   └── utils/             # 工具
├── scripts/
│   ├── train/            # 训练脚本
│   └── infer/            # 推理脚本
├── configs/
│   ├── train/            # 训练配置
│   └── deepspeed/        # DeepSpeed 配置
├── tools/                 # 辅助工具
└── main.py               # 训练入口
```

---

## 使用指南

### 训练模型

#### 1. 准备配置

编辑 `scripts/train/train.sh`，设置环境变量：

```bash
export HF_HOME=/your/path/huggingface/cache
export CUDA_HOME=/usr/local/cuda
export WANDB_API_KEY=your_key           # 可选
export NPROC_PER_NODE=8                 # GPU 数量
```

#### 2. 配置数据集

编辑 `configs/train/example_*.yaml`：

```yaml
robot_datasets:
  - dataset_name: "my_task"
    lerobot_version: "v20"              # 或 v16
    repo_id_list:
      - "task_dir/episode_dir"
    dataset_root: "/path/to/data"
    train_ratios: [0.95]
    delta_timestamps:
      action: [1, 32]
    local_files_only: true
```

#### 3. 计算归一化（推荐）

```bash
python tools/compute_norm_stats.py --config_path configs/train/example_pi0.yaml
```

#### 4. 开始训练

```bash
cd scripts/train
./train.sh example_pi0

# 从检查点恢复
./train.sh example_pi0 --resume_from_checkpoint latest
```

训练输出保存在 `outputs/<config_name>/`

### 推理服务

#### 启动服务

编辑 `scripts/infer/infer.sh`：

```bash
BASE_DIR=/path/to/outputs
JOB_NAME=example_pi0
MODEL_DIR=checkpoint-10000
```

启动：

```bash
cd scripts/infer
bash infer.sh
```

#### 客户端调用

```python
from src.serving.websocket_policy import WebsocketClientPolicy

policy = WebsocketClientPolicy(host="localhost", port=8000)

obs = {
    "images": {"head": img1, "left_wrist": img2, "right_wrist": img3},
    "state": state_vector,
    "prompt": "pick up the cup"  # VLA 模型需要
}

actions = policy.infer(obs)
```

---

## 配置说明

### 核心配置项

```yaml
# 模型
model_name_or_path: "pi0"              # 模型名或检查点路径
attn_implementation: "eager"           # "eager" 或 "flash_attention_2"

model_kwargs:
  max_action_dim: 32
  chunk_size: 32
  denoise_num_steps: 10

# 处理器
processor_kwargs:
  key_mapping:                         # 数据键映射
    images:
      head: "images_dict.head.rgb"
    state: "cartesian_so3_dict.cartesian_pose_state"
    actions: "cartesian_so3_dict.cartesian_pose_command"

  image_resolution:                    # 图像尺寸
    head: [224, 224]

  normalization_mode: "mean_std"       # 归一化方式
  action_mode: "delta_so3"             # 动作模式

# 训练
per_device_train_batch_size: 4
learning_rate: 1e-4
max_steps: 100000
bf16: true                             # 混合精度
deepspeed: "configs/deepspeed/zero2.json"
gradient_checkpointing: true

save_steps: 1000
eval_steps: 1000
logging_steps: 10
```

### DeepSpeed 选择

| 配置 | 内存 | 速度 | 适用场景 |
|------|------|------|---------|
| zero1.json | 低 | 快 | < 2B 参数 |
| zero2.json | 中 | 中 | 2-7B 参数 |
| zero3.json | 高 | 慢 | > 7B 或内存不足 |

---

## 开发指南

### 添加新模型

1. **选择类型**：在 `src/models/{va,vla,rm,rl}/` 下创建目录

2. **实现文件**：
   - `configuration_<model>.py` - 配置类
   - `modeling_<model>.py` - 模型类
   - `processor_<model>.py` - 处理器（加 `@register_processor` 装饰器）
   - `__init__.py` - 注册到 AutoClasses

3. **注册模型**：编辑 `src/models/__init__.py`
   ```python
   _MODEL_IMPORTS = {
       "my_model": "src.models.vla.my_model",
   }
   ```

4. **创建配置**：在 `configs/train/` 添加 `example_my_model.yaml`

### 模型类型选择

- **VA**：纯视觉策略，无需语言输入
- **VLA**：多模态策略，需要语言指令
- **RM**：价值/奖励评估
- **RL**：策略优化（预留）

---

## 常见问题

### 训练相关

**Q: CUDA out of memory?**
- 减小 batch_size
- 启用 `gradient_checkpointing: true`
- 使用 zero3 配置
- 降低图像分辨率

**Q: 训练太慢?**
- 启用 Flash Attention: `attn_implementation: "flash_attention_2"`
- 使用 DeepSpeed: `deepspeed: "configs/deepspeed/zero2.json"`
- 启用 BF16: `bf16: true`

**Q: 如何使用预训练权重?**
```yaml
model_name_or_path: "/path/to/checkpoint"
```

### 推理相关

**Q: 服务无法启动?**
- 检查检查点路径是否正确
- 查看端口是否被占用: `lsof -i :8000`
- 检查 CUDA 是否可用

**Q: 推理结果异常?**
- 确认已计算归一化统计
- 检查输入数据格式和尺寸
- 验证 processor 配置与训练时一致

---

## 工具集

### 计算归一化

```bash
python tools/compute_norm_stats.py --config_path configs/train/example_pi0.yaml
```

### 可视化价值预测

```bash
python tools/visualize_value_predictions.py \
    --checkpoint /path/to/checkpoint \
    --config configs/train/example_value.yaml
```

---

## 示例配置

框架提供以下示例配置（`configs/train/`）：

- `example_pi0.yaml` - PI0 (VLA) 模型
- `example_pi05.yaml` - PI05 (VLA) 模型
- `example_pi0small.yaml` - PI0-Small (VA) 模型
- `example_rdt2vq.yaml` - RDT2-VQ (VLA) 模型
- `example_rdt2fm.yaml` - RDT2-FM (VLA) 模型
- `example_wallxfast.yaml` - Wall-X (VLA) 模型
- `example_adapter.yaml` - VLA-Adapter 模型

根据需要复制并修改配置。

---

## 注意事项

1. **必须替换 Transformers**：框架依赖修改版的 Transformers，安装后必须执行替换步骤
2. **归一化统计**：首次训练前建议计算归一化统计，提升训练稳定性
3. **检查点兼容性**：不同版本的检查点可能不兼容，升级框架后建议重新训练

---

## 更新日志

### v0.3.0 (2024-11-29)
- 重构：从 `vla/` 迁移到 `src/` 结构
- 新增：按类型组织模型（VA/VLA/RM/RL）
- 移除：dual_system 模型
- 更新：包名改为 robot-learning-framework

---

**维护者**：Xavier (xavier@astribot.com)

**文档更新**：2024-11-29
