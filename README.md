[English](README_EN.md) | [简体中文](README.md)

# Robot Learning Framework

统一的机器人学习训练与推理框架，支持 VA / VLA / RM / RL / AT 五种模型类型，提供训练入口、数据集适配、以及 WebSocket 推理服务。

## ✨ 核心特性

- **多模型支持**：VA（视觉-动作）、VLA（视觉-语言-动作）、RM（奖励/价值模型）、RL（强化学习）、AT（动作令牌化器）
- **LeRobot 数据集**：支持 v16/v20（仓库内 vendored：`third_parts/lerobot`）
- **训练加速**：DeepSpeed ZeRO、混合精度、（可选）FlashAttention
- **推理服务**：WebSocket（sync/async 两种服务端实现）

## 🤖 已支持模型

| 类型 | 模型 |
|------|------|
| **VA** | [`pi0_small`](src/models/va/pi0_small/README.md) |
| **VLA** | [`pi0`](src/models/vla/pi0/README.md), [`pi05`](src/models/vla/pi05/README.md), [`pi0fast`](src/models/vla/pi0fast/README.md), [`rdt2vq`](src/models/vla/rdt2vq/README.md), [`rdt2fm`](src/models/vla/rdt2fm/README.md), [`wall_x`](src/models/vla/wall_x/README.md), [`adapter`](src/models/vla/adapter/README.md), [`rynnecvla`](src/models/vla/rynnecvla/README.md) |
| **RM** | [`pi06value`](src/models/rm/pi06_value/README.md), [`qwen3value`](src/models/rm/qwen3_value/README.md), [`qwen3adv`](src/models/rm/qwen3_adv/README.md) |
| **RL** | [`pi05star`](src/models/rl/pi05star/README.md) |
| **AT** | [`rvqvae`](src/models/at/rvqvae/README.md), [`fast`](src/models/at/fast/README.md) |

## 🆕 最新特性

- **RTC 支持**：实时分块，支持基于已执行动作的条件生成（`pi0`, `pi05`, `pi05star`）2026-01
- **新增模型**：`qwen3adv` 2026-01
- **新增模型**：`qwen3value` 2026-01
- **新增模型**：`rvqvae` 2025-12
- **新增模型**：`pi05star` 2025-12

---

## 📦 快速安装（推荐）

仓库提供一键安装脚本 `install.sh`，会：

1) 创建 conda 环境 `robot_learning`（Python 3.11）
2) editable 安装 `third_parts/lerobot` 与本仓库
3) 自动执行 Transformers 替换（必须）
4) 写入 `scripts/common/conda.sh` 默认 conda 配置（供 `scripts/*` 直接使用）
5) 输出 FlashAttention 相关工具链信息（可选，用于选择/安装 `flash-attn`）

```bash
bash install.sh
# or: bash install.sh -n my_env
conda activate robot_learning  # or: conda activate my_env
```

### 验证安装

```bash
python -c "from src.models import ensure_model_registered; ensure_model_registered('pi0'); print('OK: models')"
python -c "from src.datasets import VlaDataset; print('OK: datasets')"
```

---

## 🔧 Transformers 替换（必须）

本项目依赖 `third_parts/transformers_replace/` 中的修改版实现。`install.sh` 会自动完成替换；如需手动执行：

```bash
python -c "import os, transformers; print(os.path.dirname(transformers.__file__))"
# 将输出目录记为 $TRANSFORMERS_DIR，然后执行：
cp -r third_parts/transformers_replace/* "$TRANSFORMERS_DIR/"
```

---

## ⚡ FlashAttention（可选）

在配置中开启 `attn_implementation: flash_attention_2` 前，请先安装 `flash-attn`：

```bash
pip install flash-attn --no-build-isolation
```

如果源码编译失败，请根据 `install.sh` 的 "FlashAttention toolchain check" 输出，选择与 `Python/Torch/CUDA/CXX11 ABI` 匹配的 wheel：
https://github.com/Dao-AILab/flash-attention/releases

目前测试发现，`flash-attn` 2.7.4.post1可用：
```bash
wget https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
pip install flash_attn-2.7.4.post1+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
```
---

## 🚀 训练

### 选择配置文件

示例配置位于 `configs/train_example/`。

### 推荐：先计算归一化统计

```bash
bash scripts/tools/compute_norm_stats.sh -c configs/train_example/example_pi0.yaml
```

### 启动训练

单机单卡：

```bash
bash scripts/train/train.sh -c configs/train_example/example_pi0.yaml
```

单机多卡（示例 8 卡）：

```bash
bash scripts/train/train.sh -c configs/train_example/example_pi0.yaml -n 8
```

从检查点恢复：

```bash
bash scripts/train/train.sh -c configs/train_example/example_pi0.yaml -r latest
# 或指定路径：
bash scripts/train/train.sh -c configs/train_example/example_pi0.yaml -r /path/to/checkpoint
```

传递额外参数：

```bash
bash scripts/train/train.sh -c configs/train_example/example_pi0.yaml -- --max_steps 10000
```

输出默认写入配置文件中 `output_dir` 指定的目录（例如 `outputs/<task_name>/`）。

---

## 🌐 推理服务（WebSocket）

使用 `scripts/infer/infer.sh` 启动推理服务：

```bash
# 配置参数（在脚本中修改）
BASE_DIR=/path/to/checkpoints      # 检查点根目录
JOB_NAME=example_pi0               # 任务名称
MODEL_DIR=checkpoint-100           # 模型目录
DATASET_NAME=astribot              # 数据集名称
CFG_BETA=1.5                       # CFG 系数
DENOISE_NUM_STEPS=10               # 去噪步数
PORT=8000                          # 服务端口
ATTN_IMPLEMENTATION=eager          # 注意力实现 (eager/flash_attention_2)
TORCH_DTYPE=bfloat16               # 数据类型
SERVER_TYPE=sync                   # 服务类型 (sync/async)
RTC_DELAY=0                        # RTC 延迟步数 (0=禁用RTC)

# 启动服务
bash scripts/infer/infer.sh
```

客户端调用（示例）：

```python
from src.serving.websocket_policy import WebsocketClientPolicy

policy = WebsocketClientPolicy(host="localhost", port=8000)
actions = policy.infer(
    {
        "images": {"head": img1, "left_wrist": img2, "right_wrist": img3},
        "state": state_vector,
        "prompt": "pick up the cup",  # VLA 模型需要
    }
)
```

---

## ⚙️ 配置说明（摘要）

典型配置项（字段可能随具体模型略有差异）：

```yaml
model_name_or_path: "pi0"
attn_implementation: "eager"  # 或 "flash_attention_2"

processor_kwargs:
  key_mapping:
    images:
      head: "images_dict.head.rgb"
    state: "cartesian_so3_dict.cartesian_pose_state"
    actions: "cartesian_so3_dict.cartesian_pose_command"
  image_resolution:
    head: [224, 224]

per_device_train_batch_size: 4
learning_rate: 1e-4
bf16: true
deepspeed: "configs/deepspeed/zero2.json"
gradient_checkpointing: true
```

DeepSpeed 配置位于 `configs/deepspeed/`：`zero1.json` / `zero2.json` / `zero3.json`。

---

## 🛠️ 工具集

- 归一化统计：`bash scripts/tools/compute_norm_stats.sh -c <config_path>`
- 计算 advantage/value（pi06）：`tools/pi06value/compute_advantages*.py`、`tools/pi06value/compute_values.py`
- 计算 advantage/value（qwen3）：`tools/qwen3value/visualize_value.py`、`tools/qwen3adv/compute_rewards.py`
- 可视化：`tools/pi06value/visualize_advantages.py`、`tools/pi06value/visualize_value.py`、`tools/qwen3adv/visualize_value.py`
- 动作令牌化：`tools/action_token/write_action_token_to_lerobot.py`
- 数据集转换/拆分/合并：`tools/lerobot_dataset/convert_hdf5_to_lerobot*.py`、`tools/lerobot_dataset/split_lerobot_dataset.py`、`tools/lerobot_dataset/merge_lerobot_datasets.py`
- 低分辨率视频生成（依赖系统 ffmpeg）：`tools/lerobot_dataset/create_low_res_videos.py`

### `scripts/tools/*.sh` 便捷脚本

`scripts/tools/` 下的 `*.sh` 主要是对 `tools/*.py` 的封装（激活 conda 环境、拼好参数、固定一些默认路径）。这些脚本通常包含机器相关配置（如 `CUDA_HOME`、代理、数据路径），建议当作模板按需修改后使用。
默认 conda 环境来自 `scripts/common/conda.sh` 的 `CONDA_ENV_DEFAULT`（运行 `install.sh` 会自动覆盖写入）；也可通过在运行前导出 `CONDA_BASE/CONDA_ENV` 覆盖。

- `scripts/tools/compute_norm_stats.sh`：按训练配置计算归一化统计（`-c <config_path>`）
- `scripts/tools/compute_values.sh`：用 value 模型跑数据集并写回逐帧 `value`（`-c <config_path> --checkpoint_dir <dir> [-b batch_size] [-w num_workers]`）
- `scripts/tools/compute_advantages.sh`：用 value 模型推理计算 N-step advantage（`-c <config_path> --checkpoint_dir <dir> [-n n_step] [-b batch_size] [-w num_workers]`）
- `scripts/tools/compute_advantages_fast.sh`：基于数据集中已保存的 `value` 直接计算 advantage（`-c <config_path> [-n n_step] [-k value_key] [-o output_dir]`）
- `scripts/tools/merge_advantages.sh`：汇总已计算的 advantage 统计信息（`-c <config_path> [-o output_dir]`）
- `scripts/tools/visualize_value.sh`：可视化数据集中的 `value` / 或加载模型预测（`-c <config_path> [--checkpoint_dir <dir>] [-o output_dir] [-n num_trajectories] [-f fps] [-e episode_indices]`）
- `scripts/tools/visualize_advantage.sh`：把 advantage 可视化导出视频（`-c <config_path> [-o output_dir] [-n num_trajectories] [-f fps] [-e episode_indices]`）
- `scripts/tools/create_low_res_videos.sh`：生成低分辨率视频副本以加速加载（`-c <config_path> [-H height] [-W width] [--workers N] [--ffmpeg_threads N]`；依赖 `ffmpeg`）
- `scripts/tools/merge_lerobot_datasets.sh`：合并多个 LeRobot 数据集（`-i <dir1,dir2,...> -o <dir> [--root_dir DIR] [--repo_id ID] [--chunk_size N] [--max_workers N]`）
- `scripts/tools/split_lerobot_dataset.sh`：按 episode 边界拆分 LeRobot 数据集（`-i <dir> -o <dir> -s <ids> [--root_dir DIR] [--repo_id ID] ...`）
- `scripts/tools/convert_hdf5_to_lerobot.sh`：HDF5 → LeRobot 转换（`--raw_root <dir> --output_root <dir> --dataset <spec> ...`）
- `scripts/tools/convert_old_lerobot_to_v20.sh`：旧版 LeRobot（tar.gz）→ v2.0 转换（`--input_dir <dir> --output_dir <dir> [--dataset NAME ...]`）

---

## 📁 项目结构

```
robot-learning-framework/
├── src/                      # 核心库代码
│   ├── models/               # 模型（va/vla/rm/rl/at）
│   │   ├── va/              # 视觉-动作（pi0_small）
│   │   ├── vla/             # 视觉-语言-动作（pi0, pi05, pi0fast, rdt2vq, rdt2fm, wall_x, adapter, rynnecvla）
│   │   ├── rm/              # 奖励/价值模型（pi06_value, qwen3_value, qwen3_adv）
│   │   ├── rl/              # 强化学习（pi05star）
│   │   └── at/              # 动作令牌化器（rvqvae）
│   ├── datasets/             # LeRobot 数据集适配
│   ├── trainer/              # 训练逻辑（HF Trainer 扩展）
│   ├── serving/              # WebSocket 推理服务
│   └── utils/                # 通用工具
├── configs/
│   ├── train_example/        # 示例训练配置
│   └── deepspeed/            # DeepSpeed JSON
├── scripts/                  # 可执行脚本（多为模板/机器相关）
├── tools/                    # 独立工具脚本
├── third_parts/
│   ├── lerobot/              # vendored LeRobot
│   └── transformers_replace/ # 必须：替换 transformers 的修改实现
├── install.sh                # 一键安装（创建 conda env + patch transformers）
└── main.py                   # 训练入口（torchrun 调用）
```

---

## 📖 开发指南

### 添加新模型

1. 在 `src/models/{va,vla,rm,rl}/<model_name>/` 创建目录
2. 按约定实现：
   - `configuration_<model>.py`
   - `modeling_<model>.py`
   - `processor_<model>.py`
3. 在 `src/models/__init__.py` 注册 `_MODEL_IMPORTS`
4. 在 `configs/train_example/` 添加对应示例配置（或放入你自己的目录）

### 测试（可选）

```bash
pip install -e ".[test]"
pytest -q
```

---

**维护者**：Xavier (xavier@astribot.com)
**文档更新**：2025-12-30
