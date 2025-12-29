# Robot Learning Framework

统一的机器人学习训练与推理框架，支持 VA / VLA / RM / RL 四种模型类型，提供训练入口、数据集适配、以及 WebSocket 推理服务。

## 核心特性

- **多模型支持**：VA（纯视觉）、VLA（视觉+语言）、RM（价值/奖励）、RL（预留）
- **LeRobot 数据集**：支持 v16/v20（仓库内 vendored：`third_parts/lerobot`）
- **训练加速**：DeepSpeed ZeRO、混合精度、（可选）FlashAttention
- **推理服务**：WebSocket（sync/async 两种服务端实现）

## 已支持模型

| 类型 | 模型 |
|------|------|
| **VA** | `pi0_small` |
| **VLA** | `pi0`, `pi05`, `rdt2fm`, `rdt2vq`, `wall_x`, `vla_adapter`, `rynnecvla` |
| **RM** | `pi06value` |

---

## 快速安装（推荐）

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
python -c "from src.models import ensure_model_registered; ensure_model_registered('pi0'); print('✓ models OK')"
python -c "from src.datasets import VlaDataset; print('✓ datasets OK')"
```

---

## Transformers 替换（必须）

本项目依赖 `third_parts/transformers_replace/` 中的修改版实现。`install.sh` 会自动完成替换；如需手动执行：

```bash
python -c "import os, transformers; print(os.path.dirname(transformers.__file__))"
# 将输出目录记为 $TRANSFORMERS_DIR，然后执行：
cp -r third_parts/transformers_replace/* "$TRANSFORMERS_DIR/"
```

---

## FlashAttention（可选）

在配置中开启 `attn_implementation: flash_attention_2` 前，请先安装 `flash-attn`：

```bash
pip install flash-attn --no-build-isolation
```

如果源码编译失败，请根据 `install.sh` 的 “FlashAttention toolchain check” 输出，选择与 `Python/Torch/CUDA/CXX11 ABI` 匹配的 wheel：  
https://github.com/Dao-AILab/flash-attention/releases

---

## 训练

### 选择配置文件

示例配置位于 `configs/train_example/`；更细分/实验性配置位于 `configs/train_ksy/`（也可自建配置目录）。

### 推荐：先计算归一化统计

```bash
python tools/compute_norm_stats.py --config_path configs/train_example/example_pi0.yaml
```

### 启动训练

单机单卡：

```bash
torchrun --nproc_per_node=1 main.py --config_path configs/train_example/example_pi0.yaml
```

单机多卡（示例 8 卡）：

```bash
torchrun --nproc_per_node=8 main.py --config_path configs/train_example/example_pi0.yaml
```

从检查点恢复：

```bash
torchrun --nproc_per_node=8 main.py --config_path configs/train_example/example_pi0.yaml --resume_from_checkpoint latest
```

输出默认写入 `outputs/<task_name>/`（`task_name` 为配置文件名 stem，例如 `example_pi0`）。

---

## 推理服务（WebSocket）

启动服务（示例）：

```bash
python src/serving/serve_policy.py \
  --checkpoint /path/to/outputs/example_pi0/checkpoint-10000 \
  --port 8000 \
  --attn_implementation flash_attention_2 \
  --torch_dtype bfloat16 \
  --server_type async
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

> `scripts/infer/infer.sh` 含机器相关路径/环境变量，建议作为模板参考，优先使用上面的通用命令。

---

## 配置说明（摘要）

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

## 工具集

- 归一化统计：`python tools/compute_norm_stats.py --config_path <yaml>`
- 计算 advantage/value：`tools/compute_advantages*.py`、`tools/compute_values.py`
- 可视化：`tools/visualize_advantages.py`、`tools/visualize_value_predictions.py`
- 数据集转换/拆分/合并：`tools/convert_hdf5_to_lerobot*.py`、`tools/split_lerobot_dataset.py`、`tools/merge_lerobot_datasets.py`
- 低分辨率视频生成（依赖系统 ffmpeg）：`tools/create_low_res_videos.py`

### `scripts/tools/*.sh` 便捷脚本

`scripts/tools/` 下的 `*.sh` 主要是对 `tools/*.py` 的封装（激活 conda 环境、拼好参数、固定一些默认路径）。这些脚本通常包含机器相关配置（如 `CUDA_HOME`、代理、数据路径），建议当作模板按需修改后使用。
默认 conda 环境来自 `scripts/common/conda.sh` 的 `CONDA_ENV_DEFAULT`（运行 `install.sh` 会自动覆盖写入）；也可通过在运行前导出 `CONDA_BASE/CONDA_ENV` 覆盖。

- `scripts/tools/compute_norm_stats.sh`：按训练配置计算归一化统计（`bash scripts/tools/compute_norm_stats.sh <config_name>`，默认读取 `configs/train_example/<config_name>.yaml`）
- `scripts/tools/compute_values.sh`：用 value 模型跑数据集并写回逐帧 `value`（`bash scripts/tools/compute_values.sh <config_name> [checkpoint_dir] [batch_size] [num_workers]`，默认读取 `configs/train_ksy/`）
- `scripts/tools/compute_advantages.sh`：用 value 模型推理计算 N-step advantage（`bash scripts/tools/compute_advantages.sh <config_name> [checkpoint_dir] [batch_size] [num_workers]`，默认读取 `configs/train_ksy/`）
- `scripts/tools/compute_advantages_fast.sh`：基于数据集中已保存的 `value` 直接计算 advantage（`bash scripts/tools/compute_advantages_fast.sh <config_name> [n_step] [value_key] [output_dir]`）
- `scripts/tools/merge_advantages.sh`：汇总已计算的 advantage 统计信息（`bash scripts/tools/merge_advantages.sh <config_name> [output_dir]`）
- `scripts/tools/visualize_value.sh`：把数据集中的 `value` 可视化导出视频（`bash scripts/tools/visualize_value.sh <config_name> [output_dir] [num_trajectories] [fps]`）
- `scripts/tools/visualize_advantage.sh`：把 advantage 可视化导出视频（`bash scripts/tools/visualize_advantage.sh <config_name> [output_dir] [num_trajectories] [episode_indices...]`）
- `scripts/tools/create_low_res_videos.sh`：生成低分辨率视频副本以加速加载（`bash scripts/tools/create_low_res_videos.sh <config_name> [height] [width] [workers] [ffmpeg_threads]`；若缺少 `ffmpeg` 会尝试用 `apt` 安装，可能需要 `sudo/root`）
- `scripts/tools/merge_lerobot_datasets.sh`：合并多个 LeRobot 数据集（需在脚本内配置 `ROOT_DIR/INPUT_DIRS/OUTPUT_DIR/...`）
- `scripts/tools/split_lerobot_dataset.sh`：按 episode 边界拆分 LeRobot 数据集（需在脚本内配置 `INPUT_DIR/OUTPUT_ROOT_DIR/SPLIT_EPISODE_IDS/...`）
- `scripts/tools/convert_hdf5_to_lerobot.sh`：批量 HDF5 → LeRobot 转换（需在脚本内配置数据路径与 `DATASETS` 列表，支持并行）
- `scripts/tools/convert_old_lerobot_to_v20.sh`：旧版 LeRobot（tar.gz）→ v2.0 转换（支持自动解压/清理，需在脚本内配置路径与数据集列表）

---

## 项目结构

```
robot-learning-framework/
├── src/                      # 核心库代码
│   ├── models/               # 模型（va/vla/rm/rl）
│   ├── datasets/             # LeRobot 数据集适配
│   ├── trainer/              # 训练逻辑（HF Trainer 扩展）
│   ├── serving/              # WebSocket 推理服务
│   └── utils/                # 通用工具
├── configs/
│   ├── train_example/        # 示例训练配置
│   ├── train_ksy/            # 实验/项目配置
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

## 开发指南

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
**文档更新**：2025-12-28
