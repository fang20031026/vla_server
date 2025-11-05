# VLA-Framework

多模态 VLA 训练与推理框架（Vision-Language-Action）。本仓库提供：
- 统一的数据加载与变换管线（基于 LeRobot 数据）
- 多模型族支持（如 `pi0small`、`pi0`、`pi05`、`rdt2fm`、`rdt2vq`、`vla_adapter` 等）
- 基于 HuggingFace Transformers 的训练流程与评估扩展
- WebSocket/HTTP 推理服务与客户端工具

## 🛠️ 环境与安装

### 依赖
详见 `pyproject.toml`，关键依赖包括：
- torch>=2.4.1
- transformers==4.53.2
- accelerate==1.10.1
- deepspeed==0.18.0
- timm==1.0.20
- fastapi==0.116.1, websockets>=15.0.1
- decord, ffmpeg-python, scipy, sentencepiece, pyyaml 等

### 安装步骤
```bash
# Conda env Python 3.11+
conda create -y -n vla_framework python==3.11
conda activate vla_framework

# install vla-framework
cd vla-framework
pip install -e .

# flash_attention_2
pip install flash-attn --no-build-isolation

# 从whl安装可以节省编译时间，选择合适的whl下载
https://github.com/Dao-AILab/flash-attention/releases
pip install xxx.whl
```

## 📂 目录结构
```text
vla/
  datasets/           # 数据集与变换（LeRobot/Astribot）
  models/             # 模型族（pi0, pi05, rdt2fm, rdt2vq, dual_system, ...）
  trainer/            # 训练脚手架（VlaTrainer、train entry）
  utils/              # 工具库
serving/              # 推理服务与客户端（WebSocket/HTTP、Policy 封装）
scripts/
  train/              # 训练脚本（train_torchrun.sh, train_accelerate.sh等）
  infer/              # 推理与服务脚本（infer.sh, dummy_inference.py）
configs/
  train/              # 训练配置示例（example_*.yaml）
  runtime/            # 运行时配置（deepspeed/accelerate 等）
```

## ⚡ 快速开始

### 1) 训练
`main.py` 是训练入口，内部调用 `vla.trainer.train.train`。

```bash
# 单机示例（请根据实际环境调整train_torchrun.sh or train_accelerate.sh CUDA/conda 等环境变量）
# 使用torchrun启动
train_torchrun.sh -> export NPROC_PER_NODE=8 表示单节点使用8卡

cd scripts/train
bash train_torchrun.sh example_pi0

# 使用accelerate启动
configs/runtime/node_config.yaml -> num_processes: 8 表示单节点使用8卡
cd scripts/train
bash train_accelerate.sh example_pi0
```

配置文件中会通过以下逻辑自动设置输出与日志目录：
- `output_dir`: 默认写入 `outputs/<task_name>`
- `assets_base_dir`: 默认写入 `assets/<task_name>`
- `run_name`: 默认为配置文件名（不带扩展名）

可选：断点续训
```bash
bash train_torchrun.sh example_pi0 --resume_from_checkpoint latest # or checkpoint_path
```

示例配置：
- `configs/train/example_pi0.yaml`：使用 `pi0` 模型、SO3 动作、`flash_attention_2`
- `configs/train/example_pi05.yaml`：使用 `pi05` 模型、SO3 动作、`flash_attention_2`
- `configs/train/example_pi0small.yaml`：使用 `pi0small` 模型、SO3 动作
- `configs/train/example_rqtvq.yaml`：RDT2-VQ 模型，提供 `normalizer_path`
- `configs/train/example_rqtfm.yaml`：RDT2-FM 模型
- `configs/train/example_ds.yaml`：dual_system 双分支模型

关键训练超参位置：
- `model_name_or_path`：模型标识或已训练权重路径
- `robot_datasets[*]`：数据集列表、重打包映射、数据根目录、采样与动作配置
- `deepspeed`/`bf16`/`per_device_train_batch_size`/`max_steps` 等训练策略

### 2) 启动推理服务（WebSocket）
使用已训练权重目录启动服务：
```bash
# 参考脚本 scripts/infer/infer.sh
cd scripts/infer
bash infer.sh
```
- 服务会读取 `<checkpoint>/extra_args/config.json`，并据此构造数据变换与 processor。
- 启动后会输出本机 host/ip，并监听指定端口。

### 3) 客户端推理（示例）
`dummy_inference.py` 提供端到端示例：
```bash
python scripts/infer/dummy_inference.py
```
核心流程：
- 通过 `serving.websocket_policy.WebsocketClientPolicy` 连接服务
- 构造观测（图像/状态/提示词等）并发送到服务端
- 接收返回的 `actions` 并计算误差指标（示例中为 MAE）

## 🧾 配置说明
以 `configs/train/example_pi0.yaml` 为例，常见字段：
- `model_name_or_path`：例如 `pi0` 表示从配置创建模型；若为目录则从权重加载
- `model_kwargs.chunk_size`：时间块长度；`max_action_dim`：动作维度上限
- `robot_datasets[*].repack_transforms`：将多源数据键重映射到统一输入格式
- `robot_datasets[*].action_type` 与 `delta_action_mask`：动作空间定义
- `assets_base_dir` 与 `skip_norm`：是否使用归一化与资产目录
- 训练策略：`deepspeed`、`bf16`、`gradient_checkpointing`、`per_device_train_batch_size`、`max_steps`、`save_steps` 等

更多示例见：
- `configs/train/example_rqtvq.yaml`
- `configs/train/example_rqtfm.yaml`
- `configs/train/example_ds.yaml`

## 🔧 开发与扩展
- 新模型接入：在 `vla/models/<your_model>/` 下实现配置、模型与处理器，并在 `vla.trainer.processor_factory.get_processor` 中注册
- 新数据集接入：实现 `VlaDataset` 所需的数据工厂/变换，或参考 `vla/datasets/lerobot_dataset`
- 自定义评估：继承 `VlaTrainer` 或覆盖 `evaluation_loop`
