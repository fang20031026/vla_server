[English](README.md) | [简体中文](README_CN.md)

# Robot Learning Framework

A unified training and inference framework for robot learning, supporting VA / VLA / RM / RL / AT model types, with training pipeline, dataset adapters, and WebSocket inference serving.

## ✨ Key Features

- **Multi-model Support**: VA (Vision-Action), VLA (Vision-Language-Action), RM (Reward Model), RL (Reinforcement Learning), AT (Action Tokenizer)
- **LeRobot Datasets**: Supports v16/v20 (vendored in `third_parts/lerobot`)
- **Training Acceleration**: DeepSpeed ZeRO, mixed precision, (optional) FlashAttention
- **Inference Serving**: WebSocket (sync/async server implementations)

## 🤖 Supported Models

| Type | Models |
|------|--------|
| **VA** | [`pi0_small`](src/models/va/pi0_small/README.md) |
| **VLA** | [`pi0`](src/models/vla/pi0/README.md), [`pi05`](src/models/vla/pi05/README.md), [`pi0fast`](src/models/vla/pi0fast/README.md), [`rdt2vq`](src/models/vla/rdt2vq/README.md), [`rdt2fm`](src/models/vla/rdt2fm/README.md), [`wall_x`](src/models/vla/wall_x/README.md), [`adapter`](src/models/vla/adapter/README.md), [`rynnecvla`](src/models/vla/rynnecvla/README.md) |
| **RM** | [`pi06value`](src/models/rm/pi06_value/README.md), [`qwen3value`](src/models/rm/qwen3_value/README.md), [`qwen3adv`](src/models/rm/qwen3_adv/README.md) |
| **RL** | [`pi05star`](src/models/rl/pi05star/README.md) |
| **AT** | [`rvqvae`](src/models/at/rvqvae/README.md), [`fast`](src/models/at/fast/README.md) |

## 🆕 What's New

- **RTC Support**: Real-Time Chunking for conditioning on previously executed actions (`pi0`, `pi05`, `pi05star`) 2026-01``
- **New Model**: `qwen3adv` 2026-01``
- **New Model**: `qwen3value` 2026-01``
- **New Model**: `rvqvae` 2025-12``
- **New Model**: `pi05star` 2025-12``

---

## 📦 Quick Installation (Recommended)

The repository provides a one-click installation script `install.sh` that:

1) Creates conda environment `robot_learning` (Python 3.11)
2) Editable installs `third_parts/lerobot` and this repository
3) Automatically performs Transformers replacement (required)
4) Writes default conda config to `scripts/common/conda.sh` (for `scripts/*` usage)
5) Outputs FlashAttention toolchain info (optional, for choosing/installing `flash-attn`)

```bash
bash install.sh
# or: bash install.sh -n my_env
conda activate robot_learning  # or: conda activate my_env
```

### Verify Installation

```bash
python -c "from src.models import ensure_model_registered; ensure_model_registered('pi0'); print('OK: models')"
python -c "from src.datasets import VlaDataset; print('OK: datasets')"
```

---

## 🔧 Transformers Replacement (Required)

This project depends on modified implementations in `third_parts/transformers_replace/`. `install.sh` performs this automatically; for manual execution:

```bash
python -c "import os, transformers; print(os.path.dirname(transformers.__file__))"
# Note the output as $TRANSFORMERS_DIR, then run:
cp -r third_parts/transformers_replace/* "$TRANSFORMERS_DIR/"
```

---

## ⚡ FlashAttention (Optional)

Before enabling `attn_implementation: flash_attention_2` in config, install `flash-attn`:

```bash
pip install flash-attn --no-build-isolation
```

If source compilation fails, check the "FlashAttention toolchain check" output from `install.sh` and choose a wheel matching your `Python/Torch/CUDA/CXX11 ABI`:
https://github.com/Dao-AILab/flash-attention/releases

---

## 🚀 Training

### Choose Config File

Example configs are in `configs/train_example/`.

### Recommended: Compute Normalization Stats First

```bash
bash scripts/tools/compute_norm_stats.sh -c configs/train_example/example_pi0.yaml
```

### Start Training

Single GPU:

```bash
bash scripts/train/train.sh -c configs/train_example/example_pi0.yaml
```

Multi-GPU (e.g., 8 GPUs):

```bash
bash scripts/train/train.sh -c configs/train_example/example_pi0.yaml -n 8
```

Resume from checkpoint:

```bash
bash scripts/train/train.sh -c configs/train_example/example_pi0.yaml -r latest
# or specify path:
bash scripts/train/train.sh -c configs/train_example/example_pi0.yaml -r /path/to/checkpoint
```

Pass extra arguments:

```bash
bash scripts/train/train.sh -c configs/train_example/example_pi0.yaml -- --max_steps 10000
```

Output is written to the directory specified by `output_dir` in config (e.g., `outputs/<task_name>/`).

---

## 🌐 Inference Serving (WebSocket)

Use `scripts/infer/infer.sh` to start inference server:

```bash
# Configure parameters (modify in script)
BASE_DIR=/path/to/checkpoints      # Checkpoint root directory
JOB_NAME=example_pi0               # Job name
MODEL_DIR=checkpoint-100           # Model directory
DATASET_NAME=astribot              # Dataset name
CFG_BETA=1.5                       # CFG coefficient
DENOISE_NUM_STEPS=10               # Denoising steps
PORT=8000                          # Server port
ATTN_IMPLEMENTATION=eager          # Attention implementation (eager/flash_attention_2)
TORCH_DTYPE=bfloat16               # Data type
SERVER_TYPE=sync                   # Server type (sync/async)
RTC_DELAY=0                        # RTC delay steps (0=disable RTC)

# Start server
bash scripts/infer/infer.sh
```

Client usage (example):

```python
from src.serving.websocket_policy import WebsocketClientPolicy

policy = WebsocketClientPolicy(host="localhost", port=8000)
actions = policy.infer(
    {
        "images": {"head": img1, "left_wrist": img2, "right_wrist": img3},
        "state": state_vector,
        "prompt": "pick up the cup",  # Required for VLA models
    }
)
```

---

## ⚙️ Configuration Reference

Typical config fields (may vary slightly by model):

```yaml
model_name_or_path: "pi0"
attn_implementation: "eager"  # or "flash_attention_2"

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

DeepSpeed configs are in `configs/deepspeed/`: `zero1.json` / `zero2.json` / `zero3.json`.

---

## 🛠️ Tools

- Normalization stats: `bash scripts/tools/compute_norm_stats.sh -c <config_path>`
- Compute advantage/value (pi06): `tools/pi06value/compute_advantages*.py`, `tools/pi06value/compute_values.py`
- Compute advantage/value (qwen3): `tools/qwen3value/visualize_value.py`, `tools/qwen3adv/compute_rewards.py`
- Visualization: `tools/pi06value/visualize_advantages.py`, `tools/pi06value/visualize_value.py`, `tools/qwen3adv/visualize_value.py`
- Action tokenization: `tools/action_token/write_action_token_to_lerobot.py`
- Dataset convert/split/merge: `tools/lerobot_dataset/convert_hdf5_to_lerobot*.py`, `tools/lerobot_dataset/split_lerobot_dataset.py`, `tools/lerobot_dataset/merge_lerobot_datasets.py`
- Low-res video generation (requires ffmpeg): `tools/lerobot_dataset/create_low_res_videos.py`

### `scripts/tools/*.sh` Convenience Scripts

`scripts/tools/*.sh` are wrappers for `tools/*.py` (activating conda env, setting parameters, using default paths). These scripts often contain machine-specific config (e.g., `CUDA_HOME`, proxy, data paths); use them as templates and modify as needed.

Default conda environment comes from `CONDA_ENV_DEFAULT` in `scripts/common/conda.sh` (auto-written by `install.sh`); override by exporting `CONDA_BASE/CONDA_ENV` before running.

- `scripts/tools/compute_norm_stats.sh`: Compute normalization stats (`-c <config_path>`)
- `scripts/tools/compute_values.sh`: Run value model on dataset (`-c <config_path> --checkpoint_dir <dir> [-b batch_size] [-w num_workers]`)
- `scripts/tools/compute_advantages.sh`: Compute N-step advantage with value model (`-c <config_path> --checkpoint_dir <dir> [-n n_step] [-b batch_size] [-w num_workers]`)
- `scripts/tools/compute_advantages_fast.sh`: Compute advantage from saved values (`-c <config_path> [-n n_step] [-k value_key] [-o output_dir]`)
- `scripts/tools/merge_advantages.sh`: Merge computed advantage stats (`-c <config_path> [-o output_dir]`)
- `scripts/tools/visualize_value.sh`: Visualize dataset values or model predictions (`-c <config_path> [--checkpoint_dir <dir>] [-o output_dir] [-n num_trajectories] [-f fps] [-e episode_indices]`)
- `scripts/tools/visualize_advantage.sh`: Export advantage visualization videos (`-c <config_path> [-o output_dir] [-n num_trajectories] [-f fps] [-e episode_indices]`)
- `scripts/tools/create_low_res_videos.sh`: Generate low-res video copies (`-c <config_path> [-H height] [-W width] [--workers N] [--ffmpeg_threads N]`; requires `ffmpeg`)
- `scripts/tools/merge_lerobot_datasets.sh`: Merge multiple LeRobot datasets (`-i <dir1,dir2,...> -o <dir> [--root_dir DIR] [--repo_id ID] [--chunk_size N] [--max_workers N]`)
- `scripts/tools/split_lerobot_dataset.sh`: Split LeRobot dataset by episode (`-i <dir> -o <dir> -s <ids> [--root_dir DIR] [--repo_id ID] ...`)
- `scripts/tools/convert_hdf5_to_lerobot.sh`: HDF5 to LeRobot conversion (`--raw_root <dir> --output_root <dir> --dataset <spec> ...`)
- `scripts/tools/convert_old_lerobot_to_v20.sh`: Old LeRobot (tar.gz) to v2.0 conversion (`--input_dir <dir> --output_dir <dir> [--dataset NAME ...]`)

---

## 📁 Project Structure

```
robot-learning-framework/
├── src/                      # Core library code
│   ├── models/               # Models (va/vla/rm/rl/at)
│   │   ├── va/              # Vision-Action (pi0_small)
│   │   ├── vla/             # Vision-Language-Action (pi0, pi05, pi0fast, rdt2vq, rdt2fm, wall_x, adapter, rynnecvla)
│   │   ├── rm/              # Reward/Value Models (pi06_value, qwen3_value, qwen3_adv)
│   │   ├── rl/              # Reinforcement Learning (pi05star)
│   │   └── at/              # Action Tokenizer (rvqvae)
│   ├── datasets/             # LeRobot dataset adapters
│   ├── trainer/              # Training logic (HF Trainer extension)
│   ├── serving/              # WebSocket inference serving
│   └── utils/                # Common utilities
├── configs/
│   ├── train_example/        # Example training configs
│   └── deepspeed/            # DeepSpeed JSON
├── scripts/                  # Executable scripts (mostly templates/machine-specific)
├── tools/                    # Standalone tool scripts
├── third_parts/
│   ├── lerobot/              # Vendored LeRobot
│   └── transformers_replace/ # Required: modified transformers implementation
├── install.sh                # One-click install (create conda env + patch transformers)
└── main.py                   # Training entry point (called via torchrun)
```

---

## 📖 Development Guide

### Adding a New Model

1. Create directory at `src/models/{va,vla,rm,rl}/<model_name>/`
2. Implement following convention:
   - `configuration_<model>.py`
   - `modeling_<model>.py`
   - `processor_<model>.py`
3. Register in `src/models/__init__.py` under `_MODEL_IMPORTS`
4. Add example config in `configs/train_example/` (or your own directory)

### Testing (Optional)

```bash
pip install -e ".[test]"
pytest -q
```

---

**Maintainer**: Xavier (xavier@astribot.com)
**Last Updated**: 2025-12-30
