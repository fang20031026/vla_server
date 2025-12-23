# Repository Guidelines

## Project Structure & Module Organization

- `src/`: core library code
  - `models/`: model implementations grouped by type (`va/`, `vla/`, `rm/`, `rl/`)
  - `datasets/`: LeRobot dataset wrappers and adapters
  - `trainer/`: training loop, config parsing, and custom HF Trainer logic
  - `serving/`: WebSocket/HTTP inference server and client utilities
- `configs/`: training YAMLs (`configs/train/`) and DeepSpeed JSON (`configs/deepspeed/`)
- `scripts/`: runnable entry scripts (`scripts/train/`, `scripts/infer/`, `scripts/tools/`)
- `tools/`: standalone utilities (norm stats, dataset conversion, advantage/value visualization)
- `third_parts/`: vendored dependencies (notably `lerobot/` and `transformers_replace/`)
- `main.py`: training entry point (invoked by `torchrun` in `scripts/train/train.sh`)

## Build, Test, and Development Commands

- Dev install (recommended): `bash setup.sh` (installs `third_parts/lerobot` and this repo in editable mode).
- Install only this repo: `pip install -e .` (assumes `lerobot` is already available).
- Required patch: copy `third_parts/transformers_replace/` into your environment’s `transformers/` package (see `README.md`).
- Train: `cd scripts/train && ./train.sh example_pi0` (uses `configs/train/example_pi0.yaml`; outputs to `outputs/example_pi0/`).
- Resume: `./train.sh example_pi0 --resume_from_checkpoint latest`
- Compute normalization stats: `python tools/compute_norm_stats.py --config_path configs/train/example_pi0.yaml`
- Serve a policy: `cd scripts/infer && bash infer.sh` (edit checkpoint path/port in the script first).

## Coding Style & Naming Conventions

- Python 3.11+, 4-space indentation, and type hints where practical.
- Model packages live in `src/models/{va,vla,rm,rl}/<model_name>/` and follow:
  `configuration_<model>.py`, `modeling_<model>.py`, `processor_<model>.py`.
- When adding a new model, register it in `src/models/__init__.py` and add a matching config in `configs/train/`.

## Testing Guidelines

- Tests use `pytest` (configured for `tests/` and `test_*.py`); run `pytest -q`.
- No coverage gate is enforced today; add focused tests for new behavior.
- Add regression tests for new dataset/model utilities when feasible.

## Commit & Pull Request Guidelines

- Existing history uses short, imperative subjects (e.g., `add ...`, `update ...`); keep commits similarly scoped.
- PRs should include: intent, how to run (config name + command), and any expected training/serving impact.
- Don’t commit large artifacts (checkpoints, datasets, `outputs/`, `wandb/`); keep paths configurable via scripts/configs.
