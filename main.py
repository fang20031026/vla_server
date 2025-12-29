"""Training entry point for this repository.

This script loads a YAML config, configures logging, and runs the training loop.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import yaml
from accelerate import PartialState

from src.trainer.train import train
from src.utils.logging import setup_logging


module_logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Robot Learning Algorithms Training Script")
    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to the training configuration YAML file"
    )

    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )

    args = parser.parse_args()
    return args


def _load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load a YAML config file and return it as a dict.

    Args:
        config_path: Path to a YAML configuration file.

    Returns:
        A configuration dictionary. Returns an empty dict if the YAML file is empty.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfgs = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if cfgs is None:
        return {}
    if not isinstance(cfgs, dict):
        raise TypeError(f"Config must be a dict, got {type(cfgs)} from: {config_path}")
    return cfgs


def _coerce_dict(value: Any, *, name: str) -> dict[str, Any]:
    """Convert a value to a shallow-copied dict.

    Args:
        value: A dict-like value or None.
        name: Name used in error messages.

    Returns:
        A new dict instance. Returns an empty dict if `value` is None.
    """
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a dict, got {type(value)}")
    return dict(value)


def _normalize_cfgs(cfgs: dict[str, Any], *, task_name: str, repo_root: Path) -> dict[str, Any]:
    """Normalize raw configs and fill repository-specific defaults.

    This function does not mutate the input dict; it returns a new dict.

    - Resolves `output_dir` to `<output_dir>/<task_name>` (defaults to `<repo_root>/outputs/<task_name>`).
    - Sets `logging_dir` to match `output_dir`.
    - Ensures `run_name` defaults to `task_name`.
    - Ensures `processor_kwargs.normalization_base_path` defaults to `<repo_root>/assets/<task_name>`.

    Args:
        cfgs: Raw config dictionary loaded from YAML.
        task_name: Experiment name (usually derived from the YAML filename stem).
        repo_root: Repository root directory (used for defaults).

    Returns:
        A normalized config dict ready to pass into the training pipeline.
    """
    normalized = dict(cfgs)

    output_dir_root_value = normalized.get("output_dir")
    output_dir_root = Path(output_dir_root_value) if output_dir_root_value is not None else (repo_root / "outputs")
    output_dir = output_dir_root / task_name

    normalized.setdefault("run_name", task_name)
    normalized["output_dir"] = str(output_dir)
    normalized["logging_dir"] = str(output_dir)

    processor_kwargs = _coerce_dict(normalized.get("processor_kwargs"), name="processor_kwargs")
    normalization_base_path_value = processor_kwargs.get("normalization_base_path")
    normalization_base_path = (
        Path(normalization_base_path_value) if normalization_base_path_value is not None else (repo_root / "assets")
    )
    processor_kwargs["normalization_base_path"] = str(normalization_base_path / task_name)
    normalized["processor_kwargs"] = processor_kwargs

    return normalized


def _find_latest_checkpoint_dir(output_dir: Path) -> Path | None:
    """Find the latest `checkpoint-*` directory under an output directory.

    Args:
        output_dir: Training output directory containing Hugging Face checkpoints.

    Returns:
        The path to the checkpoint with the largest step number, or None if no checkpoints exist.
    """
    if not output_dir.exists():
        return None

    latest_step = -1
    latest_path: Path | None = None
    for child in output_dir.iterdir():
        if not child.is_dir() or not child.name.startswith("checkpoint-"):
            continue
        try:
            step = int(child.name.split("-", maxsplit=1)[1])
        except Exception:
            continue
        if step > latest_step:
            latest_step = step
            latest_path = child

    return latest_path


def _resolve_resume_from_checkpoint(resume_arg: str | None, *, output_dir: Path) -> str | None:
    """Resolve the resume-from-checkpoint argument to a concrete path.

    Supported formats:
    - None: do not resume.
    - "latest": resume from the newest `checkpoint-*` under `output_dir`.
    - Any other string: treated as a filesystem path; relative paths are also checked under `output_dir`.

    Args:
        resume_arg: CLI argument value.
        output_dir: Training output directory used to resolve relative paths and "latest".

    Returns:
        An absolute or relative path string to a checkpoint directory, or None.
    """
    if resume_arg is None:
        return None

    if resume_arg == "latest":
        latest = _find_latest_checkpoint_dir(output_dir)
        if latest is None:
            raise FileNotFoundError(f"--resume_from_checkpoint=latest but no checkpoint-* found under: {output_dir}")
        return str(latest)

    candidate = Path(resume_arg).expanduser()
    if not candidate.is_absolute():
        candidate_in_output = output_dir / candidate
        if candidate_in_output.exists():
            candidate = candidate_in_output
    if not candidate.exists():
        raise FileNotFoundError(f"Checkpoint not found: {candidate}")
    return str(candidate)


def main(args: argparse.Namespace) -> None:
    """Load config, initialize logging, and run training."""
    state = PartialState()
    is_main = state.is_main_process

    config_file = Path(args.config_path)
    task_name = config_file.stem

    repo_root = Path(__file__).resolve().parent
    raw_cfgs = _load_yaml_config(config_file)
    cfgs = _normalize_cfgs(raw_cfgs, task_name=task_name, repo_root=repo_root)

    output_dir = Path(cfgs["output_dir"])
    cfgs["resume_from_checkpoint"] = _resolve_resume_from_checkpoint(args.resume_from_checkpoint, output_dir=output_dir)

    # Extra trainer-managed logging on the main process.
    if cfgs.get("overwrite_output_dir", False) and cfgs["resume_from_checkpoint"] is None and is_main:
        log_file = Path(cfgs["logging_dir"]) / "training.log"
        if log_file.exists():
            log_file.unlink()

    setup_logging(
        log_dir=cfgs["logging_dir"],
        level=cfgs.get("log_level", "info"),
        is_main_process=is_main,
        log_to_file=is_main,
    )

    if is_main:
        module_logger.info("exp_name: %s", task_name)
        module_logger.info("output_dir: %s", cfgs["output_dir"])
        if cfgs["resume_from_checkpoint"] is not None:
            module_logger.info("resume_from_checkpoint: %s", cfgs["resume_from_checkpoint"])

    train(cfgs, is_main)

if __name__ == "__main__":
    main(parse_args())
