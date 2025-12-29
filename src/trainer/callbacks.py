"""Trainer callbacks used by the custom training loop.

Includes progress/logging callbacks, checkpoint helpers, and optional BEMA weight
tracking logic.
"""

import json
import logging
import shutil
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import (
    ProgressCallback,
    PreTrainedModel,
    TrainerCallback,
    TrainerControl,
    TrainingArguments,
    TrainerState,
)

from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

module_logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_CLEANUP_KEEP_PATTERNS: Tuple[str, ...] = (
    # Core HF model artifacts
    "config.json",
    "generation_config.json",
    "trainer_state.json",
    "latest",
    # Common weight file names (safetensors / bin, sharded or not)
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*.safetensors",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    "pytorch_model-*.bin",
    # PEFT/LoRA artifacts (small, required to load adapters)
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "adapter_model.safetensors.index.json",
    "adapter_model-*.safetensors",
    # Repo-specific extras
    "extra_args",
    "processor",
)


def _matches_any(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch(name, pat) for pat in patterns)


def cleanup_checkpoint_contents(
    checkpoint_dir: Path,
    *,
    keep_patterns: Sequence[str],
) -> tuple[int, int]:
    """Remove top-level entries in a checkpoint directory except those matching keep_patterns.

    Note: keep_patterns are matched against *top-level* entry names (files/dirs) only.
    """
    deleted = 0
    kept = 0

    if not checkpoint_dir.exists():
        return deleted, kept
    if not checkpoint_dir.is_dir():
        return deleted, kept

    for child in sorted(checkpoint_dir.iterdir(), key=lambda p: p.name):
        if _matches_any(child.name, keep_patterns):
            kept += 1
            continue

        try:
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink(missing_ok=True)
            deleted += 1
        except Exception as e:
            module_logger.warning("[checkpoint_cleanup] Failed to delete %s: %s", child, e)
            kept += 1

    return deleted, kept


class CheckpointCleanupCallback(TrainerCallback):
    """Prune checkpoint directories after training ends.

    This is useful when you want to keep only inference-related artifacts and remove
    optimizer/scheduler/RNG/DeepSpeed resume states to save disk space.
    """

    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not getattr(args, "checkpoint_cleanup_on_train_end", False):
            return
        if not getattr(args, "should_save", state.is_world_process_zero):
            return

        output_dir = Path(args.output_dir)
        if not output_dir.exists():
            module_logger.warning("[checkpoint_cleanup] output_dir not found: %s", output_dir)
            return

        keep_patterns = getattr(args, "checkpoint_cleanup_keep_patterns", None)
        if keep_patterns is None:
            keep_patterns = list(DEFAULT_CHECKPOINT_CLEANUP_KEEP_PATTERNS)

        checkpoint_dirs: list[Path] = [
            p
            for p in output_dir.iterdir()
            if p.is_dir() and p.name.startswith(f"{PREFIX_CHECKPOINT_DIR}-")
        ]
        if not checkpoint_dirs:
            module_logger.info("[checkpoint_cleanup] No checkpoint dirs found under %s", output_dir)
            return

        deleted_total = 0
        kept_total = 0

        def _sort_key(path: Path) -> tuple[int, str]:
            try:
                return (int(path.name.split("-", maxsplit=1)[1]), path.name)
            except Exception:
                return (10**18, path.name)

        for checkpoint_dir in sorted(checkpoint_dirs, key=_sort_key):
            deleted, kept = cleanup_checkpoint_contents(
                checkpoint_dir,
                keep_patterns=keep_patterns,
            )
            deleted_total += deleted
            kept_total += kept

        module_logger.info("[checkpoint_cleanup] Done: deleted=%s, kept=%s", deleted_total, kept_total)


class LoggingProgressCallback(ProgressCallback):
    """Log Trainer progress via JSON-formatted lines."""

    def __init__(self, logger: Optional[logging.Logger] = None, max_str_len: int = 100, decimals: int = 4):
        super().__init__(max_str_len=max_str_len)
        self.logger = logger or logging.getLogger("transformers.progress")
        self.decimals = decimals

    def _format_logs(self, logs: dict[str, Any]) -> dict[str, Any]:
        formatted: dict[str, Any] = {}
        for key, value in logs.items():
            if isinstance(value, float):
                if key == "learning_rate":
                    formatted[key] = format(value, f".{self.decimals}e")
                else:
                    formatted[key] = format(value, f".{self.decimals}f")
            elif isinstance(value, dict):
                formatted[key] = self._format_logs(value)
            else:
                formatted[key] = value
        return formatted

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs=None,
        **kwargs,
    ):
        if not state.is_world_process_zero:
            return
        if not logs:
            return

        shallow_logs: dict[str, Any] = {}
        for key, value in logs.items():
            if isinstance(value, str) and len(value) > self.max_str_len:
                shallow_logs[key] = (
                    f"[String too long to display, length: {len(value)} > {self.max_str_len}. "
                    "Consider increasing `max_str_len` if needed.]"
                )
            else:
                shallow_logs[key] = value

        shallow_logs.pop("total_flos", None)

        if "epoch" in shallow_logs:
            try:
                shallow_logs["epoch"] = round(float(shallow_logs["epoch"]), 2)
            except Exception:
                pass

        shallow_logs["step"] = state.global_step

        self.logger.info(json.dumps(self._format_logs(shallow_logs), ensure_ascii=False, default=str))


class ExtraInfoSaveCallback(TrainerCallback):
    """Save extra metadata alongside Hugging Face Trainer checkpoints."""

    def __init__(self, data_args=None):
        self.data_args = data_args
        self._last_checkpoint_dir: Optional[Path] = None

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not getattr(args, "should_save", True):
            return
        checkpoint_dir = self._checkpoint_dir_from_state(args.output_dir, state.global_step)
        self._save_extra_data(checkpoint_dir)
        self._last_checkpoint_dir = checkpoint_dir

    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not getattr(args, "should_save", True):
            return
        checkpoint_dir = self._last_checkpoint_dir or self._find_latest_checkpoint_dir(Path(args.output_dir))
        if checkpoint_dir is None:
            module_logger.warning("[extra_args] No checkpoint dir found under %s", args.output_dir)
            return
        self._save_extra_data(checkpoint_dir)

    @staticmethod
    def _checkpoint_dir_from_state(output_dir: str, global_step: int) -> Path:
        return Path(output_dir) / f"{PREFIX_CHECKPOINT_DIR}-{global_step}"

    @staticmethod
    def _find_latest_checkpoint_dir(output_dir: Path) -> Optional[Path]:
        if not output_dir.exists():
            return None

        checkpoint_dirs: list[Path] = [
            p
            for p in output_dir.iterdir()
            if p.is_dir() and p.name.startswith(f"{PREFIX_CHECKPOINT_DIR}-")
        ]
        if not checkpoint_dirs:
            return None

        def _sort_key(path: Path) -> tuple[int, str]:
            try:
                return (int(path.name.split("-", maxsplit=1)[1]), path.name)
            except Exception:
                return (10**18, path.name)

        return sorted(checkpoint_dirs, key=_sort_key)[-1]

    def _save_extra_data(self, checkpoint_dir: Path) -> None:
        """Write `extra_args/config.json` inside an existing checkpoint directory."""
        if not checkpoint_dir.exists():
            module_logger.warning("[extra_args] Checkpoint dir not found: %s", checkpoint_dir)
            return

        output_dir = checkpoint_dir / "extra_args"
        output_dir.mkdir(parents=True, exist_ok=True)

        save_data = {
            "data_args": self._serialize_args(self.data_args),
        }

        save_path = output_dir / "config.json"
        save_path.write_text(json.dumps(save_data, indent=2, ensure_ascii=False), encoding="utf-8")

        module_logger.info("[extra_args] Saved %s", save_path)

    def _serialize_args(self, extra_args: Any) -> Any:
        """Serialize an args-like object into JSON-friendly structures."""
        if extra_args is None:
            return None
        if isinstance(extra_args, (str, int, float, bool)):
            return extra_args
        if isinstance(extra_args, dict):
            return {k: self._serialize_args(v) for k, v in extra_args.items()}
        if isinstance(extra_args, (list, tuple)):
            return [self._serialize_args(v) for v in extra_args]
        if isinstance(extra_args, np.ndarray):
            return extra_args.tolist()
        if isinstance(extra_args, torch.Tensor):
            return extra_args.detach().cpu().tolist()
        if hasattr(extra_args, "to_dict"):
            return self._serialize_args(extra_args.to_dict())
        if hasattr(extra_args, "__dict__"):
            return self._serialize_args(vars(extra_args))
        return str(extra_args)


class BEMACallback(TrainerCallback):
    # docstyle-ignore
    r"""
    A [`~transformers.TrainerCallback`] that implements [BEMA](https://huggingface.co/papers/2508.00180)
    (Bias-Corrected Exponential Moving Average) by [Adam Block](https://huggingface.co/abblock) and [Cyril
    Zhang](https://huggingface.co/cyrilzhang). Code from https://github.com/abblock/bema under MIT license.

    BEMA computes model weights that scale like:

    $$
    \theta_t' = \alpha_t \cdot (\theta_t - \theta_0) + \text{EMA}_t
    $$

    where  \\( \theta_t \\) is the current model weights,  \\( \theta_0 \\) is a snapshot of the model weights at the
    first `update_after` step,  \\( \text{EMA}_t  \\) is the exponential moving average of the model weights, and
     \\( \alpha_t \\) is a scaling factor that decays with the number of steps  \\( t \\) as

    $$
    \alpha_t = (\rho + \gamma \cdot t)^{-\eta}.
    $$

    The EMA is computed as:

    $$
    \text{EMA}_t = (1 - \beta_t) \cdot \text{EMA}_{t-1} + \beta_t \cdot \theta_t
    $$

    where  \\( \beta_t \\) is a decay factor that decays with the number of steps  \\( t \\) as

    $$
    \beta_t = (\rho + \gamma \cdot t)^{-\kappa}.
    $$

    Args:
        update_freq (`int`, *optional*, defaults to `400`):
            Update the BEMA weights every X steps. Denoted this as  \\( \phi \\) in the paper.
        ema_power (`float`, *optional*, defaults to `0.5`):
            Power for the EMA decay factor. Denoted  \\( \kappa \\) in the paper. To disable EMA, set this to `0.0`.
        bias_power (`float`, *optional*, defaults to `0.2`):
            Power for the BEMA scaling factor. Denoted  \\( \eta \\) in the paper. To disable BEMA, set this to `0.0`.
        lag (`int`, *optional*, defaults to `10`):
            Initial offset in the weight decay schedule that controls early-stage smoothness by acting as a virtual
            starting age for the updates. Denoted as  \\( \rho \\) in the paper.
        update_after (`int`, *optional*, defaults to `0`):
            Burn-in time before starting to update the BEMA weights. Denoted  \\( \tau \\) in the paper.
        multiplier (`float`, *optional*, defaults to `1.0`):
            Initial value for the EMA decay factor. Denoted as  \\( \gamma \\) in the paper.
        min_ema_multiplier (`float`, *optional*, defaults to `0.0`):
            Minimum value for the EMA decay factor.
        device (`str`, *optional*, defaults to `"cpu"`):
            Device to use for the BEMA buffers, e.g. `"cpu"` or `"cuda"`. Note that in most cases, this device SHOULD
            BE DIFFERENT from the device used for training in order to avoid OOM.

    Example:

    ```python

    trainer = Trainer(..., callbacks=[BEMACallback()])
    ```
    """

    def __init__(
        self,
        update_freq: int = 400,
        ema_power: float = 0.5,
        bias_power: float = 0.2,
        lag: int = 10,
        update_after: int = 0,
        multiplier: float = 1.0,
        min_ema_multiplier: float = 0.0,
        device: str = "cpu",
    ):
        # User-provided hyperparams
        self.update_freq = update_freq
        self.ema_power = ema_power
        self.bias_power = bias_power
        self.lag = lag
        self.update_after = update_after
        self.multiplier = multiplier
        self.min_ema_multiplier = min_ema_multiplier
        self.device = device

        # Internal state
        self.param_names = []  # references to training model param names
        self.thetat_params = []  # references to training model params
        self.theta0_params = []  # θ₀ buffers (on self.device)
        self.ema_params = []  # EMA buffers (on self.device)
        self.running_params = []  # references to running model params (aligned with thetat_params)
        self.running_model = None  # a copy of the model to run BEMA on

    @staticmethod
    def _unwrap_model(model):
        """
        Helper function to unwrap model from various wrappers including DataParallel, DistributedDataParallel,
        DeepSpeed, and FSDP.
        """
        # Handle DeepSpeed
        if hasattr(model, "module") and hasattr(model, "engine"):
            # DeepSpeed engine
            return model.module

        # Handle FSDP
        if hasattr(model, "_fsdp_wrapped_module"):
            # FSDP wrapped model
            return model._fsdp_wrapped_module

        # Handle DataParallel/DistributedDataParallel
        if hasattr(model, "module"):
            return model.module

        return model

    @torch.no_grad()
    def on_train_begin(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, model: PreTrainedModel, **kwargs
    ):
        model = self._unwrap_model(model)

        self.param_names = []
        self.thetat_params = []
        self.theta0_params = []
        self.ema_params = []
        self.running_params = []

        # Create a new instance and load state_dict
        self.running_model = type(model)(model.config).to(self.device)
        self.running_model.load_state_dict(model.state_dict())
        running_params_by_name = {name: param for name, param in self.running_model.named_parameters()}

        # Cache trainable parameters once in a fixed order
        for name, param in model.named_parameters():
            running_param = running_params_by_name.get(name)
            if not param.requires_grad or running_param is None:
                continue
            self.param_names.append(name)
            self.thetat_params.append(param)
            self.running_params.append(running_param)

            # Clone θ₀ and EMA on the same device as model
            theta0 = param.detach().clone().to(self.device)
            self.theta0_params.append(theta0)
            self.ema_params.append(theta0.clone())  # initialize EMA with θ₀

    def _ema_beta(self, step: int) -> float:
        """Compute the EMA decay factor βₜ = (ρ + γ·t)⁻ᵏᵃᵖᵖᵃ."""
        beta = (self.lag + self.multiplier * step) ** (-self.ema_power)
        return max(beta, self.min_ema_multiplier)

    def _bema_alpha(self, step: int) -> float:
        """Compute the BEMA scaling factor αₜ = (ρ + γ·t)⁻ᵉᵗᵃ."""
        return (self.lag + self.multiplier * step) ** (-self.bias_power)

    def _update_bema_weights(self, step: int):
        beta = self._ema_beta(step)
        alpha = self._bema_alpha(step)

        # Compute EMA + BEMA in-place and write directly to running_model
        for thetat, theta0, ema, run_param in zip(
            self.thetat_params, self.theta0_params, self.ema_params, self.running_params
        ):
            thetat = thetat.detach().to(self.device)
            ema.mul_(1 - beta).add_(thetat, alpha=beta)  # EMA update: ema = (1 - beta) * ema + beta * θₜ
            run_param.copy_(ema + alpha * (thetat - theta0))  # BEMA update: run_param = ema + alpha * (θₜ - θ₀)

    @torch.no_grad()
    def on_step_end(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl, model: PreTrainedModel, **kwargs
    ):
        step = state.global_step

        # If we haven't reached the update_after step, skip the BEMA update
        if step < self.update_after:
            return

        # Snapshot θ₀ and EMA at first update
        if step == self.update_after:
            for thetat_param, theta0_param, ema_param in zip(self.thetat_params, self.theta0_params, self.ema_params):
                theta0_param.copy_(thetat_param)
                ema_param.copy_(thetat_param)

        # Update BEMA weights every `update_freq` steps
        elif (step - self.update_after) % self.update_freq == 0:
            self._update_bema_weights(step)
            module_logger.info("Updated BEMA weights at step %s", step)

    @torch.no_grad()
    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not state.is_world_process_zero:
            return
        if self.running_model is None:
            return

        save_directory = f"{args.output_dir}/bema"
        self.running_model.save_pretrained(save_directory)
        module_logger.info("Saved BEMA model to %s", save_directory)
