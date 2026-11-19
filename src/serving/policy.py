"""Policy interfaces and utilities used by serving/inference scripts."""

from __future__ import annotations

import abc
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModel, AutoProcessor

from src.models import ensure_model_registered

module_logger = logging.getLogger(__name__)

_DEFAULT_KEY_MAPPING: dict[str, Any] = {
    "images": {
        "head": "cam_high",
        "left_wrist": "cam_left_wrist",
        "right_wrist": "cam_right_wrist",
    },
    "state": "state",
    "actions": "actions",
    "prompt": "prompt",
    # Only Pi05QfaeProcessor reads this key; it is inert for pi0/pi05/lumo1,
    # whose processors never look up "qfae_latents". Without it,
    # Pi05QfaeProcessor.qfae_latents_key returns None and the latents the
    # client sends are silently dropped.
    "qfae_latents": "qfae_latents",
}


def restore_actions_to_state_layout(
    actions: Any,
    state: Any,
    action_valid_dim: dict[str, tuple[int, int]] | None,
) -> np.ndarray:
    """Restore compact actions into the full robot-state layout."""
    actions_array = np.asarray(actions)
    state_array = np.asarray(state).reshape(-1)
    if not action_valid_dim:
        return actions_array

    ranges = [(int(start), int(end)) for start, end in action_valid_dim.values()]
    compact_dim = sum(end - start for start, end in ranges)
    if actions_array.shape[-1] != compact_dim:
        raise ValueError(
            f"Expected compact action dim {compact_dim}, got {actions_array.shape[-1]}"
        )
    if any(start < 0 or end < start or end > state_array.size for start, end in ranges):
        raise ValueError(
            f"action_valid_dim {ranges} is incompatible with state dim "
            f"{state_array.size}"
        )

    full_actions = np.broadcast_to(
        state_array.astype(actions_array.dtype, copy=False),
        actions_array.shape[:-1] + (state_array.size,),
    ).copy()
    compact_start = 0
    for full_start, full_end in ranges:
        width = full_end - full_start
        full_actions[..., full_start:full_end] = actions_array[
            ..., compact_start : compact_start + width
        ]
        compact_start += width
    return full_actions


def select_state_for_action_layout(
    state: Any,
    action_valid_dim: dict[str, tuple[int, int]] | None,
) -> np.ndarray:
    """Select full-state dimensions in the compact model action layout."""
    state_array = np.asarray(state).reshape(-1)
    if not action_valid_dim:
        return state_array

    ranges = [(int(start), int(end)) for start, end in action_valid_dim.values()]
    if any(start < 0 or end < start or end > state_array.size for start, end in ranges):
        raise ValueError(
            f"action_valid_dim {ranges} is incompatible with state dim "
            f"{state_array.size}"
        )

    return np.concatenate([state_array[start:end] for start, end in ranges], axis=-1)


class BasePolicy(abc.ABC):
    """Abstract base class for policy implementations."""

    @abc.abstractmethod
    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Infer actions from observations."""

    def reset(self) -> None:
        """Reset the policy to its initial state."""


def _env_flag(var_name: str, default: bool = False) -> bool:
    """Check environment variable as boolean flag."""
    value = os.getenv(var_name)
    if value is None:
        return default
    return value not in ("0", "false", "False", "no", "No", "")


def set_seed(seed: int, *, force_determinism: bool | None = None) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if force_determinism is None:
        force_determinism = _env_flag("FORCE_DETERMINISM", False)

    torch.backends.cudnn.deterministic = force_determinism
    torch.backends.cudnn.benchmark = not force_determinism


class Policy(BasePolicy):
    """Main policy wrapper for model inference."""

    def __init__(
        self,
        model: AutoModel,
        processor: AutoProcessor,
        *,
        warm_up_model: bool = False,
        seed: int = 0,
        cfg_beta: float = 1.0,
        denoise_num_steps: int = 10,
        rtc_delay: int = 0,
        control_freq: float = 30.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._model = model
        self._processor = processor
        self._cfg_beta = cfg_beta
        self._denoise_num_steps = denoise_num_steps
        self._rtc_delay = rtc_delay
        self._control_freq = control_freq
        self._control_period = 1.0 / control_freq
        self._metadata = metadata or {}
        self._device = next(model.parameters()).device
        self._last_absolute_actions: np.ndarray | None = None
        self._last_obs_timestamp: float | None = None
        self._is_first_rtc_inference: bool = True

        model.eval()
        set_seed(seed)

        if warm_up_model:
            self._warm_up_model()

    @property
    def metadata(self) -> dict[str, Any]:
        """Return policy metadata."""
        return self._metadata

    def move_to_device(self, value: Any) -> Any:
        """Recursively move tensors to the model's device."""
        if isinstance(value, torch.Tensor):
            return value.to(self._device, non_blocking=True)
        if isinstance(value, dict):
            return {k: self.move_to_device(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self.move_to_device(v) for v in value)
        return value

    def infer(self, obs: dict) -> dict:
        """Infer actions from observations. Uses RTC when rtc_delay > 0."""
        if self._rtc_delay > 0:
            return self._infer_with_rtc(obs)
        return self._infer_standard(obs)

    def reset(self) -> None:
        """Reset the policy to its initial state, clearing RTC history."""
        self._last_absolute_actions = None
        self._last_obs_timestamp = None
        self._is_first_rtc_inference = True

    def infer_batch(self, obs: Any, raw_state: list, dataset_name: list[str]) -> dict:
        """Batch inference for multiple observations."""
        batched_inputs = self.move_to_device(obs.data)
        batched_inputs["denoise_num_steps"] = self._denoise_num_steps

        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                actions = self._model.predict_actions(**batched_inputs)

        pred_actions = [
            self._post_process_actions(action, state, ds_name)
            for action, state, ds_name in zip(actions, raw_state, dataset_name)
        ]

        return {"state": raw_state, "actions": pred_actions}

    def _infer_standard(self, obs: dict) -> dict:
        """Standard inference without RTC."""
        state = obs["state"].copy()
        dataset_name = self._metadata.get("dataset_name", "astribot")
        obs["dataset_name"] = dataset_name

        # Extract qfae_latents if present (for pi05_qfae model)
        qfae_latents = obs.pop("qfae_latents", None)

        # Extract base_displacement if present (for fold_quilt displacement checkpoint)
        base_displacement = obs.pop("base_displacement", None)

        obs = (self._processor.input_transforms(obs),)
        batched_inputs = self._processor(obs).data
        batched_inputs["cfg_beta"] = torch.tensor(self._cfg_beta)
        batched_inputs["denoise_num_steps"] = self._denoise_num_steps

        # Add qfae_latents to batched_inputs if provided
        if qfae_latents is not None:
            if not isinstance(qfae_latents, torch.Tensor):
                qfae_latents = torch.from_numpy(qfae_latents).float()
            # Ensure shape is (1, N, D) for batch size 1
            if qfae_latents.ndim == 2:
                qfae_latents = qfae_latents.unsqueeze(0)
            batched_inputs["qfae_latents"] = qfae_latents

        # Add base_displacement to batched_inputs if provided
        if base_displacement is not None:
            if not getattr(self._processor, "base_displacement_enabled", False):
                raise RuntimeError("base_displacement provided but processor.base_displacement_enabled=False")
            normalized = self._processor.normalize_base_displacement(base_displacement)
            batched_inputs["base_displacement"] = torch.from_numpy(normalized).float().unsqueeze(0)

        batched_inputs = self.move_to_device(batched_inputs)

        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                actions = self._model.predict_actions(**batched_inputs)[0]
            actions = self._post_process_actions(actions, state, dataset_name)

        return {"state": state, "actions": actions}

    def _infer_with_rtc(self, obs: dict) -> dict:
        """Inference with RTC (Real-Time Chunking) support."""
        state = obs["state"].copy()
        dataset_name = self._metadata.get("dataset_name", "astribot")
        obs["dataset_name"] = dataset_name

        # Extract qfae_latents if present (for pi05_qfae model)
        qfae_latents = obs.pop("qfae_latents", None)

        # Extract base_displacement if present
        base_displacement = obs.pop("base_displacement", None)

        current_obs_timestamp = obs.get("obs_timestamp")

        # Check if actual executed actions are provided
        actual_action_executed = obs.get("actual_action_executed")
        actual_times_executed = obs.get("actual_times_executed")

        if (
            actual_action_executed is not None
            and actual_times_executed is not None
            and not np.all(actual_times_executed == 0)
        ):
            # Use actual executed actions to update _last_absolute_actions
            self._last_absolute_actions = actual_action_executed.copy()
            # Calculate execute_steps: count actions with timestamp < current_obs_timestamp
            execute_steps = int(np.sum(actual_times_executed < current_obs_timestamp))
        else:
            execute_steps = self._calculate_execute_steps(current_obs_timestamp)

        action_prefix = self._prepare_action_prefix(state, self._rtc_delay, execute_steps)

        obs = (self._processor.input_transforms(obs),)
        batched_inputs = self._processor(obs).data
        batched_inputs["cfg_beta"] = torch.tensor(self._cfg_beta)
        batched_inputs["denoise_num_steps"] = self._denoise_num_steps

        if action_prefix is not None:
            batched_inputs["action_prefix"] = action_prefix
            batched_inputs["rtc_delay"] = self._rtc_delay

        # Add qfae_latents to batched_inputs if provided
        if qfae_latents is not None:
            if not isinstance(qfae_latents, torch.Tensor):
                qfae_latents = torch.from_numpy(qfae_latents).float()
            # Ensure shape is (1, N, D) for batch size 1
            if qfae_latents.ndim == 2:
                qfae_latents = qfae_latents.unsqueeze(0)
            batched_inputs["qfae_latents"] = qfae_latents

        # Add base_displacement to batched_inputs if provided
        if base_displacement is not None:
            if not getattr(self._processor, "base_displacement_enabled", False):
                raise RuntimeError("base_displacement provided but processor.base_displacement_enabled=False")
            normalized = self._processor.normalize_base_displacement(base_displacement)
            batched_inputs["base_displacement"] = torch.from_numpy(normalized).float().unsqueeze(0)

        batched_inputs = self.move_to_device(batched_inputs)

        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                actions = self._model.predict_actions(**batched_inputs)[0]

            actions = self._post_process_actions(actions, state, dataset_name)
            self._last_absolute_actions = actions.copy()

        # Save current timestamp for next inference
        self._last_obs_timestamp = current_obs_timestamp

        return {"state": state, "actions": actions}

    def _post_process_actions(
        self, actions: Any, state: Any, dataset_name: str
    ) -> np.ndarray:
        action_valid_dim = getattr(self._processor, "action_valid_dim", None)
        compact_state = select_state_for_action_layout(state, action_valid_dim)
        compact_actions = self._processor.post_process(
            actions, compact_state, dataset_name
        )
        return restore_actions_to_state_layout(
            compact_actions,
            state,
            action_valid_dim,
        )

    def _calculate_execute_steps(self, current_obs_timestamp: float | None) -> int:
        """Calculate execute steps based on timestamp difference."""
        if self._last_obs_timestamp is None or current_obs_timestamp is None:
            return 1

        # Second inference (first time using action_prefix), conservative estimate
        if self._is_first_rtc_inference:
            self._is_first_rtc_inference = False
            return 1

        time_diff = current_obs_timestamp - self._last_obs_timestamp
        execute_steps = max(1, int(round(time_diff / self._control_period)))

        # Limit to valid range
        chunk_size = self._model.config.chunk_size
        max_steps = chunk_size - self._rtc_delay
        return min(execute_steps, max(1, max_steps))

    def _prepare_action_prefix(
        self, state: np.ndarray, rtc_delay: int, execute_steps: int
    ) -> torch.Tensor | None:
        """Prepare action prefix for RTC inference."""
        if self._last_absolute_actions is None or rtc_delay <= 0:
            return None

        shifted_actions = np.zeros_like(self._last_absolute_actions)
        shifted_actions[:rtc_delay] = self._last_absolute_actions[execute_steps:execute_steps+rtc_delay]

        sample = {"state": state.copy(), "actions": shifted_actions}
        action_prefix_transform = self._processor.build_action_prefix_transforms()
        action_prefix_transform(sample)

        delta_actions = sample["actions"]
        if not isinstance(delta_actions, torch.Tensor):
            delta_actions = torch.from_numpy(delta_actions).float()

        return delta_actions.unsqueeze(0)

    def _warm_up_model(self) -> None:
        """Warm up model with mock observations."""
        module_logger.info("Beginning model warm-up...")
        with torch.no_grad():
            for _ in range(3):
                obs = self._processor.generate_mock_observation()
                _ = self.infer(obs)
        module_logger.info("Finished model warm-up")


def _load_lora_model(
    checkpoint_path: Path,
    attn_implementation: str,
    torch_dtype: str,
) -> AutoModel:
    """Load a LoRA checkpoint and merge weights into base model."""
    base_model_path = checkpoint_path.parent / "base_model"
    if not base_model_path.exists():
        raise FileNotFoundError(
            f"Base model not found at: {base_model_path}\n"
            f"When using LoRA checkpoints, base model should be saved at output_dir/base_model"
        )

    ensure_model_registered(base_model_path)
    module_logger.info("Loading base model from: %s", base_model_path)

    base_model = _load_full_model(base_model_path, attn_implementation, torch_dtype)

    module_logger.info("Loading LoRA adapter from: %s", checkpoint_path)
    model = PeftModel.from_pretrained(base_model, checkpoint_path, is_trainable=False)

    module_logger.info("Merging LoRA weights into base model...")
    return model.merge_and_unload()


def _load_full_model(
    checkpoint_dir: str | Path,
    attn_implementation: str,
    torch_dtype: str,
) -> AutoModel:
    """Load a regular full model checkpoint."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        checkpoint_dir, trust_remote_code=True, local_files_only=True
    )
    # Pi models read this public field instead of HF's _attn_implementation.
    # Override the checkpoint value before constructing the vision tower.
    for name in ("paligemma_config", "action_expert_config"):
        sub_config = getattr(config, name, None)
        if sub_config is not None and hasattr(sub_config, "attn_implementation"):
            sub_config.attn_implementation = attn_implementation

    return AutoModel.from_pretrained(
        checkpoint_dir,
        config=config,
        trust_remote_code=True,
        attn_implementation=attn_implementation,
        torch_dtype=torch_dtype,
        local_files_only=True,
        device_map="auto",
    )


def create_trained_policy(
    checkpoint_dir: Path | str,
    *,
    attn_implementation: str = "eager",
    torch_dtype: str = "bfloat16",
    key_mapping: dict[str, Any] | None = None,
    warm_up_model: bool = False,
    cfg_beta: float = 1.0,
    denoise_num_steps: int = 10,
    rtc_delay: int = 0,
    control_freq: float = 30.0,
    metadata: dict[str, Any] | None = None,
) -> Policy:
    """Factory function to create policy from checkpoint."""
    module_logger.info("Loading model...")
    ensure_model_registered(checkpoint_dir)

    checkpoint_path = Path(checkpoint_dir)
    is_lora = (checkpoint_path / "adapter_config.json").exists()

    if is_lora:
        module_logger.info("Detected LoRA checkpoint, loading with PEFT...")
        model = _load_lora_model(checkpoint_path, attn_implementation, torch_dtype)
        module_logger.info("LoRA checkpoint loaded and merged successfully")
    else:
        model = _load_full_model(checkpoint_dir, attn_implementation, torch_dtype)

    module_logger.info("Loading processor...")
    processor_args = {
        "phase": "eval",
        "key_mapping": key_mapping or _DEFAULT_KEY_MAPPING,
    }
    module_logger.info("Using key_mapping: %s", processor_args["key_mapping"])
    processor = AutoProcessor.from_pretrained(checkpoint_dir, **processor_args)

    return Policy(
        model,
        processor,
        warm_up_model=warm_up_model,
        cfg_beta=cfg_beta,
        denoise_num_steps=denoise_num_steps,
        rtc_delay=rtc_delay,
        control_freq=control_freq,
        metadata=metadata,
    )

if __name__ == "__main__":
    import pickle
    model_path = '/home/extra3/bys/tmp/ckpt/pnp_pretrained_press_3_botton_his_new_data_baseline/checkpoint-8601'
    policy = create_trained_policy(model_path, warm_up_model=False, denoise_num_steps=5)
    with open('/home/extra3/bys/datax.pkl', 'rb') as f:
        obs = pickle.load(f)
    if "images" in obs:
        obs.update(obs.pop("images"))
    for _ in range(10):
        result = policy.infer(obs)
        pass
