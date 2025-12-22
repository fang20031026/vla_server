import os
import logging
import random
import numpy as np
import torch
import abc
from peft import PeftModel
from src.models import ensure_model_registered
from pathlib import Path
from typing import Any, Dict

from transformers import AutoModel, AutoProcessor

_DEFAULT_KEY_MAPPING: dict = {
    "images": {
        "head": "cam_high",
        "left_wrist": "cam_left_wrist",
        "right_wrist": "cam_right_wrist",
    },
    "state": "state",
    "actions": "actions",
    "prompt": "prompt"
}


class BasePolicy(abc.ABC):
    @abc.abstractmethod
    def infer(self, obs: Dict) -> Dict:
        """Infer actions from observations."""

    def reset(self) -> None:
        """Reset the policy to its initial state."""
        pass

def _env_flag(var_name: str, default: bool = False) -> bool:
    v = os.getenv(var_name)
    if v is None:
        return default
    return v not in ("0", "false", "False", "no", "No", "")

def set_seed(seed: int, *, force_determinism: bool | None = None) -> None:
    """Set seed; optionally configure deterministic/cuDNN benchmarking via env FORCE_DETERMINISM."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if force_determinism is None:
        force_determinism = _env_flag("FORCE_DETERMINISM", False)
    if force_determinism:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

class Policy(BasePolicy):
    def __init__(
        self,
        model: AutoModel,
        processor: AutoProcessor,
        *,
        warm_up_model: bool = False,
        seed: int = 0,
        cfg_beta: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ):
        self._model = model
        self._processor = processor
        self._cfg_beta = cfg_beta
        self._metadata = metadata or {}
        self._device = next(model.parameters()).device
        model.eval()
        set_seed(seed)
        if warm_up_model:
            self._warm_up_model() 

    def move_to_device(self, value):
        if isinstance(value, torch.Tensor):
            return value.to(self._device, non_blocking=True)
        if isinstance(value, dict):
            return {k: self.move_to_device(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self.move_to_device(v) for v in value)
        return value

    def infer(self, obs: dict) -> dict:
        state = obs["state"].copy()
        dataset_name = self._metadata.get("dataset_name", "astribot") 
        obs["dataset_name"] = dataset_name
        obs = (self._processor.input_transforms(obs),)
        batched_inputs = self._processor(obs).data
        batched_inputs["cfg_beta"] = torch.tensor(self._cfg_beta)
        batched_inputs = self.move_to_device(batched_inputs)
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                actions = self._model.predict_actions(**batched_inputs)[0]
            actions = self._processor.post_process(actions, state, dataset_name)
        outputs = {"state": state, "actions": actions}
        return outputs

    def infer_batch(self, obs, raw_state, dataset_name: str):
        batched_inputs = self.move_to_device(obs.data)
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                actions = self._model.predict_actions(**batched_inputs)
        pred_actions = []
        for action, state, dataset_name in zip(actions, raw_state, dataset_name):
            pred_actions.append(self._processor.post_process(action, state, dataset_name))
        outputs = {"state": raw_state, "actions": pred_actions}
        return outputs

    def _warm_up_model(self):
        print(f"begin to warm up model")
        with torch.no_grad():
            for _ in range(3):
                obs = self._processor.generate_mock_observation()
                _ = self.infer(obs)
        print(f"finish warm up model")

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

def create_trained_policy(
    checkpoint_dir: Path | str,
    *,
    attn_implementation: str = "eager",
    torch_dtype: str = "bfloat16", # "bfloat16" or "float32"
    key_mapping: Dict[str, Any] | None = None,
    warm_up_model: bool = False,
    cfg_beta: float = 1.0,
    metadata: Dict[str, Any] | None = None,
):
    logging.info("Loading model...")
    ensure_model_registered(checkpoint_dir)

    # Check if this is a LoRA checkpoint
    checkpoint_path = Path(checkpoint_dir)
    adapter_config_path = checkpoint_path / "adapter_config.json"

    if adapter_config_path.exists():
        # This is a LoRA checkpoint - load with PEFT
        logging.info("Detected LoRA checkpoint, loading with PEFT...")

        # Load base model from ../base_model (relative to checkpoint)
        base_model_path = checkpoint_path.parent / "base_model"
        if not base_model_path.exists():
            raise FileNotFoundError(
                f"Base model not found at: {base_model_path}\n"
                f"When using LoRA checkpoints, base model should be saved at output_dir/base_model"
            )
        ensure_model_registered(base_model_path)
        logging.info(f"Loading base model from: {base_model_path}")
        base_model = AutoModel.from_pretrained(
            str(base_model_path),
            trust_remote_code=True,
            attn_implementation=attn_implementation,
            torch_dtype=torch_dtype,
            local_files_only=True,
            device_map="auto",
        )

        # Load LoRA adapter
        logging.info(f"Loading LoRA adapter from: {checkpoint_dir}")
        model = PeftModel.from_pretrained(
            base_model,
            checkpoint_dir,
            is_trainable=False  # Inference mode
        )

        # Merge LoRA weights into base model for faster inference
        logging.info("Merging LoRA weights into base model...")
        model = model.merge_and_unload()
        logging.info("LoRA checkpoint loaded and merged successfully")
    else:
        # Regular full model checkpoint
        model = AutoModel.from_pretrained(
            checkpoint_dir,
            trust_remote_code=True,
            attn_implementation=attn_implementation,
            torch_dtype=torch_dtype,
            local_files_only=True, # only load the model from the local files
            device_map="auto",
        )

    logging.info(f"Loading processor...")
    processor_args: Dict[str, Any] = {}
    processor_args["phase"] = "eval"
    # Override key_mapping if provided as parameter
    if key_mapping is not None:
        processor_args["key_mapping"] = key_mapping
    else:
        processor_args["key_mapping"] = _DEFAULT_KEY_MAPPING
    logging.info(f"Using key_mapping: {processor_args['key_mapping']}")
    processor = AutoProcessor.from_pretrained(checkpoint_dir, **processor_args)

    return Policy(
        model,
        processor,
        warm_up_model=warm_up_model,
        cfg_beta=cfg_beta,
        metadata=metadata,
    )