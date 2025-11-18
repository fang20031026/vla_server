import json
import os
import logging
import random
import numpy as np
import torch
import time
import abc
import safetensors.torch
from vla.models import ensure_model_registered
from pathlib import Path
from typing import Any, Dict

from transformers import AutoModel, AutoProcessor, AutoConfig
from vla.trainer.vla_trainer import create_processor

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
        seed: int = 0,
        metadata: dict[str, Any] | None = None,
    ):
        self._model = model
        self._processor = processor
        self._metadata = metadata or {}
        self._device = next(model.parameters()).device
        model.eval()
        set_seed(seed)
        # self._warm_up_model()

    def infer(self, obs: dict) -> dict:
        state = obs.get("state", None)
        if obs.get("dataset_name", None) is None:
            obs["dataset_name"] = "astribot"
        if not isinstance(obs, (list, tuple)):
            obs = (obs,)
        
        batched_inputs = self._processor(obs)
        def move_to_device(value):
            if isinstance(value, torch.Tensor):
                return value.to(self._device, non_blocking=True)
            if isinstance(value, dict):
                return {k: move_to_device(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return type(value)(move_to_device(v) for v in value)
            return value

        batched_inputs = move_to_device(batched_inputs.data)
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                actions = self._model.predict_actions(**batched_inputs)
            actions = self._processor.post_process(actions)

        outputs = {"state": state, "actions": actions[0]}

        return outputs

    def _generate_mock_observation(self) -> Dict[str, Any]:
        obs = {}
        head = torch.zeros((3, 180, 320), dtype=torch.float32).numpy()
        left = torch.zeros((3, 180, 320), dtype=torch.float32).numpy()
        right = torch.zeros((3, 180, 320), dtype=torch.float32).numpy()


        state_dim = 32
        valid_action_ranges = getattr(self._processor, "valid_action", None)
        if isinstance(valid_action_ranges, dict) and valid_action_ranges:
            try:
                state_dim = max(end for _, end in valid_action_ranges.values())
            except Exception:
                state_dim = getattr(self._processor, "max_action_dim", state_dim)
        else:
            state_dim = getattr(self._processor, "max_action_dim", state_dim)

        obs['state'] = np.zeros(state_dim, dtype=np.float32)
        obs['cam_high'] =  head         
        obs['cam_left_wrist'] = left   
        obs['cam_right_wrist'] = right 

        # 生成模拟prompt
        prompt = f"Move to position 1"
        obs['prompt'] = prompt
        obs['timestamp'] = time.time()
        obs['dataset_name'] = "astribot"
        return obs

    def _warm_up_model(self):
        print(f"begin to warm up model")
        with torch.no_grad():
            obs = self._generate_mock_observation()
            for _ in range(3):
                outputs = self.infer(obs)
        print(f"finish warm up model")

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

def create_trained_policy(
    checkpoint_dir: Path | str,
    *,
    attn_implementation: str = "eager",
    torch_dtype: str = "bfloat16", # "bfloat16" or "float32"
):
    logging.info("Loading model...")
    ensure_model_registered(checkpoint_dir)
    try:
        model = AutoModel.from_pretrained(
            checkpoint_dir,
            trust_remote_code=True,
            attn_implementation=attn_implementation,
            torch_dtype=torch_dtype,
            local_files_only=True, # only load the model from the local files
            device_map="auto",
        )
    except Exception:
        config = AutoConfig.from_pretrained(
            checkpoint_dir,
            trust_remote_code=True,
        )
        model = AutoModel.from_config(
            config,
            attn_implementation=attn_implementation,
        ).cuda()
        safetensors.torch.load_model(model, os.path.join(checkpoint_dir, "model.safetensors"), strict=True,device ='cuda')
        model.to(getattr(torch, torch_dtype))

    with open(Path(checkpoint_dir) / "extra_args" / "config.json", "r") as f:
        extra_args = json.load(f)
        processor_args = extra_args["processor_args"] if extra_args["processor_args"] is not None else {}

    logging.info(f"Creating processor...")
    processor_args["phase"] = "eval"
    processor_args["normalization_base_path"] = Path(checkpoint_dir) / "extra_args" / "assets"
    processor = create_processor(model_type=model.config.model_type, **processor_args)
    
    return Policy(
        model,
        processor,
    )