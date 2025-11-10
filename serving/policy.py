import json
import os
import logging
import random
import numpy as np
import torch
import time
import cv2
import abc
from pathlib import Path
from typing import Any, Dict
from typing_extensions import override
from transformers import AutoModel, AutoProcessor

from vla.trainer.processor_factory import get_processor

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
        self._warm_up_model()

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        return self._infer(obs, apply_input_transform=True)

    @override
    def infer_wo_transform(self, obs: dict) -> dict:  # type: ignore[misc]
        return self._infer(obs, apply_input_transform=False)

    def _infer(self, obs: dict) -> dict:
        state = obs.get("state", None)
        if not isinstance(obs, (list, tuple)):
            obs = (obs,)
        
        batched_inputs = self._processor(obs)

        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                actions = self._model.predict_actions(**batched_inputs)
            actions = self._processor.post_process(actions)

        outputs = {"state": state, "actions": actions}

        return outputs

    def _generate_mock_observation(self) -> Dict[str, Any]:
        obs = {}
        head = np.zeros((3, 720, 1280)) / 255
        left = np.zeros((3, 360, 640)) / 255
        right = np.zeros((3, 360, 640)) / 255

        head = cv2.resize(np.transpose(head, (1, 2, 0)), (320, 180))
        head = np.transpose(head, (2, 0, 1)).astype(np.float32)

        left = cv2.resize(np.transpose(left, (1, 2, 0)), (320, 180))
        left = np.transpose(left, (2, 0, 1)).astype(np.float32)

        right = cv2.resize(np.transpose(right, (1, 2, 0)), (320, 180))
        right = np.transpose(right, (2, 0, 1)).astype(np.float32)


        obs['state'] = np.zeros(24).astype(np.float32)
        obs['images'] = {
            'cam_high': head,         
            'cam_left_wrist': left,   
            'cam_right_wrist': right,
        } 
        
        # 生成模拟prompt
        prompt = f"Move to position 1"
        obs['prompt'] = prompt
        obs['timestamp'] = time.time()
        return obs

    def _warm_up_model(self):
        print(f"begin to warm up model")
        with torch.no_grad():
            obs = self._generate_mock_observation()
            for _ in range(3):
                outputs = self._infer(obs)
        print(f"finish warm up model")

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

def create_trained_policy(
    checkpoint_dir: Path | str,
    *,
    attn_implementation: str = "flash_attention_2",
    torch_dtype: torch.dtype = torch.bfloat16,
):
    logging.info("Loading model...")
    model = AutoModel.from_pretrained(
        checkpoint_dir,
        attn_implementation=attn_implementation,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    
    with open(Path(checkpoint_dir) / "extra_args" / "config.json", "r") as f:
        extra_args = json.load(f)
        processor_args = extra_args["processor_args"] if extra_args["processor_args"] is not None else {}

    processor_args["phase"] = "eval"
    processor = get_processor(model_type=model.config.model_type, **processor_args)
    
    return Policy(
        model,
        processor,
    )