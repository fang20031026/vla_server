import os
import random
import numpy as np
import torch
import time
import cv2
from typing import Any, TypeAlias, Dict, Any
from collections.abc import Sequence
from serving import base_policy as _base_policy
from typing_extensions import override
from vla.datasets.lerobot_dataset import transforms as _transforms
from vla.utils.tree import tree_map
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModel, AutoProcessor

BasePolicy: TypeAlias = _base_policy.BasePolicy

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
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        metadata: dict[str, Any] | None = None,
    ):
        self._model = model
        self._processor = processor
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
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

    def _infer(self, obs: dict, *, apply_input_transform: bool) -> dict:
        inputs = tree_map(lambda x: x, obs)
        if apply_input_transform:
            inputs = self._input_transform(inputs)
        state = inputs.get("state", None)

        if not isinstance(inputs, (list, tuple)):
            inputs = (inputs,)
        
        batched_inputs = tree_map(
            lambda x: x.to(self._device, non_blocking=True) if isinstance(x, torch.Tensor) else x,
            self._processor(inputs),
        )
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                actions = self._model.predict_actions(**batched_inputs)
            actions = self._processor.post_process(actions)

        outputs = {"state": state, "actions": actions}

        def unbatch_to_numpy(x: Any) -> Any:
            if isinstance(x, torch.Tensor):
                x = x.detach().cpu()
                if x.dtype in (torch.bfloat16, torch.float16):
                    # numpy lacks native support for these low precision dtypes
                    x = x.to(dtype=torch.float32)
                if x.dim() > 0:
                    x = x[0]
                return x.numpy()
            return x

        outputs = tree_map(unbatch_to_numpy, outputs)
        outputs = self._output_transform(outputs)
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
                outputs = self._infer(obs, apply_input_transform=True)
        print(f"finish warm up model")

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

class Observation(BaseModel):
    data: dict

def create_server(policy: Policy, host: str = "0.0.0.0", port: int = 8000):
    app = FastAPI(title="Policy Server")
    
    def jsonify(x: Any) -> Any:
        return x.tolist() if isinstance(x, np.ndarray) else x

    @app.post("/infer")
    async def infer(obs: Observation):
        try:
            result = policy.infer(obs.data)
            return tree_map(jsonify, result)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/infer_wo_transform")
    async def infer_wo_transform(obs: Observation):
        try:
            result = policy.infer_wo_transform(obs.data)
            return tree_map(jsonify, result)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/metadata")
    async def get_metadata():
        return policy.metadata
    
    return app

def run_server(policy: Policy, host: str = "0.0.0.0", port: int = 8000):
    app = create_server(policy, host, port)
    import uvicorn
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    pass
