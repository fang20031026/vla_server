import os
import random
import numpy as np
import torch
from typing import Any, TypeAlias
from collections.abc import Sequence
from serving import base_policy as _base_policy
from typing_extensions import override
from vla.datasets.lerobot_data import transforms as _transforms
from vla.training.pretrained import PreTrainedPolicy
from vla.utils.tree import tree_map
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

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


def to_torch_singleton_batch(
    x: Any,
    device: torch.device | str,
    *,
    add_batch_dim: bool = True,
    float_dtype: torch.dtype = torch.float32,
) -> Any:
    if isinstance(x, torch.Tensor):
        t = x
    elif isinstance(x, np.ndarray):
        if not x.flags.c_contiguous:
            x = np.ascontiguousarray(x)
        t = torch.from_numpy(x.copy())
    elif isinstance(x, (list, tuple)):
        try:
            t = torch.tensor(x)
        except Exception:
            return x
    elif isinstance(x, (int, float, bool)):
        t = torch.tensor(x)
    elif isinstance(x, np.bool_):
        t = torch.tensor(x)
    else:
        return x

    if add_batch_dim:
        t = t.unsqueeze(0)
    if t.is_floating_point():
        t = t.to(dtype=float_dtype)
    return t.to(device=device, non_blocking=True)

class Policy(BasePolicy):
    def __init__(
        self,
        model: PreTrainedPolicy,
        *,
        seed: int = 0,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        metadata: dict[str, Any] | None = None,
    ):
        self._sample_actions = model.select_action
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._metadata = metadata or {}
        self._device = next(model.parameters()).device
        model.eval()
        set_seed(seed)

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

        batched_inputs = tree_map(
            lambda v: to_torch_singleton_batch(v, device=self._device),
            inputs,
        )

        with torch.inference_mode():
            actions = self._sample_actions(batched_inputs)

        outputs = {"state": batched_inputs.get("state", None), "actions": actions}

        def unbatch_to_numpy(x: Any) -> Any:
            if isinstance(x, torch.Tensor):
                x = x.detach().cpu()
                if x.dim() > 0:
                    x = x[0]
                return x.numpy()
            return x

        outputs = tree_map(unbatch_to_numpy, outputs)
        outputs = self._output_transform(outputs)
        return outputs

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