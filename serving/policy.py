import os
import random
import numpy as np
import torch
from typing import Any, TypeAlias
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

# class Policy(BasePolicy):
#     def __init__(
#         self,
#         model: AutoModel,
#         processor: AutoProcessor,
#         *,
#         seed: int = 0,
#         transforms: Sequence[_transforms.DataTransformFn] = (),
#         output_transforms: Sequence[_transforms.DataTransformFn] = (),
#         metadata: dict[str, Any] | None = None,
#     ):
#         self.processor = processor
#         self._sample_actions = model.predict_actions
#         self._input_transform = _transforms.compose(transforms)
#         self._output_transform = _transforms.compose(output_transforms)
#         self._metadata = metadata or {}
#         self._device = next(model.parameters()).device
#         model.eval()
#         set_seed(seed)

#     @override
#     def infer(self, obs: dict) -> dict:  # type: ignore[misc]
#         return self._infer(obs, apply_input_transform=True)

#     @override
#     def infer_wo_transform(self, obs: dict) -> dict:  # type: ignore[misc]
#         return self._infer(obs, apply_input_transform=False)

#     def _infer(self, obs: dict, *, apply_input_transform: bool) -> dict:
#         inputs = tree_map(lambda x: x, obs)
#         if apply_input_transform:
#             inputs = self._input_transform(inputs)
#         state = inputs.get("state", None)

#         if not isinstance(inputs, (list, tuple)):
#             inputs = (inputs,)

#         batched_inputs = self.processor(inputs).to(self._device)

#         with torch.inference_mode():
#             actions = self._sample_actions(batched_inputs)

#         outputs = {"state": state, "actions": actions}

#         def unbatch_to_numpy(x: Any) -> Any:
#             if isinstance(x, torch.Tensor):
#                 x = x.detach().cpu()
#                 if x.dim() > 0:
#                     x = x[0]
#                 return x.numpy()
#             return x

#         outputs = tree_map(unbatch_to_numpy, outputs)
#         outputs = self._output_transform(outputs)
#         return outputs

#     @property
#     def metadata(self) -> dict[str, Any]:
#         return self._metadata

from third_parts.rdt2_.vqvae.models.multivqvae import MultiVQVAE
from third_parts.rdt2_.models.normalizer.normalizer import LinearNormalizer
from third_parts.rdt2_.utils import batch_predict_action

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
        self.processor = processor
        self.model = model
        self._device = next(model.parameters()).device
        self.vae = MultiVQVAE.from_pretrained("robotics-diffusion-transformer/RVQActionTokenizer").eval()
        self.vae.to(device=self._device, dtype=torch.float32)
        self.normalizer = LinearNormalizer.load("/perception/xavier/checkpoints/RDT2-Norm/umi_normalizer_wo_downsample_indentity_rot.pt")  # 
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._metadata = metadata or {}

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
        state = inputs.get("state", None)

        examples=[
            {
                "obs": {
                    # NOTE: following the setting of UMI, camera0_rgb for right arm, camera1_rgb for left arm
                    "camera0_rgb": torch.from_numpy(np.array([inputs["images"]["left wrist"]])).to(self._device, dtype=torch.uint8), # right arm RGB image in np.ndarray of shape (1, 384, 384, 3) with dtype=np.uint8
                    "camera1_rgb": torch.from_numpy(np.array([inputs["images"]["right wrist"]])).to(self._device, dtype=torch.uint8), # left arm RGB image in np.ndarray of shape (1, 384, 384, 3) with dtype=np.uint8
                },
                "meta": {
                    "num_camera": 2
                }
            }
        ]

        result = batch_predict_action(
            self.model,
            self.processor,
            self.vae,
            self.normalizer,
            examples=examples,
            valid_action_id_length=27,
            apply_jpeg_compression=True,
            # Since model is trained with mostly jpeg images, we suggest toggle this on for better formance
            instruction=inputs["prompt"]
            # We suggest using Instruction in format "verb + object" with Capitalized First Letter and trailing period 
        )

        action_chunk = result["action_pred"]
        outputs = {"state": state, "actions": action_chunk}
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