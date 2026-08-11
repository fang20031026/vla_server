import importlib.util
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch


def _load_policy_with_encoder_module():
    src_pkg = types.ModuleType("src")
    src_pkg.__path__ = []
    serving_pkg = types.ModuleType("src.serving")
    serving_pkg.__path__ = []
    policy_module = types.ModuleType("src.serving.policy")

    class BasePolicy:
        pass

    policy_module.BasePolicy = BasePolicy
    sys.modules["src"] = src_pkg
    sys.modules["src.serving"] = serving_pkg
    sys.modules["src.serving.policy"] = policy_module

    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "serving"
        / "policy_with_encoder.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_policy_with_encoder_under_test", module_path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_encoder_job_uses_dedicated_stream_and_waits_for_features():
    module = _load_policy_with_encoder_module()

    class FakeEncoder:
        def __init__(self):
            self.observed_stream = None

        def encode_from_features(self, features):
            self.observed_stream = torch.cuda.current_stream().cuda_stream
            return torch.cat(
                [feature.mean(dim=1, keepdim=True) for feature in features],
                dim=1,
            )

    policy = module.PolicyWithEncoder.__new__(module.PolicyWithEncoder)
    policy._encoder_device = torch.device("cuda:0")
    policy._encoder_stream = torch.cuda.Stream(device=policy._encoder_device)
    policy._encoder_pool = ThreadPoolExecutor(max_workers=1)
    policy._encoder_future = None
    policy._outstanding_encoder_future = None
    policy._active_inference_id = 7
    policy.encoder = FakeEncoder()

    try:
        producer_stream = torch.cuda.Stream(device=policy._encoder_device)
        with torch.cuda.stream(producer_stream):
            features = [
                torch.full(
                    (1, 32, 8),
                    float(camera_index + 1),
                    device=policy._encoder_device,
                )
                for camera_index in range(3)
            ]
            policy._on_vision_features(features)

        encoder_result = policy._encoder_future.result(timeout=5)
        assert encoder_result.inference_id == 7
        assert encoder_result.latents is not None
        assert encoder_result.latents.shape == (1, 3, 8)
        np.testing.assert_array_equal(
            encoder_result.latents[0, :, 0],
            np.array([1.0, 2.0, 3.0], dtype=np.float32),
        )
        assert (
            policy.encoder.observed_stream
            == policy._encoder_stream.cuda_stream
        )
        assert (
            policy.encoder.observed_stream
            != torch.cuda.default_stream().cuda_stream
        )
    finally:
        policy._encoder_pool.shutdown(wait=True)
