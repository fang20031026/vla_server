from types import SimpleNamespace
import json

import pytest
import torch

from src.serving.qfae_encoder_config import CAMERA_ORDER, resolve_encoder_layout
from src.serving.qfae_visual_encoder import IndependentQfaeVisualEncoder


@pytest.mark.parametrize(
    "mode,shared,tokens,cameras,expected_shape",
    [
        ("head", True, [32], ["head"], (32, 1152)),
        ("all", True, [32], ["head"], (96, 1152)),
        ("all", False, [8, 16, 32], list(CAMERA_ORDER), (56, 1152)),
        (None, False, [32], ["head"], (32, 1152)),
    ],
)
def test_encoder_camera_layout(mode, shared, tokens, cameras, expected_shape):
    layout = resolve_encoder_layout({
        "prefix_latent_camera_mode": mode,
        "shared_across_external_views": shared,
        "num_query_tokens": tokens,
        "required_cameras": cameras,
        "latent_dim": 1152,
    })
    assert layout.latent_shape == expected_shape
    assert layout.cameras == (CAMERA_ORDER if expected_shape[0] in (96, 56) else ("head",))


def test_shared_encoder_keeps_camera_and_batch_order():
    encoder = IndependentQfaeVisualEncoder.__new__(IndependentQfaeVisualEncoder)
    encoder.layout = resolve_encoder_layout({
        "prefix_latent_camera_mode": "all",
        "shared_across_external_views": True,
        "num_query_tokens": [2],
        "required_cameras": ["head"],
        "latent_dim": 1,
    })
    calls = []

    def model(images):
        assert len(images) == 1
        calls.append(images[0])
        # Distinct values identify both the camera and observation in the batch.
        return images[0].reshape(-1, 1, 1).expand(-1, 2, 1)

    encoder.model = model
    images = [torch.tensor([camera * 10 + 1, camera * 10 + 2]).reshape(2, 1, 1, 1)
              for camera in range(3)]
    result = encoder._encode_camera_tensors(images)
    assert len(calls) == 1
    assert result.tolist() == [
        [[1], [1], [11], [11], [21], [21]],
        [[2], [2], [12], [12], [22], [22]],
    ]


def test_nonshared_encoder_receives_separate_cameras():
    images = [torch.zeros(1, 3, 2, 2) for _ in range(3)]
    encoder = IndependentQfaeVisualEncoder.__new__(IndependentQfaeVisualEncoder)
    encoder.layout = SimpleNamespace(shared_single_encoder=False)
    encoder.model = lambda received: received
    assert encoder._encode_camera_tensors(images) is images


def test_buffer_shape_uses_encoder_config_instead_of_fallback(tmp_path):
    from src.serving.serve_policy import resolve_qfae_latents_size

    export_dir = tmp_path / "encoder"
    export_dir.mkdir()
    (export_dir / "config.json").write_text(json.dumps({
        "export_type": "qfae_visual_encoder",
        "prefix_latent_camera_mode": "all",
        "shared_across_external_views": True,
        "num_query_tokens": [32],
        "required_cameras": ["head"],
        "latent_dim": 1152,
    }))
    args = SimpleNamespace(
        encoder_checkpoint=str(export_dir), checkpoint=str(tmp_path / "action"),
        qfae_num_latents_fallback=32, qfae_latent_dim_fallback=1152,
    )
    assert resolve_qfae_latents_size(args) == (96, 1152)
